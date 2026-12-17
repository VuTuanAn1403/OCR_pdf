"""Review the actual selected hypothesis without ever applying a correction."""
import copy
import hashlib
import unicodedata

import pytest

from ocr_text.reading_changes import retry_changes, word_changes


def reading(old, new, angle=0):
    return dict(rotation_clockwise_degrees=angle, baseline=dict(text_raw=old), applied=True,
                candidates=[dict(text_raw="unused"), dict(text_raw=new)], selected_candidate=1)


@pytest.mark.parametrize("letter", "ạàáảã")
def test_tones_and_nfc(letter):
    assert word_changes("a", letter)[0]["kind"] == "tone"
    assert word_changes(unicodedata.normalize("NFD", letter), letter) == []
    assert word_changes("a", "ă")[0]["kind"] == "replace"


def test_preserve_repetitions_order_and_accents():
    assert word_changes("và và số", "và số")[0]["kind"] == "delete"
    assert word_changes("cổ phần", "cổ đông phần")[0]["after_pos"] == 2
    assert word_changes("Mã", "mã")[0]["kind"] == "case"
    assert word_changes("một hai", "hai một")
    assert word_changes("a " * 501, "a " * 501) is None


def test_applied_chain_reverted_and_unselected_rotation():
    provenance = dict(rotation_clockwise_degrees=90,
                      context_retry=dict(readings=[reading("ignore", "wrong"), reading("12", "123", 90)]),
                      long_line_retry=dict(readings=[dict(rotation_clockwise_degrees=90, applied=True,
                          baseline=dict(text_raw="123"), segments=[dict(text_raw="12")])]))
    original = copy.deepcopy(provenance)
    a, b = retry_changes(provenance, "12")
    assert a["numeric"] and b["numeric"]
    assert a["after"] == b["before"] == "123" and provenance == original
    provenance["rotation_clockwise_degrees"] = 180
    assert not retry_changes(provenance, "12")
    provenance["rotation_clockwise_degrees"] = 90
    provenance["long_line_retry"]["readings"][0]["baseline"]["text_raw"] = "321"
    assert [x["error"] for x in retry_changes(provenance, "34") if "error" in x] == [
        "broken_chain", "unlinked_result"]


def test_broken_links_are_never_guessed():
    step = reading("12", "123")
    step["selected_candidate"] = -1
    assert retry_changes({"numeric_context_retry": {"readings": [step]}}, "123")[0]["error"] == "invalid_evidence"
    step["applied"] = False
    assert not retry_changes({"numeric_context_retry": {"readings": [step]}}, "12")
    assert retry_changes({"long_line_retry": {"readings": []}}, "x")[0]["error"] == "invalid_evidence"


def test_operator_and_offline_reports_catch_change_even_when_export_matches_raw():
    from ocr_pipeline.review_packet import page_candidates
    from scripts.build_ocr_review import findings
    selected = "giá bán"
    value = dict(id="item", source_id="key", text_raw=selected, text=selected, text_corrected=selected,
                 needs_review=False, confidence=.99, raw_text_sha8=hashlib.sha256(selected.encode()).hexdigest()[:8])
    source = dict(value, recognition_provenance=dict(context_retry=dict(readings=[reading("gia", selected)])))
    data = dict(page=1, width=200, height=100, coordinate_space="pdf_points_top_left", transforms=[],
                items=[value], text_evidence=dict(items=[source]))
    original = copy.deepcopy(data)
    row, = page_candidates("doc", "a"*64, data, [])
    assert row["review_status"] == "UNREVIEWED" and "ocr_retry_reading_changed" in row["reasons"]
    assert row["proposal"] is None and row["retry_changes"][0]["before"] == "gia"
    issue, = findings(dict(metadata=dict(text_evidence=data["text_evidence"]), blocks=[value], tables=[], page_num=1))
    assert "retry_insert" in issue["codes"] and issue["retry_changes"][0]["edits"]
    assert data == original


@pytest.mark.parametrize("delta", [-1, 1])
def test_incomplete_partition_is_not_accepted(monkeypatch, delta):
    from ocr_recognition import long_line_context as long
    from types import SimpleNamespace
    image = SimpleNamespace(width=100, height=20, size=(100, 20))
    monkeypatch.setattr(long, "observed_line_partitions", lambda _: [
        (image, [0, 0, 50, 20]), (image, [50, 0, 100, 20])])
    with pytest.raises(ValueError):
        long.retry_long_lines([image], ["keep"], [.4], lambda crops: (["text"] * (len(crops) + delta), [.99]*2))


@pytest.mark.parametrize("status, code", [("FAIL_TRACEABILITY", 3), ("NEEDS_REVIEW", 3), ("NO_FLAGS", 0)])
def test_review_exit_code_is_explicit_and_keeps_packet(monkeypatch, status, code):
    from scripts import build_ocr_review
    seen = []

    def build(document, dest):
        seen.append(dest.name)
        return status, 0, {}

    monkeypatch.setattr(build_ocr_review, "build", build)
    assert build_ocr_review.main(["doc", "old"]) == 0
    assert build_ocr_review.main(["doc", "new", "--fail-on-review"]) == code
    assert seen == ["old", "new"]


def test_changed_joins_localize_digits_and_tones_on_selected_rotation():
    from scripts.build_ocr_review import join_risks
    before = "Mã 1234 bằng chữ"
    parts = ["Mã", "123", "4", "băng chữ"]
    record = dict(rotation_clockwise_degrees=90, applied=True, baseline=dict(text_raw=before),
                  segments=[dict(text_raw=part) for part in parts])
    prov = dict(rotation_clockwise_degrees=90, long_line_retry=dict(
        readings=[dict(rotation_clockwise_degrees=0), record]))
    page = dict(metadata=dict(text_evidence=dict(items=[dict(source_id="k", recognition_provenance=prov)])))
    row = dict(page=1, location="source", source="k", crop="img",
               retry_changes=retry_changes(prov, " ".join(parts)))
    result = list(join_risks(page, [row]))
    assert [r["risk"] for r in result] == ["changed_pair", "numeric_split", "changed_pair"]
    assert result[1]["join"] == 2 and result[2]["right"] == "băng"
    record["baseline"]["text_raw"] = "Mã 123 4 băng chữ"
    row["retry_changes"] = retry_changes(prov, " ".join(parts))
    assert not list(join_risks(page, [row]))
