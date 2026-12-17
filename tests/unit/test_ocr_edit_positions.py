import hashlib
from copy import deepcopy

import pytest

from scripts.build_ocr_review import edit_positions, findings


def reading(raw, selected, alternative=""):
    obj = dict(source_id="a", text_raw=raw, text=selected,
               raw_text_sha8=hashlib.sha256(raw.encode()).hexdigest()[:8],
               correction_source="regional_reocr", recognition_provenance=[dict(text_raw=alternative)])
    page = dict(page_num=2, metadata={"text_evidence": {"items": [obj]}}, tables=[], blocks=[obj])
    initial = deepcopy(page)
    result = list(findings(page))
    assert page == initial
    return result


@pytest.mark.parametrize("mark", ["ạ", "à", "á", "ả", "ã"])
def test_move_tone_same_order(mark):
    raw, moved = "a" + mark, mark + "a"
    row, = reading(raw, moved, moved)
    assert set(row["codes"].split(", ")) == {"OCR-C02", "OCR-T01", "OCR-T03"}
    assert len(row["edits"]) == 2 and all(e["tone"] for e in row["edits"])
    assert row["correction_source"] == "regional_reocr"


def test_nfc_changes_do_not_count_as_edits():
    assert not reading("ma\u0301", "má", "má")
    assert not edit_positions("Đồng", "Đồng")
    row, = reading("má", "mấ")
    assert not row["edits"][0]["tone"]
    assert row["codes"] == "OCR-C02"


def test_separate_indices_do_not_collapse_spaces():
    assert edit_positions("x  y", "x y") in [
        [dict(raw_pos=i, selected_pos=None, before=" ", after=None, tone=False)] for i in (2, 3)]
    assert edit_positions("12", "123")[0] == dict(raw_pos=None, selected_pos=3, before=None, after="3", tone=False)
    assert "OCR-N01" in reading("12", "123")[0]["codes"]
    assert edit_positions("a ?", "a -")[0] == dict(raw_pos=3, selected_pos=3, before="?", after="-", tone=False)
    assert reading("x  y", "x y")[0]["edits"]


def test_over_budget_keeps_evidence_for_manual_review():
    row, = reading("a" * 20_001, "b" * 20_001)
    assert row["edits"] is None
    assert "OCR-H02" in row["codes"] and "OCR-C02" in row["codes"]
