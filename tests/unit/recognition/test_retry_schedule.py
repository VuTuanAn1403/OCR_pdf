"""Exact retry voting rules."""
from unittest.mock import Mock

import pytest
from PIL import Image

from ocr_recognition.line_context import _eligible_readings, retry_line_context


def votes(values, baseline="Mã số 1.000 đồng và vốn 1.000"):
    return _eligible_readings(baseline, .78, [dict(text_raw=text, confidence=prob) for text, prob in values], 7)


def test_separators_signs_tones_and_repeated_numbers_remain_distinct():
    for left, right in [("1.000", "1,000"), ("Mã", "Ma"), ("1.000", "-1.000"), ("Mã", "Má")]:
        assert votes([(left, .98), (right, .95)]) == []
    assert not votes([("1.000 1.000", .95)] * 2, "Dòng có số 1.000")
    assert not votes([("2025", .999)] * 2, "Năm 2024")


def test_votes_do_not_discard_low_confidence_siblings_or_reorder_candidates():
    result = votes([("Mã", .01), ("Khác", .999), ("MÃ", .9), ("Mã", .9)])
    assert len(result) == 1
    assert result[0][1] == 3
    assert result[0][-1] == (9, 2, .9)
    assert votes([("Mã", .899)] * 4) == []


def test_preliminary_filter_skips_parsing_only_when_no_vote_can_pass(monkeypatch):
    from ocr_recognition import line_context
    monkeypatch.setattr(line_context, "_words", Mock(side_effect=AssertionError("unexpected parsing")))
    assert not votes([("1.000", .7), ("1.000", .8)])
    assert not votes([("1.000", .99)])
    with pytest.raises(ValueError):
        retry_line_context([Image.new("RGB", (120, 24))], [], [.77], Mock())


def test_consecutive_lines_keep_own_pixels_and_selected_indices():
    imgs = [Image.new("RGB", (120, 24), c) for c in ("red", "blue")]
    def read(images):
        assert len(images) == 10
        return ["số", "Số", "khác", "x", "y", "a", "b", "vốn", "c", "vốn"], [
            .91, .95, .99, .9, .9, .99, .93, .6, .98, .99]
    crops, texts, scores, evidence = retry_line_context(imgs, ["số dư", "vốn có"], [.8, .8], read)
    assert texts == ["Số", "vốn"] and scores == [.95, .99]
    assert [x["selected_candidate"] for x in evidence.values()] == [1, 4]
    assert [len(x["candidates"]) for x in evidence.values()] == [5, 5]
    assert [x.getpixel((24, 24)) for x in crops] == [(255, 0, 0), (0, 0, 255)]
