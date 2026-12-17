"""Offline gates for tone scoring and review flags."""
import hashlib

import pytest

from scripts.build_ocr_review import csv_safe, findings
from scripts.score_vietnamese_tones import count_pairs, summarize


@pytest.mark.parametrize("a,b,ref,missing,wrong,extra", [
    ("má", "ma", 1, 1, 0, 0), ("ma", "má", 0, 0, 0, 1), ("má", "mã", 1, 0, 1, 0),
    ("má", "mấ", 1, 0, 0, 0), ("đ", "d", 0, 0, 0, 0), ("ma\u0301", "má", 1, 0, 0, 0),
    ("á ạ ả à ã", "a a a a a", 5, 5, 0, 0), ("", "ừ", 0, 0, 0, 1), ("ừ", "", 1, 1, 0, 0),
])
def test_tones(a, b, ref, missing, wrong, extra):
    result = summarize(count_pairs(a, b)[0])
    assert (result["reference"], result["missing"], result["wrong"], result["extra"]) == (ref, missing, wrong, extra)
    assert (result["accuracy"] is None) == (ref == 0)


def test_threshold_exact_and_extra():
    from collections import Counter
    m = Counter({("acute", "acute"): 9899, ("acute", "none"): 101})
    assert summarize(m)["threshold_met"]
    m["none", "acute"] += 1
    assert not summarize(m)["threshold_met"]


def test_untrusted_evidence_only_flagged():
    raw = "mã 12"
    obj = dict(source_id="id", text_raw=raw, text="má 13", confidence=float("nan"),
               confidence_source="recognizer", raw_text_sha8=hashlib.sha256(raw.encode()).hexdigest()[:8])
    page = dict(page_num=1, metadata={"text_evidence": {"items": [obj]}}, tables=[], blocks=[obj])
    row, = findings(page)
    assert set(row["codes"].split(", ")) == {"OCR-R01", "OCR-N01", "OCR-T01", "OCR-C02"}
    assert row["confidence"] is None and obj["text_raw"] == raw
    page["blocks"] = []
    assert "OCR-H02" in next(findings(page))["codes"]
    assert csv_safe(" =SUM(A1)") == "' =SUM(A1)"
