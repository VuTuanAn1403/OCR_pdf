"""Verify that table diagnostics cannot claim or edit an OCR source."""
from copy import deepcopy
from hashlib import sha256

import pytest

from scripts.audit_table_evidence import explain, overlaps, trace_page, render_html


def source(key, text, y=1):
    return dict(source_id=key, text_raw=text, text=text, bbox=[10, y, 20, y+2],
                raw_text_sha8=sha256(text.encode()).hexdigest()[:8])


def document(text, sources):
    cell = dict(row_idx=0, col_idx=0, text=text, bbox=[8, 0, 22, 12])
    meta = dict(text_evidence=dict(items=sources), source_dispositions={
        s["source_id"]: dict(status="KEPT_FOR_REVIEW") for s in sources})
    return dict(page_num=1, metadata=meta, tables=[dict(provenance={}, cells=[cell])])


@pytest.mark.parametrize("value,expected", [
    ("má 1.000", "EXACT_LINE"), ("ma\u0301   1.000", "EXACT_LINE"),
    ("mã 1.000", "UNRESOLVED"), ("má 1000", "UNRESOLVED"), ("1.000", "FRAGMENT"),
    ("1.000 1.000", "UNRESOLVED"), ("Má 1.000", "UNRESOLVED"), ("1.00", "UNRESOLVED"),
])
def test_preserves_tones_case_and_number_boundaries(value, expected):
    assert explain(value, [source("a", "má 1.000")])[0] == expected


def test_multiple_sources_and_ambiguity_do_not_grant_ownership():
    p = document("tiền 4.000", [source("b", "4.000 VND", 4), source("a", "Số tiền", 1)])
    original = deepcopy(p)
    row, = trace_page(p)
    assert row["status"] == "MULTI_LINE" and row["needs_review"]
    assert [v["source_id"] for v in row["paths"][0]] == ["a", "b"]
    assert p == original
    assert explain("Số", [source("a", "Số"), source("b", "Số")])[0] == "AMBIGUOUS"


@pytest.mark.parametrize("invalid", ["disjoint", "duplicate", "hash", "corrected", "protected", "claimed", "nan"])
def test_rejects_untrusted_sources(invalid):
    obj = source("u", "20")
    p = document("20", [obj])
    if invalid == "disjoint":
        obj["bbox"] = [0, 0, 8, 7]
    elif invalid == "duplicate":
        p["metadata"]["text_evidence"]["items"].append(dict(obj))
    elif invalid == "hash":
        obj["raw_text_sha8"] = "11111111"
    elif invalid == "corrected":
        obj["text"] = "30"
    elif invalid == "claimed":
        p["tables"][0]["provenance"]["derived_from_source_ids"] = ["u"]
    elif invalid == "protected":
        obj["protected_from_furniture"] = True
    else:
        obj["bbox"][0] = float("nan")
    row, = trace_page(p)
    assert row["status"] == "UNRESOLVED" and not row["paths"]
    assert not overlaps([1, 2, 1, 4], [0, 0, 5, 5])


def test_token_coverage_counts_occurrences_and_rejects_duplicate_indices():
    p = document("A A", [source("u", "A A")])
    mapping = p["tables"][0]["provenance"]["source_occurrence_mapping"] = {}
    ref = dict(cell_index=0, row_idx=0, col_idx=0, token_index=0)
    mapping["u"] = [ref]
    assert next(trace_page(p))["status"] == "PARTIAL_LINK"
    mapping["u"].append(dict(ref))
    assert next(trace_page(p))["status"] == "PARTIAL_LINK"
    mapping["u"][1]["token_index"] = 1
    assert not list(trace_page(p))


def test_escape_untrusted_ocr():
    raw = "<script>alert(1)</script>"
    html = render_html(list(trace_page(document(raw, [source("<id>", raw)]))))
    assert raw not in html and "&lt;script&gt;" in html and "&lt;id&gt;" in html
