from copy import deepcopy
from hashlib import sha256

import pytest

from scripts.audit_table_tokens import audit_page, render


def sample(value="Tổng 1.000"):
    source = dict(source_id="s", text=value, text_raw=value,
                  raw_text_sha8=sha256(value.encode()).hexdigest()[:8])
    disposition = dict(status="REPLACED_BY_TABLE", table_id="t", excluded_presentation_tokens=[])
    metadata = dict(text_evidence=dict(items=[source]), source_dispositions={"s": disposition})
    ref = dict(cell_index=0, row_idx=0, col_idx=0)
    mapping = {"s": [dict(ref, token_index=i) for i in range(len(value.split()))]}
    cell = dict(text=value, row_idx=0, col_idx=0, bbox=[2, 5, 20, 10])
    table = dict(table_id="t", cells=[cell], provenance=dict(
        source_occurrence_mapping=mapping, derived_from_source_ids=["s"]))
    return dict(metadata=metadata, tables=[table], formulas=[], page_num=1)


def test_preserves_nfc_and_duplicate_words_in_order():
    page = sample("Số 1.000 1.000")
    page["tables"][0]["cells"][0]["text"] = "So\u0302\u0301 1.000   1.000"
    before = deepcopy(page)
    counts, rows = audit_page(page)
    assert not rows and counts["linked_tokens"] == 3
    assert counts["fully_linked_cells"] == 1 and page == before


@pytest.mark.parametrize("new_text", ["Tông 1.000", "Tổng 1000", "Tổng (1.000)", "tổng 1.000"])
def test_filled_slots_are_not_enough(new_text):
    page = sample()
    page["tables"][0]["cells"][0]["text"] = new_text
    counts, (issue,) = audit_page(page)
    assert issue["issues"] == ["TOKEN_VALUE"]
    assert counts["invalid_tokens"] == 2 and not counts["linked_tokens"]


@pytest.mark.parametrize("reason", [
    "RAW_CHANGED", "RAW_HASH", "CELL_ADDRESS", "CELL_INDEX", "TOKEN_INDEX", "EMPTY_MAPPING",
    "PROTECTED", "MISSING", "DUPLICATE", "SOURCE_ID", "OWNER", "MULTIPLE_OWNERS", "ORPHAN",
])
def test_invalid_links_marked_but_no_modification(reason):
    page = sample()
    meta, table = page["metadata"], page["tables"][0]
    sources = meta["text_evidence"]["items"]
    source = sources[0]
    refs = table["provenance"]["source_occurrence_mapping"]["s"]
    if reason == "RAW_CHANGED":
        source["text"] = "Tổng 1000"
    elif reason == "RAW_HASH":
        source["raw_text_sha8"] = None
    elif reason == "CELL_ADDRESS":
        refs[0]["row_idx"] = 1
    elif reason == "CELL_INDEX":
        refs[0]["cell_index"] = -1
    elif reason == "TOKEN_INDEX":
        refs[0]["token_index"] = False
    elif reason == "EMPTY_MAPPING":
        refs.clear()
    elif reason == "PROTECTED":
        source["protected_from_furniture"] = True
    elif reason == "MISSING":
        table["cells"][0]["text"] += " VNĐ"
    elif reason == "DUPLICATE":
        refs.append(dict(refs[0]))
    elif reason == "SOURCE_ID":
        sources.append(dict(source))
    elif reason == "OWNER":
        meta["source_dispositions"]["s"]["table_id"] = "t2"
    elif reason == "MULTIPLE_OWNERS":
        page["formulas"].append(dict(provenance=dict(derived_from_source_ids=["s"])))
    elif reason == "ORPHAN":
        table["provenance"]["source_occurrence_mapping"].clear()
    before = deepcopy(page)
    counts, rows = audit_page(page)
    assert any(reason in item["issues"] for item in rows)
    assert all(item["needs_review"] for item in rows)
    assert counts["tokens"] == sum(counts[k] for k in (
        "linked_tokens", "invalid_tokens", "duplicate_tokens", "missing_tokens"))
    assert page == before


def test_order_and_claims_across_cells():
    page = sample("A A")
    table = page["tables"][0]
    cell = table["cells"][0]
    cell["text"] = "A"
    table["cells"].append(dict(cell, col_idx=1))
    refs = table["provenance"]["source_occurrence_mapping"]["s"]
    refs[1].update(cell_index=1, col_idx=1, token_index=0)
    assert not audit_page(page)[1]
    refs.reverse()
    assert all("ORDER" in r["issues"] for r in audit_page(page)[1])
    page["tables"].append(deepcopy(table))
    assert all("MULTIPLE_OWNERS" in r["issues"] for r in audit_page(page)[1])


@pytest.mark.parametrize("text,allowed", [("• Tổng", True), ("- 500", False), ("+ 800", False), ("• 12", False)])
def test_only_documented_list_exclusions(text, allowed):
    page = sample(text)
    meta = page["metadata"]
    meta["text_evidence"]["items"][0]["block_type"] = "list_item"
    meta["source_dispositions"]["s"]["excluded_presentation_tokens"] = [text[0]]
    table = page["tables"][0]
    table["cells"][0]["text"] = text[2:]
    table["provenance"]["source_occurrence_mapping"]["s"].pop()
    _, rows = audit_page(page)
    if allowed:
        assert not rows
    else:
        assert "EXCLUSION" in rows[0]["issues"]


def test_html_escapes_ocr_and_marks_unclaimed_occurrence():
    page = sample("3 3")
    page["tables"][0]["cells"][0]["text"] += " <script>alert(2)</script>"
    counts, (row,) = audit_page(page)
    assert row["missing"] == [2] and counts["missing_tokens"] == 1 and counts["linked_tokens"] == 2
    html = render([row])
    assert "<script>" not in html and "<mark>&lt;script&gt;" in html
