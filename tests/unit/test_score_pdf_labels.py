"""Small adversarial cases for offline scoring. No model or document fixtures."""
import itertools
import random
import pytest

from scripts.score_pdf_labels import distance, extracted_text, normalized, rates, reference_text, score_page


def slow(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1]+1, row[j]+1, row[j-1]+(x != y)))
        row = nxt
    return row[-1]


def test_bit_parallel_distance_matches_dp():
    short = ["".join(s) for i in range(4) for s in itertools.product("áo0", repeat=i)]
    for a, b in itertools.product(short, repeat=2):
        assert distance(a, b) == slow(a, b)
    rng = random.Random(17)
    for i in [63, 64, 65, 128, 200]:
        a, b = (rng.choices(["chi", "phí", "6,0%", "Đăk"], k=n) for n in (i, i+3))
        assert distance(a, b) == slow(a, b)


def test_normalization_preserves_case_and_numeric_signs():
    assert normalized("Ha\u0300  | Nội\n(−6.100)   03,5%") == "Hà Nội (−6.100) 03,5%"
    assert normalized("NỢ") != normalized("nợ")


def test_reference_block_table_once_and_line_flow():
    table = dict(region_id="r", cells=[dict(row_index=0, col_index=0, text_raw="123")])
    block = dict(region_id="r", block_type="Table", text_raw="123")
    assert reference_text(dict(text_blocks=[block], tables=[table],
                               reading_order=dict(ordered_region_ids=["r"]))) == "123"
    line = dict(line_id="L", text_raw="123")
    assert reference_text(dict(text_lines=[line], tables=[table],
                               reading_order=dict(line_ids_in_order=["L"]))) == "123"
    with pytest.raises(ValueError):
        reference_text(dict(text_lines=[line], reading_order=dict(line_ids_in_order=[])))


def test_swapped_numeric_cells_fail_even_if_recall_is_perfect():
    ref = dict(text_lines=[dict(text_raw="004 | (28)")], tables=[dict(row_count=1, col_count=2,
        grid_status="GRIDDED", cells=[dict(row_index=0, col_index=i, rowspan=1, colspan=1, text_raw=text)
                                      for i, text in enumerate(["004", "(28)"])])])
    page = dict(page_num=1, blocks=[], metadata=dict(ordered_item_ids=["a:p0001:t0001"]),
                quality=dict(errors=0), tables=[dict(num_rows=1, num_cols=2, cells=[
                    dict(row_idx=0, col_idx=i, row_span=1, col_span=1, text=text)
                    for i, text in enumerate(["(28)", "004"])])])
    outcome = rates(score_page(ref, page, "a"))
    assert outcome["num_recall"] == 1
    assert outcome["stable_numeric_recall"] == 0
    assert outcome["shape_recall"] == 1
    page["tables"] = []
    page["metadata"]["ordered_item_ids"] = []
    missing = rates(score_page(ref, page, "a"))
    assert missing["cer"] == 1 and missing["cell_recall"] == 0
    assert missing["num_precision"] is None and missing["shape_precision"] is None


def test_no_missing_or_duplicate_page_item():
    page = dict(page_num=1, blocks=[dict(text_raw="đ")], tables=[],
                metadata=dict(ordered_item_ids=["a:p0001:b0001"]*2))
    with pytest.raises(ValueError):
        extracted_text(page, "a")
