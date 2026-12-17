"""Tests for read-only, optional structure diagnostics."""
import itertools
import random
import copy

import pytest

from scripts.audit_pdf_structure import align, column_conflicts, shadow, slots


def test_alignment_ties_and_accent_errors_match_academic_metric():
    pytest.importorskip("numpy")
    from benchmark.scientific_evaluation import ocr_metric
    tokens = ["".join(chars) for i in range(4) for chars in itertools.product("đá0", repeat=i)]
    rng = random.Random(45)
    cases = list(itertools.product(tokens, repeat=2)) + [
        tuple("".join(rng.choices("ĐựðĐdáấớ", k=n)) for n in [80, 96]) for _ in range(4)]
    for a, b in cases:
        path = align(a, b)
        assert path == ocr_metric.levenshtein_align(a, b)[-1]
        if len(a) > 5:
            metrics = slots(a, b, sum(x != y for x, y in path))
            original = ocr_metric.compute_diacritic_metrics(a, b)
            assert metrics["der_errors"] == original["der_vn_v1"]["diacritic_errors"]
            assert metrics["dser_errors"] == original["dser_strict"]["dser_errors"]


def make_table():
    return dict(num_cols=2, provenance=dict(table_orientation="rot_0"), cells=[
        dict(row_idx=i, col_idx=(j if not i else 1-j), row_span=1, col_span=1,
             bbox=[j*100, i*20, j*100+30, i*20+12], text="same")
        for i, j in itertools.product(range(2), repeat=2)])


def test_correct_order_hypothesis_never_mutates_source_or_uses_text():
    page = dict(tables=[make_table()])
    original = copy.deepcopy(page)
    alternative, changes = shadow(page)
    assert original == page
    assert len(changes) == 2 and not column_conflicts(alternative["tables"][0])
    assert [c["col_idx"] for c in alternative["tables"][0]["cells"]] == [0, 1, 0, 1]
    for c in page["tables"][0]["cells"]:
        c.pop("text")
    assert shadow(page)[1] == changes


@pytest.mark.parametrize("defect", ["overlap", "span", "rotated", "partial", "nan", "duplicate", "missing", "vertical", "columns"])
def test_abstain_on_ambiguous_geometry(defect):
    obj = make_table()
    if defect == "overlap":
        obj["cells"][0]["bbox"][2] = 110
    if defect == "span":
        obj["cells"][0]["row_span"] = 2
    if defect == "rotated":
        obj["provenance"]["table_orientation"] = "rot_90"
    if defect == "partial":
        obj["cells"].pop()
    if defect == "nan":
        obj["cells"][2]["bbox"][0] = float("nan")
    if defect == "duplicate":
        obj["cells"][1]["col_idx"] = 0
    if defect == "missing":
        obj["cells"][1]["bbox"] = None
    if defect == "vertical":
        obj["cells"][1]["bbox"] = [150, 30, 160, 41]
    if defect == "columns":
        obj["cells"][2]["bbox"] = [101, 20, 135, 30]
        obj["cells"][3]["bbox"] = [145, 20, 165, 30]
    assert not column_conflicts(obj)
