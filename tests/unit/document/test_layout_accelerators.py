"""Opt-in layout acceleration preserves ambiguity, placements and reading order."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from ocr_document.page_association import Occurrence, _cached_comparison, _compatible
from ocr_document.resolve_document_layout import _reconcile_evidence, _table_occurrences, _table_rows, _token_index
from ocr_runtime.config import ConfigError, document_layout_settings
from test_cross_cell_token_ownership import cross_cell_page


@pytest.mark.parametrize("key", ["index_table_occurrences", "cache_layout_geometry"])
def test_flags_are_optional_and_strict(key):
    assert key not in document_layout_settings({})
    for value in (False, True):
        assert document_layout_settings({"document_layout": {key: value}})[key] is value
    for value in (0, 1, None, "true", {}, []):
        with pytest.raises(ConfigError):
            document_layout_settings({"document_layout": {key: value}})


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
@pytest.mark.parametrize("case", ["original", "ambiguous", "altered_number", "cross_row"])
@pytest.mark.parametrize("index,cache", [(True, False), (False, True), (True, True)])
def test_same_reconciliation(angle, case, index, cache):
    page = cross_cell_page(angle)
    if case == "ambiguous":
        page.tables.append(deepcopy(page.tables[0]))
    elif case == "altered_number":
        page.tables[0].cells[1].text = "(02O)"
    elif case == "cross_row":
        page.tables[0].cells[1].row_idx = 1
    before = deepcopy(page)
    _reconcile_evidence(before)
    _reconcile_evidence(page, index_tokens=index, cache_geometry=cache)
    assert page.model_dump(mode="json") == before.model_dump(mode="json")


def test_repeated_tokens_cannot_cross_rows_or_reuse_occupied_positions():
    cell = lambda r, c, t: SimpleNamespace(row_idx=r, col_idx=c, text=t, bbox=None)
    table = SimpleNamespace(bbox=[0, 0, 100, 50], cells=[
        cell(2, 1, "10"), cell(0, 1, "10"), cell(2, 0, "Nợ"), cell(0, 0, "Nợ"), cell(3, 0, "Nợ 10")])
    rows = _table_rows(table)
    positions = _token_index(rows)
    for text in ("Nợ 10", "10 Nợ", "Nợ", "10", "", "10.0", "– Nợ 10"):
        source = dict(text=text, block_type="list", bbox=[5, 5, 75, 20])
        for used in (set(), {(1, 0)}, {(2, 0), (4, 1)}):
            expected = _table_occurrences(source, table, rows, used)
            assert _table_occurrences(source, table, rows, used, positions=positions) == expected
            if text == "Nợ 10" and not used:
                assert [m[0]["row_idx"] for _, m in expected] == [0, 2, 3]
            if text == "10 Nợ":
                assert not expected


def test_cached_geometry_has_pass_scope():
    def item(w, y, role):
        page = SimpleNamespace(width=w, height=200)
        block = SimpleNamespace(bbox=[1, y, 55, y + 10], font_size=10, is_bold=False)
        return Occurrence(page, block, "page", "logical", role, False, "Nợ")

    items = [item(100, 1, "header"), item(101, 2, "header"), item(110, 1, "header"), item(100, 2, "footer")]
    for width in (100, 160):
        items[0].page.width = width
        compare = _cached_comparison(items)
        for a in items:
            for b in items:
                assert compare(a, b, .02) == _compatible(a, b, .02)
