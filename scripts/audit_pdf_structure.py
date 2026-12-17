"""Read-only secondary evaluation after score_pdf_labels. No production dependencies.

Optional geometry-only proposals remain in a sidecar, never modifying OCR, HTML,
provenance, or GT. Score the proposals only after creating them without labels.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import csv
import json
import math
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.score_pdf_labels import extracted_text, reference_text, require, sha, read, score_page, rates


def align(ref, hyp):
    """Myers bit vectors per column, same tie order as ocr_metric.levenshtein_align."""
    n, m = len(ref), len(hyp)
    if not n or not m:
        return [(v, None) for v in ref] + [(None, v) for v in hyp]
    require(n * m <= 400_000_000, "Page exceeds offline alignment budget. Keep explicitly unscored.")
    mask = (1 << n) - 1
    lookup = {}
    for i, key in enumerate(ref):
        lookup[key] = lookup.get(key, 0) | (1 << i)
    pos, neg = mask, 0
    columns = [(pos, neg)]
    for key in hyp:
        eq = lookup.get(key, 0)
        x = eq | neg
        d = (((eq & pos) + pos) ^ pos) | eq
        plus = ((neg | ~(d | pos)) << 1) | 1
        minus = (pos & d) << 1
        pos, neg = (minus | ~(x | plus)) & mask, plus & x
        columns.append((pos, neg))

    def cost(i, j):
        a, b = columns[j]
        prefix = (1 << i) - 1
        return j + (a & prefix).bit_count() - (b & prefix).bit_count()

    i, j = n, m
    pairs = []
    while i or j:
        value = cost(i, j)
        if i and j and value == cost(i-1, j-1) + (ref[i-1] != hyp[j-1]):
            i -= 1
            j -= 1
            pairs.append((ref[i], hyp[j]))
        elif i and value == cost(i-1, j) + 1:
            i -= 1
            pairs.append((ref[i], None))
        else:
            require(j and value == cost(i, j-1)+1, "Invalid alignment path")
            j -= 1
            pairs.append((None, hyp[j]))
    return pairs[::-1]


def slots(expected, actual, char_edits):
    from benchmark.scientific_evaluation import ocr_metric
    pairs = align(expected, actual)
    require(sum(a != b for a, b in pairs) == char_edits, "Character edits mismatch")
    dser = ocr_metric._dser_strict_from_pairs(pairs, "visible_strict_v1")
    der = ocr_metric._der_v1_from_pairs(pairs, "visible_strict_v1")
    require(der["ref_diacritics"] == dser["ref_slots"], "Slot count mismatch")
    return dict(dser_errors=dser["dser_errors"], der_errors=der["diacritic_errors"],
                slots=dser["ref_slots"], base_mismatches=dser["base_mismatch_slots"])


def column_conflicts(table):
    """Left-to-right hypothesis for full rows with disjoint and consistent columns.

    Only inspect geometry and indices. A merged, partial or rotated row is not
    reinterpreted. A second complete row must support each column's x-range.
    """
    if table.get("provenance", {}).get("table_orientation") != "rot_0":
        return []
    width = table["num_cols"]
    if type(width) is not int or width < 2:
        return []
    rows = defaultdict(list)
    blocked = set()
    for idx, cell in enumerate(table["cells"]):
        r = cell["row_idx"]
        if cell["row_span"] != 1 or cell["col_span"] != 1:
            blocked.update(range(r, r+cell["row_span"]))
        rows[r].append((idx, cell))
    complete = []
    for r, items in rows.items():
        if r in blocked or len(items) != width or sorted(v["col_idx"] for _, v in items) != list(range(width)):
            continue
        boxes = [v.get("bbox") for _, v in items]
        if not all(b and len(b) == 4 and all(math.isfinite(z) for z in b)
                   and b[0] < b[2] and b[1] < b[3] for b in boxes):
            continue
        if max(b[1] for b in boxes) >= min(b[3] for b in boxes):
            continue
        line = sorted(items, key=lambda x: x[1]["bbox"][0])
        if any(a[1]["bbox"][2] >= b[1]["bbox"][0] for a, b in zip(line, line[1:])):
            continue
        complete.append(line)
    if len(complete) < 2:
        return []
    for i in range(width-1):
        if max(row[i][1]["bbox"][2] for row in complete) >= min(row[i+1][1]["bbox"][0] for row in complete):
            return []
    return [dict(cell=index, row=c["row_idx"], old_col=c["col_idx"], new_col=j)
            for line in complete for j, (index, c) in enumerate(line) if c["col_idx"] != j]


def shadow(page):
    tables, conflicts = [], []
    for i, table in enumerate(page["tables"]):
        changes = column_conflicts(table)
        cells = list(table["cells"])
        for change in changes:
            j = change["cell"]
            cells[j] = dict(cells[j], col_idx=change["new_col"])
            conflicts.append(dict(table=i, **change))
        tables.append(dict(table, cells=cells))
    return dict(page, tables=tables), conflicts


def report(index, scored, dest, *, shadow_columns=False):
    from benchmark.scientific_evaluation import ocr_metric
    lock, summary = read(index), read(scored/"summary.json")
    require(summary["index_sha"] == sha(index) and lock["pdf_sha"] == summary["pdf_sha"], "Index mismatch")
    require(summary["evaluator_sha"] == sha(Path(__file__).with_name("score_pdf_labels.py")), "Scorer mismatch")
    folder = Path(summary["directory"])
    with (scored/"pages.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    require([int(r["page"]) for r in rows] == list(range(1, lock["pages"]+1)), "Missing page")
    original, proposed, extra = Counter(), Counter(), Counter()
    details, proposals = [], []
    for row in rows:
        n = int(row["page"])
        path = folder/"pages"/f"page-{n:04d}.json"
        entry = lock["labels"][str(n)]
        require(sha(path) == row["page_sha"] and sha(entry["path"]) == entry["sha256"] == row["label_sha"], "Input drift")
        page = read(path)
        hypothesis, conflicts = shadow(page) if shadow_columns else (page, [])
        # The alternative above has no access to any reference text or cell.
        label = read(entry["path"])
        prefix = lock["pdf_sha"][:16]
        require(n == page["page_num"] == label["page_number"], "Page drift")
        before = {k: int(row[k]) for k in summary["counts"]}
        d = slots(reference_text(label), extracted_text(page, prefix), before["char_edits"])
        after = score_page(label, hypothesis, prefix) if conflicts else before
        delta = {f"delta_{key}": after[key] - before[key] for key in
                 ("matched_cells", "matched_numeric_cells", "stable_numeric_matches", "char_edits", "word_edits")}
        original.update(before)
        proposed.update(after)
        extra.update(d)
        details.append(dict(page=n, **d, conflicts=len(conflicts), **delta))
        if conflicts:
            proposals.append(dict(page=n, page_sha=row["page_sha"], candidates=conflicts))
    require(dict(original) == summary["counts"], "Different reference scoring")
    result = dict(document=summary["document"], pdf_sha=summary["pdf_sha"], script=sha(__file__),
                  scorer=summary["evaluator_sha"], slots_source=sha(ocr_metric.__file__),
                  summary_sha=sha(scored/"summary.json"), diagnostic_only=True,
                  shadow_columns=shadow_columns, page_count=len(rows), slot_counts=dict(extra),
                  dser=extra["dser_errors"]/extra["slots"] if extra["slots"] else None,
                  der=extra["der_errors"]/extra["slots"] if extra["slots"] else None,
                  flagged_pages=len(proposals), flagged_cells=sum(r["conflicts"] for r in details),
                  original_rates=rates(original), shadow_rates=rates(proposed), shadow_counts=dict(proposed),
                  pages_with_worse_cer=sum(r["delta_char_edits"] > 0 for r in details),
                  pages_with_lost_numeric_matches=sum(r["delta_matched_numeric_cells"] < 0 for r in details))
    dest.mkdir(parents=True, exist_ok=False)
    with (dest/"diagnostics.csv").open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    for file, data in [("summary.json", result), ("column_proposals.json", proposals)]:
        with (dest/file).open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=1)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    parser.add_argument("scored", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--shadow-columns", action="store_true")
    args = parser.parse_args()
    r = report(args.index, args.scored, args.dest, shadow_columns=args.shadow_columns)
    print(r["document"], r["dser"], r["flagged_pages"], r["flagged_cells"], r["pages_with_lost_numeric_matches"])
