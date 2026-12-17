"""Offline page, numeric and strict positional table evaluation for a frozen label manifest.

No model, extraction or network access. Scores on AI drafts are agreement only.
Invoke against an audited output and the frozen page-index file for its SHA-256.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

NUMBER = re.compile(r"\([+\-−]?\d+(?:[.,:/\-]\d+)*%?\)|[+\-−]?\d+(?:[.,:/\-]\d+)*[%‰]?")
EXACT_GRIDS = {"GRIDDED", "GRID_VISIBLE"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalized(text):
    # NFC, whitespace folding and removal of draft column separators only.
    # Preserve Vietnamese accents, case, signs and punctuation in values.
    return " ".join(unicodedata.normalize("NFC", text or "").replace("|", " ").split())


def distance(a, b):
    """Myers' exact unit-cost edit distance using Python arbitrary-length words."""
    if len(a) > len(b):
        a, b = b, a
    width = len(a)
    if not width:
        return len(b)
    mask = (1 << width) - 1
    high = 1 << (width - 1)
    lookup = {}
    for i, symbol in enumerate(a):
        lookup[symbol] = lookup.get(symbol, 0) | (1 << i)
    pos, neg, score = mask, 0, width
    for symbol in b:
        equal = lookup.get(symbol, 0)
        vertical = equal | neg
        horizontal = (((equal & pos) + pos) ^ pos) | equal
        plus = neg | ~(horizontal | pos)
        minus = pos & horizontal
        score += bool(plus & high) - bool(minus & high)
        plus = (plus << 1) | 1
        minus <<= 1
        pos = (minus | ~(vertical | plus)) & mask
        neg = plus & vertical
    return score


def table_text(table, ref):
    keys = ("row_index", "col_index") if ref else ("row_idx", "col_idx")
    values = sorted(table["cells"], key=lambda c: tuple(c[k] for k in keys))
    return " ".join((c["text_raw" if ref else "text"] or "") for c in values)


def reference_text(label):
    if "text_blocks" in label:
        # Block schemas keep the table text in separate objects. Respect the
        # annotated region flow and use each table once, including orphan tables.
        blocks = label["text_blocks"]
        tables = label["tables"]
        order = label["reading_order"].get("ordered_region_ids") or []
        grouped = {}
        for table in tables:
            grouped.setdefault(table.get("region_id"), []).append(table_text(table, True))
        items = {}
        for block in blocks:
            key = block.get("region_id")
            if block.get("block_type") != "Table" or key not in grouped:
                items.setdefault(key, []).append(block.get("text_raw") or "")
        for key, values in grouped.items():
            items.setdefault(key, []).extend(values)
        regions = dict.fromkeys([*order, *items])
        return normalized(" ".join(t for r in regions for t in items.get(r, ())))
    # Line schemas already transcribe rows. Never append the cell texts again.
    lines = label["text_lines"]
    order = (label.get("reading_order") or {}).get("line_ids_in_order")
    if order is not None:
        by_id = {line["line_id"]: line for line in lines}
        require(len(order) == len(lines) == len(by_id) and set(order) == set(by_id), "Invalid GT flow")
        lines = [by_id[k] for k in order]
    return normalized(" ".join(line.get("text_raw") or "" for line in lines))


def extracted_text(page, prefix):
    n = page["page_num"]
    items = {}
    for kind, values in (("b", page["blocks"]), ("t", page["tables"])):
        for i, obj in enumerate(values, 1):
            key = f"{prefix}:p{n:04d}:{kind}{i:04d}"
            items[key] = (obj.get("text_raw") or "") if kind == "b" else table_text(obj, False)
    flow = page["metadata"]["ordered_item_ids"]
    used = [k for k in flow if k in items]
    require(len(used) == len(items) and set(used) == set(items), f"Incomplete OCR flow p{n}")
    return normalized(" ".join(items[k] for k in used))


def score_page(label, page, prefix):
    expected, actual = reference_text(label), extracted_text(page, prefix)
    ew, aw = expected.split(), actual.split()
    en, an = NUMBER.findall(expected), NUMBER.findall(actual)
    ref, pred = label["tables"], page["tables"]
    stats = dict(pages=1, ref_chars=len(expected), hyp_chars=len(actual), char_edits=distance(expected, actual),
                 ref_words=len(ew), hyp_words=len(aw), word_edits=distance(ew, aw),
                 matched_words=(Counter(ew) & Counter(aw)).total(),
                 ref_numbers=len(en), hyp_numbers=len(an), matched_numbers=(Counter(en) & Counter(an)).total(),
                 numeric_edits=distance(en, an), empty_reference=int(not expected), empty_output=int(not actual),
                 ref_tables=len(ref), hyp_tables=len(pred), exact_shape=0, exact_table_count=int(len(ref) == len(pred)),
                 ref_cells=0, hyp_cells=sum(len(t["cells"]) for t in pred), matched_cells=0, exact_spans=0,
                 ref_numeric_cells=0, matched_numeric_cells=0, stable_cells=0, stable_matches=0,
                 stable_numeric=0, stable_numeric_matches=0, uncertain_tables=0, blank_or_unknown_cells=0,
                 uncertainties=len(label.get("uncertainties", [])), ocr_errors=page["quality"]["errors"])
    require(isinstance(stats["ocr_errors"],int), "Unexpected errors schema")
    synthetic = label.get("provenance", {}).get("actor_type") == "SYNTHETIC_REFERENCE"
    for i, table in enumerate(ref):
        stable = synthetic or table.get("grid_status") in EXACT_GRIDS
        stats["uncertain_tables"] += int(not stable)
        observed = pred[i] if i < len(pred) else None
        entries = {}
        if observed:
            stats["exact_shape"] += int((table["row_count"], table["col_count"]) ==
                                        (observed["num_rows"], observed["num_cols"]))
            for c in observed["cells"]:
                key = (c["row_idx"], c["col_idx"], c["row_span"], c["col_span"])
                # Reject ambiguous duplicate coordinates even when the text happens to match.
                entries[key] = normalized(c["text"]) if key not in entries else None
        for c in table["cells"]:
            value = normalized(c.get("text_raw"))
            if not value:
                stats["blank_or_unknown_cells"] += 1
                continue
            key = (c["row_index"], c["col_index"], c["rowspan"], c["colspan"])
            numeric = bool(NUMBER.fullmatch(value))
            match = entries.get(key) == value
            stats["ref_cells"] += 1
            stats["matched_cells"] += int(match)
            stats["exact_spans"] += int(entries.get(key) is not None)
            stats["ref_numeric_cells"] += int(numeric)
            stats["matched_numeric_cells"] += int(numeric and match)
            stats["stable_cells"] += int(stable)
            stats["stable_matches"] += int(stable and match)
            stats["stable_numeric"] += int(stable and numeric)
            stats["stable_numeric_matches"] += int(stable and numeric and match)
    return stats


def rates(counts):
    def ratio(a, b):
        return counts[a] / counts[b] if counts[b] else None
    return dict(cer=ratio("char_edits", "ref_chars"), wer=ratio("word_edits", "ref_words"),
                word_recall=ratio("matched_words", "ref_words"),
                num_recall=ratio("matched_numbers", "ref_numbers"), num_precision=ratio("matched_numbers", "hyp_numbers"),
                number_sequence_error=ratio("numeric_edits", "ref_numbers"),
                shape_recall=ratio("exact_shape", "ref_tables"), shape_precision=ratio("exact_shape", "hyp_tables"),
                count_agreement=ratio("exact_table_count", "pages"),
                span_recall=ratio("exact_spans", "ref_cells"), cell_recall=ratio("matched_cells", "ref_cells"),
                numeric_cell_recall=ratio("matched_numeric_cells", "ref_numeric_cells"),
                stable_cell_recall=ratio("stable_matches", "stable_cells"),
                stable_numeric_recall=ratio("stable_numeric_matches", "stable_numeric"))


def evaluate(index, folder, destination):
    data = read(index)
    manifest = read(folder / "manifest.json")
    receipt = read(folder / "ocr_receipt.json")
    completion = read(folder / "COMPLETED.json")
    digest, size = data["pdf_sha"], data["pages"]
    require(sha(data["pdf"]) == digest == sha(manifest["file_path"]), "Full PDF digest mismatch")
    require(manifest["file_hash"] == digest[:16], "Manifest mismatch")
    require(size == manifest["total_pages"] == manifest["pages_processed"], "Partial document")
    ids = set(range(1, size + 1))
    require({int(n) for n in data["labels"]} == ids and len(data["labels"]) == size, "Incomplete labels")
    require({p.name for p in (folder / "pages").glob("page-*.json")} ==
            {f"page-{n:04d}.json" for n in ids}, "Incomplete extraction")
    actors = set()
    totals = Counter()
    rows = []
    for n in sorted(ids):
        entry = data["labels"][str(n)]
        key = f"pages/page-{n:04d}.json"
        path = folder / key
        require(sha(entry["path"]) == entry["sha256"], "Label drift")
        require(sha(path) == receipt["files"][key] == completion["files"][key], "Page receipt mismatch")
        page, label = read(path), read(entry["path"])
        require(n == label["page_number"] == page["page_num"] and digest == label["pdf_sha256"].lower(), "Page mismatch")
        actors.add(label["provenance"]["actor_type"])
        counts = score_page(label, page, digest[:16])
        totals.update(counts)
        rows.append(dict(page=n, page_type=page.get("page_type"), ref_type=label.get("kind", label.get("page_type")),
                         schema="block" if "text_blocks" in label else "line", **counts, **rates(counts),
                         page_sha=receipt["files"][key], label_sha=entry["sha256"]))
    summary = dict(document=Path(data["pdf"]).stem, pdf_sha=digest, group=data["group"], actors=sorted(actors),
                   schema=sorted({r["schema"] for r in rows}), scope="draft_agreement" if actors == {"AI"} else
                   "synthetic_reference" if actors == {"SYNTHETIC_REFERENCE"} else "unverified",
                   source=manifest["source_fingerprint"], ocr_identity=receipt["ocr_identity"],
                   validation=completion["validation_status"], index_sha=sha(index), receipt_sha=sha(folder/"ocr_receipt.json"),
                   evaluator_sha=sha(__file__), directory=str(folder.resolve()), counts=dict(totals), rates=rates(totals))
    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "pages.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (destination / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    parser.add_argument("document", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = evaluate(args.index, args.document, args.out)
    print(result["document"], result["scope"], result["counts"]["pages"], result["rates"])
