"""Score five Vietnamese tones on frozen, audited page pairs. No OCR imports."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from unicodedata import normalize

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.scientific_evaluation.ocr_metric import COMBINING_TONE_MARKS
from scripts.audit_pdf_structure import align, report
from scripts.score_pdf_labels import evaluate, extracted_text, read, reference_text, require, sha

TONES = tuple(COMBINING_TONE_MARKS.values())
ALL = ("none", *TONES)


def tone(char):
    return next((COMBINING_TONE_MARKS[c] for c in normalize("NFD", char or "")
                 if c in COMBINING_TONE_MARKS), "none")


def count_pairs(expected, actual):
    """Stay on the same NFC edit path as the structure audit, also count additions."""
    pairs = align(normalize("NFC", expected), normalize("NFC", actual))
    matrix, edits = Counter(), Counter()
    for a, b in pairs:
        matrix[tone(a), tone(b)] += 1
        if a != b:
            edits["insert" if a is None else "delete" if b is None else "substitute"] += 1
    return matrix, edits


def summarize(matrix):
    per_tone = {}
    for a in TONES:
        ref = sum(matrix[a, b] for b in ALL)
        correct = matrix[a, a]
        per_tone[a] = dict(reference=ref, correct=correct, missing=matrix[a, "none"],
                           wrong=ref-correct-matrix[a, "none"], extra=matrix["none", a],
                           recall=correct/ref if ref else None)
    counts = {k: sum(v[k] for v in per_tone.values()) for k in
              ("reference", "correct", "missing", "wrong", "extra")}
    errors = sum(counts[k] for k in ("missing", "wrong", "extra"))
    n = counts["reference"]
    return dict(**counts, errors=errors, accuracy=1-errors/n if n else None,
                threshold_met=errors*10000 <= 101*n if n else None,
                per_tone=per_tone, matrix={a: {b: matrix[a, b] for b in ALL} for a in ALL})


def score(index: Path, document: Path, dest: Path):
    base = evaluate(index, document, dest)
    report(index, dest, dest/"structure")
    lock = read(index)
    require(sha(index) == base["index_sha"], "Index changed")
    files = read(document/"ocr_receipt.json")["files"]
    require(sha(document/"ocr_receipt.json") == base["receipt_sha"], "Receipt changed")
    totals, edit_counts, pages = Counter(), Counter(), []
    for n in range(1, lock["pages"]+1):
        key = f"pages/page-{n:04d}.json"
        entry = lock["labels"][str(n)]
        require(sha(document/key) == files[key] and sha(entry["path"]) == entry["sha256"], "Input drift")
        label = read(entry["path"])
        matrix, edits = count_pairs(reference_text(label), extracted_text(read(document/key), lock["pdf_sha"][:16]))
        totals.update(matrix)
        edit_counts.update(edits)
        pages.append(dict(page=n, original=label.get("original_page"), edits=dict(edits), **summarize(matrix)))
    counts = base["counts"]
    require(sum(edit_counts.values()) == counts["char_edits"], "CER path differs")
    result = dict(scope=base["scope"], independent_acceptance="NOT_EVALUATED",
                  pdf_sha=base["pdf_sha"], scorer_sha=sha(__file__), summary_sha=sha(dest/"summary.json"),
                  edits=dict(edit_counts), aggregate=summarize(totals), pages=pages)
    with (dest/"tones.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "document", "dest"):
        parser.add_argument(name, type=Path)
    result = score(**vars(parser.parse_args()))
    print(result["scope"], result["aggregate"]["accuracy"], result["independent_acceptance"])
