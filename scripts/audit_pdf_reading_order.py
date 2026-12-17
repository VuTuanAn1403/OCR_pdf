"""Read-only reading order diagnosis by non-overlapping, unique word anchors."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.score_pdf_labels import extracted_text, reference_text, read, require, sha


def anchors(reference, observed, width=5):
    """Fixed reference tiling, exact uniqueness on both pages. No OCR rewriting."""
    require(type(width) is int and width > 0, "Invalid anchor width")
    r, p = reference.split(), observed.split()

    def positions(tokens):
        found = {}
        for j in range(len(tokens)-width+1):
            key = tuple(tokens[j:j+width])
            found[key] = None if key in found else j
        return found

    expected, predicted = positions(r), positions(p)
    used = set()
    pairs = []
    for i in range(0, len(r)-width+1, width):
        key = tuple(r[i:i+width])
        j = predicted.get(key)
        if expected.get(key) != i or j is None or not used.isdisjoint(range(j, j+width)):
            continue
        used.update(range(j, j+width))
        pairs.append((i, j))
    return pairs


def displacement(pairs):
    """Minimum number of matched anchors outside a strictly increasing subsequence."""
    tails = []
    for _, position in pairs:
        i = bisect_left(tails, position)
        if i == len(tails):
            tails.append(position)
        else:
            tails[i] = position
    return len(pairs)-len(tails)


def page_rows(index, evaluation):
    locked, score = read(index), read(evaluation/"summary.json")
    require(score["index_sha"] == sha(index), "Different label index")
    require(score["evaluator_sha"] == sha(Path(__file__).with_name("score_pdf_labels.py")), "Different evaluator")
    path = Path(score["directory"])
    with (evaluation/"pages.csv").open(encoding="utf-8-sig") as stream:
        scored = list(csv.DictReader(stream))
    require(len(scored) == locked["pages"], "Incomplete page set")
    for i, row in enumerate(scored, 1):
        fp = path/"pages"/f"page-{i:04d}.json"
        source = locked["labels"][str(i)]
        require(int(row["page"]) == i and sha(fp) == row["page_sha"] and
                sha(source["path"]) == source["sha256"] == row["label_sha"], "Evidence mismatch")
        r = reference_text(read(source["path"]))
        h = extracted_text(read(fp), locked["pdf_sha"][:16])
        pairs = anchors(r, h)
        yield dict(document=score["document"], page=i, group=score["scope"], page_type=row["page_type"],
                   ref_words=len(r.split()), matched_words=int(row["matched_words"]),
                   ref_tables=int(row["ref_tables"]), hyp_tables=int(row["hyp_tables"]),
                   char_edits=int(row["char_edits"]), ref_chars=int(row["ref_chars"]),
                   anchors=len(pairs), outside_lis=displacement(pairs), coverage=5*len(pairs)/len(r.split()) if r else None,
                   disordered=displacement(pairs)/len(pairs) if len(pairs) >= 2 else None,
                   word_offsets=json.dumps(pairs, separators=(",", ":")), observed_sha=row["page_sha"], reference_sha=row["label_sha"])


def run(results, out):
    rows, totals = [], []
    for index, scored in results:
        pages = list(page_rows(index, scored))
        rows.extend(pages)
        for name, group in (("all", pages), ("tables", [r for r in pages if r["ref_tables"]]),
                            ("no_tables", [r for r in pages if not r["ref_tables"]])):
            if not group:
                continue
            counts = Counter()
            for r in group:
                counts.update({k: r[k] for k in ["ref_words", "matched_words", "char_edits", "ref_chars"]})
                if r["anchors"] >= 2:
                    counts.update(eligible=1, anchors=r["anchors"], outside_lis=r["outside_lis"])
            totals.append(dict(document=group[0]["document"], scope=name, pages=len(group), eligible=counts["eligible"],
                               anchors=counts["anchors"], outside_lis=counts["outside_lis"],
                               displaced=counts["outside_lis"]/counts["anchors"] if counts["anchors"] else None,
                               eligible_word_coverage=counts["anchors"]*5/counts["ref_words"] if counts["ref_words"] else None,
                               cer=counts["char_edits"]/counts["ref_chars"] if counts["ref_chars"] else None,
                               word_recall=counts["matched_words"]/counts["ref_words"] if counts["ref_words"] else None))
    require(bool(rows), "No results")
    out.mkdir(parents=True, exist_ok=False)
    for name, values in [("pages", rows), ("by_document", totals)]:
        with (out/(name+".csv")).open("x", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    print("pages", len(rows), "documents", len(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("refs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("evaluations", type=Path, nargs="+")
    args = parser.parse_args()
    inputs = [(args.refs / (read(dest/"summary.json")["pdf_sha"]+".json"), dest) for dest in args.evaluations]
    run(inputs, args.output)
