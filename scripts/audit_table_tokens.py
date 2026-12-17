"""Read-only OCR table audit. Check each occurrence against frozen line evidence.

This command cannot grant ownership, change a prediction or establish accuracy.
The OCR receipt and original PDF are the only inputs. No labels are read.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from ocr_text.numeric_guard import preserves_numeric_evidence
from scripts.audit_table_evidence import tokens, valid_box
from scripts.score_pdf_labels import read, require, sha


def _words(source, disposition, reasons):
    raw = source.get("text_raw")
    if not raw or sha256(raw.encode("utf-8")).hexdigest()[:8] != source.get("raw_text_sha8"):
        reasons.add("RAW_HASH")
    words = tokens(source.get("text"))
    if words != tokens(raw):
        reasons.add("RAW_CHANGED")
    excluded = disposition.get("excluded_presentation_tokens", [])
    if excluded:
        # A recorded list decoration may be omitted. Never suppress a number,
        # a currency symbol or a minus just because it precedes another token.
        if (source.get("block_type") in ("list", "list_item") and len(words) > 1
                and words[0] in ("-", "–", "•", "●", "▪") and words[1][0].isalpha()
                and excluded == words[:1] and preserves_numeric_evidence(source["text"], " ".join(words[1:]))):
            words = words[1:]
        else:
            reasons.add("EXCLUSION")
    return words


def audit_page(page):
    """Count distinct physical cell/token positions, never distinct strings."""
    meta = page["metadata"]
    sources = defaultdict(list)
    for item in meta["text_evidence"]["items"]:
        sources[item.get("source_id")].append(item)
    status = meta.get("source_dispositions", {})
    formulas = {sid for f in page.get("formulas", [])
                for sid in f.get("provenance", {}).get("derived_from_source_ids", [])}
    owners = defaultdict(set)
    tables = page["tables"]
    for i, table in enumerate(tables):
        proof = table.get("provenance", {})
        for sid in set(proof.get("derived_from_source_ids") or []) | set(proof.get("source_occurrence_mapping") or {}):
            owners[sid].add(i)
    totals = Counter(tables=len(tables))
    findings = []
    mapped = set()
    for i, table in enumerate(tables):
        cells = table["cells"]
        proof = table.get("provenance", {})
        parents = Counter(proof.get("derived_from_source_ids") or [])
        words = [tokens(c.get("text")) for c in cells]
        ranks, positions = {}, Counter()
        for j in sorted(range(len(cells)), key=lambda j: (cells[j]["row_idx"], cells[j]["col_idx"])):
            row = cells[j]["row_idx"]
            for k in range(len(words[j])):
                ranks[j, k] = (row, positions[row])
                positions[row] += 1
        claimed, accepted = Counter(), Counter()
        problems, links = defaultdict(set), defaultdict(set)
        for sid, refs in (proof.get("source_occurrence_mapping") or {}).items():
            mapped.add(sid)
            totals["mapped_lines"] += 1
            totals["references"] += len(refs)
            disposition = status.get(sid, {})
            reasons = set()
            if not sid or len(sources[sid]) != 1:
                reasons.add("SOURCE_ID")
                line = []
            else:
                line = _words(sources[sid][0], disposition, reasons)
                if sources[sid][0].get("protected_from_furniture"):
                    reasons.add("PROTECTED")
            if (not table.get("table_id") or disposition.get("status") != "REPLACED_BY_TABLE"
                    or disposition.get("table_id") != table["table_id"] or parents[sid] != 1):
                reasons.add("OWNER")
            if len(owners[sid]) != 1 or sid in formulas:
                reasons.add("MULTIPLE_OWNERS")
            path, values, affected = [], [], set()
            if not refs:
                reasons.add("EMPTY_MAPPING")
            for ref in refs:
                j, k = ref.get("cell_index"), ref.get("token_index")
                if type(j) is not int or not 0 <= j < len(cells):
                    reasons.add("CELL_INDEX")
                    continue
                affected.add(j)
                if any(type(ref.get(key)) is not int or ref[key] != cells[j][key] for key in ("row_idx", "col_idx")):
                    reasons.add("CELL_ADDRESS")
                if type(k) is not int or (j, k) not in ranks:
                    reasons.add("TOKEN_INDEX")
                    continue
                claimed[j, k] += 1
                path.append((j, k))
                values.append(words[j][k])
            if values != line:
                reasons.add("TOKEN_VALUE")
            if path:
                row, offset = ranks[path[0]]
                if any(ranks[key] != (row, offset + t) for t, key in enumerate(path)):
                    reasons.add("ORDER")
            if not reasons:
                accepted.update(path)
            for j in affected or {None}:
                links[j].add(sid)
                problems[j].update(reasons)

        for j, pieces in enumerate(words):
            if not pieces and not problems[j]:
                continue
            totals["nonempty_cells"] += int(bool(pieces))
            totals["tokens"] += len(pieces)
            missing, duplicate, invalid = [], [], []
            for k in range(len(pieces)):
                if not claimed[j, k]:
                    missing.append(k)
                elif claimed[j, k] != 1:
                    duplicate.append(k)
                elif accepted[j, k] != 1:
                    invalid.append(k)
            totals["missing_tokens"] += len(missing)
            totals["duplicate_tokens"] += len(duplicate)
            totals["invalid_tokens"] += len(invalid)
            totals["linked_tokens"] += len(pieces) - len(missing) - len(duplicate) - len(invalid)
            if missing:
                problems[j].add("MISSING")
            if duplicate:
                problems[j].add("DUPLICATE")
            if not problems[j]:
                totals["fully_linked_cells"] += 1
                continue
            cell = cells[j]
            findings.append(dict(page=page["page_num"], table=i+1, cell_index=j,
                                 row=cell["row_idx"]+1, column=cell["col_idx"]+1,
                                 text=cell.get("text"), bbox=cell.get("bbox") or table.get("bbox"),
                                 issues=sorted(problems[j]), source_ids=sorted(links[j]),
                                 missing=missing, duplicate=duplicate, invalid=invalid))
        if problems[None]:
            findings.append(dict(page=page["page_num"], table=i+1, cell_index=None,
                                 bbox=table.get("bbox"), issues=sorted(problems[None]), source_ids=sorted(links[None])))
    for sid, disposition in status.items():
        if disposition.get("status") == "REPLACED_BY_TABLE" and sid not in mapped:
            source = sources[sid][0] if len(sources[sid]) == 1 else {}
            findings.append(dict(page=page["page_num"], table=None, cell_index=None,
                                 bbox=source.get("bbox"), issues=["ORPHAN"], source_ids=[sid]))
    for item in findings:
        item["needs_review"] = True
        item["lines"] = [dict(source_id=sid, text_raw=s.get("text_raw"), selected=s.get("text"))
                         for sid in item["source_ids"] for s in sources[sid]]
    return totals, findings


def render(rows):
    html = ['<!doctype html><html lang="vi"><meta charset="utf-8"><title>Kiểm nguồn từng ô</title>',
            '<style>body{font:16px/1.55 Segoe UI,sans-serif;margin:4% 7%;color:#172f40;background:#edf3f6}'
            'article{background:white;margin:1em 0;padding:1em;overflow-wrap:anywhere}mark{background:#ffd3ac}'
            'img{max-width:100%;max-height:360px}h2{font-size:18px}</style>',
            f'<h1>{len(rows)} mục cần kiểm nguồn</h1>',
            '<p>Phần tô màu thiếu liên kết duy nhất hợp lệ với dòng OCR. Kiểm tra lại ảnh trước khi kết luận. '
            'Mọi nội dung và số liệu OCR được giữ nguyên.</p>']
    for item in rows:
        title = f'Trang {item["page"]}'
        if item.get("table"):
            title += f' · Bảng {item["table"]}'
        if item.get("row"):
            title += f' · Hàng {item["row"]} · Cột {item["column"]}'
        html.append(f'<article><h2>{escape(title)}</h2><small>{escape(", ".join(item["issues"]))}</small>')
        ids = {i for key in ("missing", "duplicate", "invalid") for i in item.get(key, [])}
        text = " ".join(f'<mark>{escape(v)}</mark>' if i in ids else escape(v)
                        for i, v in enumerate(tokens(item.get("text"))))
        html.append(f'<p>{text}</p>')
        if item.get("crop"):
            html.append(f'<img src="{escape(item["crop"])}" alt="Vùng bảng trên PDF" loading="lazy">')
        else:
            html.append('<p>Thiếu tọa độ hợp lệ để lấy ảnh.</p>')
        for s in item["lines"]:
            html.append(f'<p><small>{escape(s["source_id"])}</small>　{escape(s["text_raw"] or "")}</p>')
        html.append('</article>')
    return "\n".join(html) + "</html>"


def build(document, dest):
    import pymupdf
    from ocr_pipeline.document import valid_ocr
    from scripts.build_ocr_review import crop_page

    require(not dest.resolve().is_relative_to(document.resolve()), "Use an external review folder")
    receipt = read(document / "ocr_receipt.json")
    require(valid_ocr(document, receipt["ocr_identity"]), "Invalid receipt")
    manifest, completion = read(document / "manifest.json"), read(document / "COMPLETED.json")
    pdf = Path(manifest["file_path"])
    digest = sha(pdf)
    require(manifest["file_hash"] == digest[:16], "PDF mismatch")
    totals, rows = Counter(), []
    with pymupdf.open(pdf) as original:
        require(len(original) == manifest["total_pages"] == manifest["pages_processed"], "Partial run")
        dest.mkdir(parents=True, exist_ok=False)
        (dest / "crops").mkdir()
        for n, image in enumerate(original, 1):
            key = f"pages/page-{n:04d}.json"
            require(sha(document/key) == receipt["files"][key] == completion["files"][key], "Page drift")
            page = read(document/key)
            require(page["page_num"] == n and page["metadata"]["pdf_render_view"]["source_pdf_sha256"] == digest,
                    "Invalid source")
            counts, issues = audit_page(page)
            totals.update(counts)
            for item in issues:
                if not valid_box(item["bbox"]):
                    item["bbox"] = None
            crop_page(image, page, issues, dest)
            rows.extend(issues)
    summary = dict(pdf_sha=digest, receipt_sha=sha(document/"ocr_receipt.json"), script_sha=sha(__file__),
                   diagnostic_only=True, counts=dict(totals), flagged=len(rows),
                   images=sum(bool(v.get("crop")) for v in rows),
                   by_issue=dict(Counter(k for v in rows for k in v["issues"])))
    (dest / "audit.json").write_text(json.dumps(dict(summary=summary, rows=rows), ensure_ascii=False,
                                               indent=2, allow_nan=False), encoding="utf-8")
    (dest / "index.html").write_text(render(rows), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    parser.add_argument("dest", type=Path)
    print(build(**vars(parser.parse_args())))
