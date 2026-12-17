"""Read-only tracing of table cells that lack complete token-to-source links.

These hints are for human review. They never grant table ownership, rewrite
tokens, consume source occurrences, or affect OCR scores.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.score_pdf_labels import read, require, sha


def tokens(text):
    return unicodedata.normalize("NFC", text or "").split()


def valid_box(b):
    return (isinstance(b, (list, tuple)) and len(b) == 4
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in b)
            and b[0] < b[2] and b[1] < b[3])


def overlaps(a, b):
    return (valid_box(a) and valid_box(b) and max(a[0], b[0]) < min(a[2], b[2])
            and max(a[1], b[1]) < min(a[3], b[3]))


def explain(value, candidates):
    """Exact NFC token runs only. A run may span multiple lines of the image."""
    words = tokens(value)
    ordered = sorted(candidates, key=lambda s: (s["bbox"][1], s["bbox"][0], s["source_id"]))
    if not words or not ordered:
        return "UNRESOLVED", []
    if len(words) > 128 or len(ordered) > 24:
        return "LIMIT", []
    # Count up to two distinct paths in reading order. Never reuse one line.
    paths = {0: [[]]}
    for s in ordered:
        line = tokens(s["text_raw"])
        if len(line) > 256:
            return "LIMIT", []
        before = [(k, list(v)) for k, v in paths.items() if k < len(words)]
        for start, prefixes in before:
            for offset, token in enumerate(line):
                if token != words[start]:
                    continue
                # Require a line suffix for a transition into another line,
                # and a prefix when the cell has already used an earlier line.
                if start and offset:
                    continue
                count = min(len(line)-offset, len(words)-start)
                if line[offset:offset+count] != words[start:start+count]:
                    continue
                end = start + count
                segment = dict(source_id=s["source_id"], source_tokens=[offset, offset+count],
                               cell_tokens=[start, end], whole_line=count == len(line))
                bucket = paths.setdefault(end, [])
                for prefix in prefixes:
                    if len(bucket) < 2:
                        bucket.append([*prefix, segment])
    hits = paths.get(len(words), [])
    if not hits:
        return "UNRESOLVED", []
    if len(hits) > 1:
        return "AMBIGUOUS", hits
    if len(hits[0]) > 1:
        return "MULTI_LINE", hits
    return ("EXACT_LINE" if hits[0][0]["whole_line"] else "FRAGMENT"), hits


def trace_page(page):
    meta = page["metadata"]
    sources = meta["text_evidence"]["items"]
    keys = Counter(v.get("source_id") for v in sources)
    dispositions = meta.get("source_dispositions", {})
    claimed = set()
    for obj in [*page["tables"], *page.get("formulas", [])]:
        origin = obj.get("provenance", {})
        claimed.update(origin.get("derived_from_source_ids") or [])
        claimed.update(origin.get("source_occurrence_mapping") or {})
    available = []
    for v in sources:
        sid = v.get("source_id")
        if (not sid or keys[sid] != 1 or sid in claimed or v.get("protected_from_furniture")
                or dispositions.get(sid, {}).get("status") != "KEPT_FOR_REVIEW"):
            continue
        raw = v.get("text_raw") or ""
        if not raw or sha256(raw.encode("utf-8")).hexdigest()[:8] != v.get("raw_text_sha8"):
            continue
        if tokens(v.get("text")) != tokens(raw):
            continue
        available.append(dict(source_id=sid, text_raw=raw, bbox=v.get("bbox"),
                              reason=dispositions[sid].get("reason")))
    for number, table in enumerate(page["tables"], 1):
        mapping = table.get("provenance", {}).get("source_occurrence_mapping") or {}
        bound = defaultdict(list)
        for sid, refs in mapping.items():
            for ref in refs:
                bound[ref["cell_index"]].append((sid, ref))
        for index, cell in enumerate(table["cells"]):
            text = cell.get("text") or ""
            words = tokens(text)
            if not words:
                continue
            refs = bound[index]
            covered = Counter(ref["token_index"] for sid, ref in refs
                              if keys[sid] == 1 and ref["row_idx"] == cell["row_idx"]
                              and ref["col_idx"] == cell["col_idx"])
            if covered == Counter(range(len(words))) and len(refs) == len(words):
                continue
            box = cell.get("bbox")
            nearby = [v for v in available if overlaps(box, v["bbox"])]
            if refs:
                status, hints = "PARTIAL_LINK", []
            else:
                status, hints = explain(text, nearby)
            yield dict(page=page["page_num"], table=number, cell_index=index, row=cell["row_idx"]+1,
                       column=cell["col_idx"]+1, bbox=box, text=text, status=status,
                       covered_tokens=sorted(covered), candidates=nearby, paths=hints, needs_review=True)


def render_html(rows):
    kinds = {"EXACT_LINE": "Khớp trọn dòng", "FRAGMENT": "Khớp một phần dòng",
             "MULTI_LINE": "Khớp qua nhiều dòng", "UNRESOLVED": "Chưa tìm được chuỗi khớp",
             "PARTIAL_LINK": "Liên kết token chưa đầy đủ", "AMBIGUOUS": "Nhiều khả năng",
             "LIMIT": "Vượt giới hạn tra cứu"}
    html = ['<!doctype html><html lang="vi"><meta charset="utf-8"><title>Đối chiếu nguồn ô bảng</title>'
            '<style>body{font:16px/1.5 Segoe UI,sans-serif;background:#eff4f5;color:#143947;margin:3% 6%}'
            'article{padding:18px 24px;margin:16px auto;background:white;overflow-wrap:anywhere}'
            'h2{font-size:18px}small{color:#42626d}b{color:#84391f}mark{background:#c9eadc;color:#12382d}'
            'img{max-width:100%;max-height:340px}p{margin:6px 0}</style>'
            '<h1>Đối chiếu nguồn ô bảng</h1><p>Tô xanh phần chữ trùng trong dòng OCR ở gần ô. '
            'Chữ trùng vẫn có thể sai hàng hoặc cột. Tất cả mục đều cần duyệt. Không thay đổi bản gốc.</p>']
    for row in rows:
        html.append(f'<article><small>Trang {row["page"]} · Bảng {row["table"]} · Hàng {row["row"]} · '
                    f'Cột {row["column"]}</small><h2>{kinds[row["status"]]}</h2>'
                    f'<p><b>Nội dung ô</b>　{escape(row["text"])}</p>')
        if row.get("crop"):
            html.append(f'<img loading="lazy" alt="Ảnh vùng bảng" src="{row["crop"]}">')
        links = row["paths"][0] if len(row["paths"]) == 1 else []
        selected = {s["source_id"]: s["source_tokens"] for s in links}
        for ref in row["candidates"]:
            key = ref["source_id"]
            start, end = selected.get(key, (0, 0))
            text = " ".join("<mark>"+escape(w)+"</mark>" if start <= i < end else escape(w)
                            for i, w in enumerate(tokens(ref["text_raw"])))
            html.append(f'<p><small>{escape(key)}</small>　{text}</p>')
        html.append("</article>")
    return "\n".join(html)+"</html>"


def build(document, dest):
    import pymupdf
    from ocr_pipeline.document import valid_ocr
    from scripts.build_ocr_review import crop_page
    require(not dest.resolve().is_relative_to(document.resolve()), "Choose an external directory")
    receipt = read(document/"ocr_receipt.json")
    require(valid_ocr(document, receipt["ocr_identity"]), "Invalid OCR receipt")
    manifest, completed = read(document/"manifest.json"), read(document/"COMPLETED.json")
    source = Path(manifest["file_path"])
    digest = sha(source)
    require(digest[:16] == manifest["file_hash"], "Document mismatch")
    rows = []
    with pymupdf.open(source) as pdf:
        require(len(pdf) == manifest["total_pages"] == manifest["pages_processed"], "Partial run")
        dest.mkdir(parents=True, exist_ok=False)
        (dest/"crops").mkdir()
        for page_num, image in enumerate(pdf, 1):
            key = f"pages/page-{page_num:04d}.json"
            require(sha(document/key) == receipt["files"][key] == completed["files"][key], "Page drift")
            page = read(document/key)
            require(page["page_num"] == page_num and digest ==
                    page["metadata"]["pdf_render_view"]["source_pdf_sha256"], "Invalid source")
            issues = list(trace_page(page))
            views = []
            for row in issues:
                boxes = [box for box in [row["bbox"], *(c["bbox"] for c in row["candidates"])] if valid_box(box)]
                hull = None
                if boxes:
                    hull = [op(b[i] for b in boxes) for i, op in enumerate((min, min, max, max))]
                views.append(dict(page=page_num, bbox=hull))
            crop_page(image, page, views, dest)
            for row, view in zip(issues, views, strict=True):
                row.update(crop=view.get("crop"), crop_bbox=view["bbox"])
            rows.extend(issues)
    summary = dict(pdf_sha=digest, receipt_sha=sha(document/"ocr_receipt.json"), script=sha(__file__),
                   review_only=True, flagged=len(rows), by_status=dict(Counter(v["status"] for v in rows)))
    with (dest/"trace.json").open("x", encoding="utf8") as f:
        json.dump(dict(summary=summary, rows=rows), f, ensure_ascii=False, indent=2, allow_nan=False)
    (dest/"index.html").write_text(render_html(rows), encoding="utf8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    parser.add_argument("dest", type=Path)
    print(build(**vars(parser.parse_args())))
