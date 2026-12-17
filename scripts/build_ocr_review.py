"""Generate a separate review queue from verified OCR evidence, without reference labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from html import escape
import json
import math
from pathlib import Path
import re
import sys
from unicodedata import normalize

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from ocr_text.numeric_guard import preserves_numeric_evidence
from ocr_text.reading_changes import retry_changes
from scripts.audit_pdf_structure import align, column_conflicts
from scripts.score_pdf_labels import read, require, sha
from scripts.score_vietnamese_tones import COMBINING_TONE_MARKS


def tones(s):
    return [c for c in normalize("NFD", s) if c in COMBINING_TONE_MARKS]


def edit_positions(raw, selected):
    """One-based NFC offsets in each reading, never an edit to the OCR itself."""
    before, after = normalize("NFC", raw), normalize("NFC", selected)
    if before == after:
        return []
    if len(before) * len(after) > 400_000_000:
        return None  # Match the offline alignment limit, retain both readings for review.
    i = j = 0
    edits = []
    for left, right in align(before, after):
        i += left is not None
        j += right is not None
        if left != right:
            edits.append(dict(raw_pos=i if left else None, selected_pos=j if right else None,
                              before=left, after=right, tone=tones(left or "") != tones(right or "")))
    return edits


def tone_pattern(s):
    return [tones(c) for c in normalize("NFC", s)]


def ambiguous_tone(s):
    return any(len(tones(word)) > 1 for word in re.findall(r"[^\W\d_]+", normalize("NFC", s)))


def alternatives(value):
    if isinstance(value, list):
        for item in value:
            yield from alternatives(item)
    elif isinstance(value, dict):
        if value.get("text_raw"):
            yield value["text_raw"]
        for item in value.values():
            yield from alternatives(item)


def findings(page):
    """Queue signals for inspection. A reason code does not prove an OCR mistake."""
    meta = page["metadata"]
    items = meta["text_evidence"]["items"]
    sources = {v.get("source_id"): v for v in items}
    duplicates = Counter(v.get("source_id") for v in items)
    visible = Counter(v.get("source_id") for v in page["blocks"])
    owned = Counter()
    for table in page["tables"]:
        owned.update(table.get("provenance", {}).get("derived_from_source_ids", []))

    def issue(obj, codes, raw, selected, candidates=(), location="", edits=()):
        conf = obj.get("confidence")
        return dict(page=page["page_num"], location=location, source=obj.get("source_id") or "",
                    codes=", ".join(sorted(codes)), bbox=obj.get("bbox"),
                    confidence=conf if isinstance(conf, (float, int)) and math.isfinite(conf) else None,
                    raw=raw, selected=selected, candidates=list(candidates), crop="",
                    edits=edits, correction_source=obj.get("correction_source"))

    for kind, values in (("source", items), ("rejected", meta.get("rejected_ocr_lines", {}).get("items", []))):
        for obj in values:
            key = obj.get("source_id")
            raw, selected = obj.get("text_raw") or "", obj.get("text") or ""
            codes = set(obj.get("review_reason_codes") or [])
            if not key or hashlib.sha256(raw.encode()).hexdigest()[:8] != obj.get("raw_text_sha8"):
                codes.add("OCR-H02")
            if kind == "rejected":
                codes.add("OCR-R02")
            else:
                if duplicates[key] != 1 or not (visible[key] or owned[key]):
                    codes.add("OCR-H02")
                if visible[key] + owned[key] > 1 or re.search(r"([^\s\d.\-_=])\1{5,}", raw):
                    codes.add("OCR-H01")
                if meta.get("source_dispositions", {}).get(key, {}).get("status") == "KEPT_FOR_REVIEW":
                    codes.add("OCR-B02")
            edits = edit_positions(raw, selected)
            if edits is None or edits:
                codes.add("OCR-C02")
                if not preserves_numeric_evidence(raw, selected):
                    codes.add("OCR-N01")
                if edits is None:
                    codes.add("OCR-H02")
                if tones(raw) != tones(selected) or any(edit["tone"] for edit in edits or ()):
                    codes.add("OCR-T01")
            if ambiguous_tone(selected):
                codes.add("OCR-T02")
            confidence = obj.get("confidence")
            if obj.get("confidence_source") == "recognizer" and (
                not isinstance(confidence, (float, int)) or not math.isfinite(confidence)
                or not 0.8 <= confidence <= 1
            ):
                codes.add("OCR-R01")
            candidates = list(dict.fromkeys(alternatives(obj.get("recognition_provenance"))))
            if any(t != raw and
                   "".join(c for c in normalize("NFD", t) if c not in COMBINING_TONE_MARKS) ==
                   "".join(c for c in normalize("NFD", raw) if c not in COMBINING_TONE_MARKS) and
                   tone_pattern(t) != tone_pattern(raw)
                   for t in candidates):
                codes.add("OCR-T03")
            changes = retry_changes(obj.get("recognition_provenance"), raw)
            for change in changes:
                if "error" in change:
                    codes.add("OCR-H02")
                    continue
                codes.add("retry_changed")
                if change["numeric"]:
                    codes.add("retry_numeric")
                before, after = change["before"], change["after"]
                change["edits"] = edit_positions(before, after) if max(len(before), len(after)) <= 1024 else None
                if change["words"] is None or change["edits"] is None:
                    codes.add("OCR-H02")
                for word in change["words"] or []:
                    codes.add("retry_" + word["kind"])
                    if len(word["before"]) != len(word["after"]):
                        codes.add("retry_insert" if len(word["before"]) < len(word["after"]) else "retry_delete")
            if codes:
                row = issue(obj, codes, raw, selected, candidates, kind, edits)
                if changes:
                    row["retry_changes"] = changes
                yield row

    for block in page["blocks"]:
        uid = block.get("source_id")
        value = block.get("text_raw") or ""
        if not uid or uid not in sources or value != sources[uid]["text_raw"]:
            yield issue(block, {"OCR-H02"}, sources.get(uid, {}).get("text_raw"), value, location="block")
    for i, table in enumerate(page["tables"], 1):
        origin = table.get("provenance", {})
        links = defaultdict(list)
        for uid, refs in (origin.get("source_occurrence_mapping") or {}).items():
            for ref in refs:
                links[ref["cell_index"]].append(uid)
        conflicts = {r["cell"] for r in column_conflicts(table)}
        if table.get("needs_review"):
            yield issue(table, {"OCR-B02"}, "", "", location=f"Table {i}")
        for j, cell in enumerate(table["cells"]):
            value = cell.get("text") or ""
            ids = list(dict.fromkeys(links[j]))
            codes = {"OCR-B01"} if j in conflicts else set()
            if value.strip() and (not ids or any(k not in sources for k in ids)):
                codes.add("OCR-H02")
            if codes:
                raw = " ".join(sources[k]["text_raw"] for k in ids if k in sources)
                location = f"Table {i}, row {cell['row_idx']+1}, col {cell['col_idx']+1}"
                yield issue(dict(cell, source_id=" ".join(ids)), codes, raw, value, location=location)


def csv_safe(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def crop_page(page, source, rows, directory):
    import fitz
    if (source["metadata"].get("coordinate_space") or {}).get("name") != "pdf_display_points":
        return
    if abs(page.rect.width-source["width"]) > 1 or abs(page.rect.height-source["height"]) > 1:
        return
    for i, row in enumerate(rows, 1):
        box = row["bbox"]
        if not (box and len(box) == 4 and all(isinstance(v, (float, int)) and math.isfinite(v) for v in box)):
            continue
        rect = fitz.Rect(box) & page.rect
        if rect.is_empty:
            continue
        clip = (rect + (-5, -4, 5, 4)) & page.rect
        scale = min(3, 1800 / max(clip.width, clip.height))
        row["crop"] = f'crops/p{row["page"]:04d}-{i:04d}.png'
        page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False).save(str(directory/row["crop"]))


def join_risks(page, rows):
    """Locate changed word pairs at the selected partition boundaries, never edit them."""
    by_id = {item["source_id"]: item for item in page["metadata"]["text_evidence"]["items"]
             if item.get("source_id")}

    def words(text):
        return re.findall(r"\w+", normalize("NFC", text))

    for row in rows:
        if row["location"] != "source" or not row.get("retry_changes"):
            continue
        info = by_id.get(row["source"], {}).get("recognition_provenance") or {}
        for change in row["retry_changes"]:
            if change["stage"] != "long_line_retry" or "error" in change:
                continue
            reading, = (r for r in info["long_line_retry"]["readings"]
                        if r.get("rotation_clockwise_degrees", 0) == info.get("rotation_clockwise_degrees", 0))
            previous = words(change["before"])
            pairs = Counter(zip(previous, previous[1:]))
            parts = [words(segment["text_raw"]) for segment in reading["segments"]]
            for i, (front, back) in enumerate(zip(parts, parts[1:]), 1):
                left = front[-1] if front else ""
                right = back[0] if back else ""
                if pairs[left, right]:
                    pairs[left, right] -= 1
                    continue
                split = left.isdecimal() and right.isdecimal() and left + right in previous
                yield dict(page=row["page"], source=row["source"], crop=row["crop"], join=i,
                           left=left, right=right, risk="numeric_split" if split else "changed_pair",
                           before=change["before"], after=change["after"])


def build(document: Path, dest: Path):
    import fitz
    from ocr_pipeline.document import valid_ocr
    manifest = read(document/"manifest.json")
    receipt = read(document/"ocr_receipt.json")
    completion = read(document/"COMPLETED.json")
    require(valid_ocr(document, receipt["ocr_identity"]), "Invalid manifest or OCR receipt")
    pdf = Path(manifest["file_path"])
    digest = sha(pdf)
    require(manifest["file_hash"] == digest[:16], "PDF mismatch")
    all_rows = []
    joins = []
    with fitz.open(pdf) as original:
        require(len(original) == manifest["total_pages"] == manifest["pages_processed"], "Partial run")
        require(not dest.resolve().is_relative_to(document.resolve()), "Use an external review directory")
        dest.mkdir(parents=True, exist_ok=False)
        (dest/"crops").mkdir()
        for n, image in enumerate(original, 1):
            key = f"pages/page-{n:04d}.json"
            require(sha(document/key) == completion["files"][key] == receipt["files"][key], "Page drift")
            source = read(document/key)
            require(source["page_num"] == n, "Page mismatch")
            view = source["metadata"].get("pdf_render_view", {})
            require(view.get("source_pdf_sha256") == digest, "Unverified PDF source")
            rows = list(findings(source))
            crop_page(image, source, rows, dest)
            joins.extend(join_risks(source, rows))
            all_rows.extend(rows)
    with (dest/"JOIN_RISKS.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames="page source crop join left right risk before after".split())
        writer.writeheader()
        for row in joins:
            writer.writerow({k: csv_safe(v) for k, v in row.items()})
    fields = "page location source codes bbox confidence raw selected candidates crop edits correction_source retry_changes".split()
    with (dest/"OCR_ISSUES.csv").open("x", encoding="utf-8-sig", newline="") as f, (
        dest/"OCR_ISSUES.jsonl").open("x", encoding="utf-8") as log:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if k in ("edits", "retry_changes") else csv_safe(v)
                             for k, v in row.items()})
            log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    totals = Counter(c for row in all_rows for c in row["codes"].split(", "))
    status = "FAIL_TRACEABILITY" if totals["OCR-H02"] else "NEEDS_REVIEW" if all_rows else "NO_FLAGS"
    messages = {"OCR-R01": "Độ tin cậy dưới 0,80 hoặc bất thường", "OCR-R02": "Dòng bị loại",
                "OCR-C02": "Bản chọn khác chữ thô", "OCR-H02": "Cần kiểm tra liên kết nguồn",
                "OCR-H01": "Có thể lặp", "OCR-N01": "Số hoặc mã thay đổi", "OCR-T01": "Thay đổi dấu",
                "OCR-T02": "Nhiều dấu thanh trong một từ", "OCR-T03": "Các lần đọc khác dấu",
                "OCR-B01": "Thứ tự cột đáng ngờ", "OCR-B02": "Cần rà bố cục bảng"}
    messages.update(retry_changed="Đọc lại khác lần trước", retry_numeric="Số hoặc mã khác khi đọc lại",
                    retry_insert="Có thêm từ", retry_delete="Có bớt từ", retry_replace="Từ khác",
                    retry_tone="Khác dấu thanh", retry_case="Khác chữ hoa, thường")
    notes = [f"# {status} · {len(all_rows)} mục cần xem", "", "Mỗi mục có thể mang nhiều cờ. "
             "Chưa xác minh bằng nhãn độc lập. Không tự động sửa văn bản.", "", f"PDF SHA-256 `{digest}`",
             f"Receipt SHA-256 `{sha(document/'ocr_receipt.json')}`", ""]
    notes += [f"- {code} · {messages.get(code, code)} · {count}" for code, count in totals.most_common()]
    (dest/"QUALITY_SUMMARY.md").write_text("\n".join(notes)+"\n", encoding="utf-8")
    html = ['<!doctype html><html lang="vi"><meta charset="utf-8"><title>Rà soát OCR</title>'
            '<style>body{font:16px/1.55 Segoe UI,sans-serif;margin:2% 6%;background:#f2f5f6;color:#183349}'
            'article{background:white;padding:16px 22px;margin:15px 0;border-left:4px solid #b96929;'
            'overflow-wrap:anywhere}img{max-width:100%;max-height:330px}p{margin:.4em 0}small{color:#536771}'
            'h2{font-size:18px;color:#873c14}</style>',
            f'<h1>{escape(pdf.name)}</h1><p>{status} · {len(all_rows)} mục. Cờ gợi ý kiểm tra, chưa kết luận lỗi.</p>',
            '<p>Ảnh lấy từ PDF gốc. Số trang theo PDF đầu vào. Bấm ảnh để xem lớn.</p>'
            '<p>Vị trí ký tự bắt đầu từ 1 sau chuẩn hóa NFC. ∅ chỉ bên không có ký tự.</p>']
    stages = {"context_retry": "Thay đổi lề", "numeric_context_retry": "Đọc lại số",
              "long_line_retry": "Chia dòng dài"}
    html.append("<p>Chênh lệch giữa hai lần đọc cần đối chiếu ảnh. Bản đầu có thể sai.</p>")
    for row in sorted(all_rows, key=lambda r: not bool(r.get("retry_changes"))):
        html.append(f'<article><small>Trang {row["page"]} · {escape(row["location"])} · '
                    f'{escape(row["source"])} · {row["confidence"]}</small>')
        html.append('<h2>' + ' · '.join(escape(messages.get(c, c)) for c in row["codes"].split(", ")) + '</h2>')
        if row["crop"]:
            html.append(f'<a href="{row["crop"]}"><img loading="lazy" alt="Vùng nguồn" src="{row["crop"]}"></a>')
        for change in row.get("retry_changes", []):
            html.append("<h3>" + stages.get(change["stage"], "Kiểm tra nguồn") + "</h3>")
            if "error" in change:
                html.append("<p>Không truy được đầy đủ lựa chọn. Cần kiểm tra ảnh.</p>")
                continue
            for key, label in (("before", "Trước"), ("after", "Sau")):
                html.append(f'<p><b>{label}</b>　{escape(change[key])}</p>')
            for edit in change["words"] or []:
                left, right = (escape(" ".join(edit[k])) or "∅" for k in ("before", "after"))
                html.append(f'<p><small>{messages["retry_"+edit["kind"]]} · '
                            f'{edit["before_pos"] or "∅"} → {edit["after_pos"] or "∅"}</small>　'
                            f'<del>{left}</del> → <ins>{right}</ins></p>')
            if change["edits"] is None:
                html.append("<p>Cần đối chiếu trực tiếp hai chuỗi dài.</p>")
            else:
                html.append("<details><summary>Vị trí ký tự thay đổi</summary>")
                for edit in change["edits"]:
                    left, right = (escape(repr(edit[k])) if edit[k] else "∅" for k in ("before", "after"))
                    html.append(f'<p>{edit["raw_pos"] or "∅"} {left} → '
                                f'{edit["selected_pos"] or "∅"} {right}</p>')
                html.append("</details>")
        for k, label in (("raw", "Bản OCR được chọn"), ("selected", "Sau xử lý")):
            if row[k] and (k == "raw" or row[k] != row["raw"]):
                html.append(f'<p><b>{label}</b>　{escape(row[k])}</p>')
        if row["edits"] is None:
            html.append("<p>Quá giới hạn căn chỉnh. Cần đối chiếu hai chuỗi.</p>")
        elif row["edits"]:
            reason = escape(str(row["correction_source"] or "Chưa ghi nguồn thay đổi"))
            html.append(f'<details open><summary>{reason} · {len(row["edits"])} thay đổi</summary>')
            for change in row["edits"]:
                left, right = (escape(repr(change[k])) if change[k] else "∅" for k in ("before", "after"))
                label = " · Dấu thanh" if change["tone"] else ""
                html.append(f'<p>{change["raw_pos"] or "∅"} {left} → '
                            f'{change["selected_pos"] or "∅"} {right}{label}</p>')
            html.append("</details>")
        if row["candidates"]:
            html.append('<details><summary>Các cách đọc</summary><p>' +
                        '</p><p>'.join(map(escape, row["candidates"])) + '</p></details>')
        html.append('</article>')
    (dest/"OCR_REVIEW.html").write_text("\n".join(html)+"</html>", encoding="utf-8")
    return status, len(all_rows), totals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--fail-on-review", action="store_true",
                        help="Keep the review packet and return exit code 3 when inspection is required.")
    args = parser.parse_args(argv)
    result = build(args.document, args.dest)
    print(result)
    return 3 if args.fail_on_review and result[0] != "NO_FLAGS" else 0


if __name__ == "__main__":
    raise SystemExit(main())
