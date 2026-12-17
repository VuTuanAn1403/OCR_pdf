"""Read verified worker telemetry without running OCR or editing the job."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ocr_artifacts.digest import sha256_json_ascii
from ocr_artifacts.hashing import sha256_file
from ocr_pipeline.scheduler import PHASES, PROTOCOL, committed_stage, stage_key
from ocr_runtime.fingerprint import coordinator_fingerprint, extraction_fingerprint, stage_fingerprint
from ocr_runtime.model_registry import first_changed_file


def require(ok, field):
    if not ok:
        raise ValueError(f"Invalid job evidence: {field}")


def load(path):
    return json.loads(path.read_bytes())


def number(value):
    if value is None:
        return None
    require(type(value) in (float, int) and math.isfinite(value) and value >= 0, "telemetry")
    return value


def total(xs):
    return sum(xs) if xs and None not in xs else None


def p95(xs):
    return sorted(xs)[math.ceil(len(xs) * 0.95) - 1] if xs and None not in xs else None


def verified_stages(request_path, request, audit):
    identity = request["identity"]
    generation = sha256_json_ascii(identity)
    require(request["generation"] == audit["generation"] == generation, "generation")
    require(Path(request["job_dir"]).resolve() == request_path.parent, "job directory")
    require(audit["status"] == "COMPLETED" and audit["schema_version"] == identity["protocol"] == PROTOCOL,
            "scheduler")
    require(request["pdf_sha256"] == identity["pdf"] == sha256_file(request["pdf"]), "PDF")
    require(request["source_fingerprint"] == identity["source"] == extraction_fingerprint(), "source")
    require(request["device"] == identity["device"] == audit["device"] and
            identity["python"] == str(Path(request["text_python"]).absolute()), "runtime")
    for field in ("config", "pages"):
        require(request.get(field) == identity[field], field)
    for field in ("models", "locks"):
        manifest = request[{"models": "model_hashes", "locks": "lock_hashes"}[field]]
        require(bool(manifest) and manifest == identity[field] and
                first_changed_file(manifest, sha256_file) is None, field)

    previous = None
    checked = {}
    expected_events = []
    coordinator = coordinator_fingerprint()
    for name in PHASES:
        entry = request["stages"][name]
        phase = audit["phases"][name]
        directory = Path(entry["dir"]).resolve()
        receipt = directory / "done.json"
        before = sha256_file(receipt)
        done = load(receipt)
        require(all((directory / f).resolve().is_relative_to(directory) for f in done["files"]), "file path")
        require(entry["code"] == stage_fingerprint(name), name + " code")
        key = stage_key(name, request, identity, previous, entry["code"], coordinator, request.get("model_env", {}))
        require(key == phase["key"] == entry["key"] and committed_stage(directory, name, key, previous),
                name + " receipt")
        if name == "export":
            require(directory == request_path.parent and entry["reused"] is False, "export")
        else:
            require(before == entry["receipt_sha256"] and
                    done["generation"] == entry["produced_by_generation"], name + " producer")
        require(entry["reused"] is phase.get("resumed", False), name + " reuse")
        if entry["reused"]:
            require(phase["generation"] == done["generation"], name + " cached generation")
        else:
            require(phase["tree_exited"] is True and done["generation"] == generation, name + " exit")
            expected_events.extend([(name, "START"), (name, "TREE_EXITED")])
        require(before == sha256_file(receipt), name + " changed")
        checked[name] = (directory, done, before)
        previous = receipt
    require([(event["phase"], event["event"]) for event in audit["events"]] == expected_events, "event order")
    return checked


def decoder_metrics(receipt):
    info = receipt.get("placement", {}).get("recognizer", {}).get("vietocr_inference", {})
    graph = info.get("decoder", {})
    result = {key: info.get(key) for key in ("requested", "supported", "gpu_token_steps", "cpu_selection_fallbacks")}
    result.update({key: graph.get(key) for key in ("projected_buckets", "wide_buckets", "disabled_reason",
                                                   "captured_steps", "replayed_steps")})
    split = graph.get("split") or {}
    counts = {key: total([number(row.get(key)) for row in split.values()])
              for key in ("captured_steps", "replayed_steps", "eager_steps")}
    tracked = total(list(counts.values()))
    result.update(split=split, split_counts=counts,
                  split_replay_fraction=counts["replayed_steps"] / tracked if tracked else None)
    return result


def page_data(stage, name, index):
    directory, done, _ = stage
    filename = f"{name}/page-{index:04d}.json"
    raw = (directory / filename).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == done["files"][filename], filename)
    data = json.loads(raw)
    require(data["page_num"] == index, filename)
    return data


def page_row(stages, index, fresh):
    row = {"page": index}
    if fresh["text"]:
        a = page_data(stages["text"], "text", index)
        quality = a["quality"]
        meta = a["metadata"]
        require(not quality.get("from_cache"), "A page cache")
        row["a_seconds"] = number(quality.get("time_taken_seconds"))
        for field in ("detector_calls", "recognizer_forward_calls"):
            row[field] = number(meta.get("gpu_ocr", {}).get(field))
        for field in ("ocr_calls", "recognized_lines", "review_required_count", "fallback_count"):
            row[field] = number(quality.get(field))
        for field in ("diacritic_retry", "short_token_retry"):
            row[field + "_attempted"] = number(meta.get(field, {}).get("attempted"))
        for k, value in quality.get("stage_seconds", {}).items():
            if k != "docling_structure":
                row["a_stage_" + k] = number(value)
    if fresh["structure"]:
        b = page_data(stages["structure"], "structure", index)
        info = b["metadata"].get("docling_structure", {})
        # The rest of B's stage_seconds is a copy of A.
        row["b_seconds"] = number(b["quality"].get("stage_seconds", {}).get("docling_structure"))
        row["docling_status"] = info.get("status")
        row["docling_cold"] = info.get("cold_start")
        require(row["docling_cold"] is None or type(row["docling_cold"]) is bool, "Docling cold_start")
        row["docling_inference_s"] = number(info.get("inference_seconds"))
        row["docling_elapsed_s"] = number(info.get("elapsed_seconds"))
        row["docling_error"] = bool(info.get("errors") or info.get("error") or info.get("status") == "FAILED_FALLBACK")
    row["a_plus_b_s"] = total([row.get("a_seconds"), row.get("b_seconds")])
    return row

def summarize(stages, audit):
    a = stages["text"][1]
    indices = a["selected_pages"]
    require(indices and indices == list(range(1, a["total_pages"] + 1)), "complete pages")
    fresh = {name: not audit["phases"][name].get("resumed", False) for name in PHASES}
    phases = {}
    for name in PHASES:
        stage = audit["phases"][name]
        sample = [number(s["used_mib"]) for s in stage.get("samples", []) if s.get("used_mib") is not None]
        phases[name] = {
            "receipt_sha256": stages[name][2], "reused": not fresh[name],
            "worker_s": number(stage["seconds"]) if fresh[name] else None,
            "sampled_device_peak_mib": max(sample, default=None) if fresh[name] else None,
        }
    rows = [page_row(stages, index, fresh) for index in indices]
    times = {k: total([row.get(k) for row in rows]) for k in sorted(set().union(*rows))
             if k.startswith("a_stage_") or k == "b_seconds"}
    worker = total([phases[name]["worker_s"] for name in PHASES])
    slow = sorted((row for row in rows if row["a_plus_b_s"] is not None),
                  key=lambda row: -row["a_plus_b_s"])[:5]
    report = {
        "pages": len(indices), "phases": phases, "a_init_s": number(a.get("init_seconds")) if fresh["text"] else None,
        "a_decoder": decoder_metrics(a) if fresh["text"] else None,
        "fresh_worker_sum_s": worker, "fresh_worker_pages_per_min": 60 * len(indices) / worker if worker else None,
        "page_p95_s": {key: p95([row.get(key) for row in rows]) for key in ("a_seconds", "b_seconds", "a_plus_b_s")},
        "slowest_pages": [row["page"] for row in slow],
        "stage_sum_s": dict(sorted(times.items(), key=lambda t: -(t[1] if t[1] is not None else -1))),
        "docling_status": dict(Counter(row.get("docling_status") or "NOT_EVALUATED" for row in rows))
                          if fresh["structure"] else None,
        "docling_review": [row["page"] for row in rows if row.get("docling_error") or
                           row.get("docling_status") != "success"] if fresh["structure"] else None,
    }
    return report, rows


def audit_job(path, output):
    path = path.resolve()
    scheduler = path.with_name("scheduler.json")
    files = [path, scheduler]
    checks = {f.name: sha256_file(f) for f in files}
    request, audit = map(load, files)
    stages = verified_stages(path, request, audit)
    report, rows = summarize(stages, audit)
    report.update(generation=request["generation"], source=request["identity"]["source"],
                  pdf_sha256=request["identity"]["pdf"], inputs=checks, scope="recorded_workers_only")
    require(checks == {f.name: sha256_file(f) for f in files}, "job changed")
    require(all(sha256_file(directory / "done.json") == digest for directory, _, digest in stages.values()),
            "stage changed")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "pages.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        for row in rows:
            status = row.get("docling_status")
            if isinstance(status, str) and status.lstrip().startswith(("=", "+", "-", "@")):
                row = dict(row, docling_status="'" + status)
            writer.writerow(row)
    with (output / "runtime.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_job(args.request, args.output), indent=2, ensure_ascii=False))
