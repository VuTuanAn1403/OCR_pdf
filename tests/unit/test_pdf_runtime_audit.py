"""Contract tests for offline job inspection. The fixtures are never used for speed estimates."""
import json
import sys

import pytest

from scripts import audit_pdf_runtime as audit


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return audit.sha256_file(path)


@pytest.fixture
def job(tmp_path, monkeypatch):
    for name in ("stage_fingerprint", "coordinator_fingerprint", "extraction_fingerprint"):
        monkeypatch.setattr(audit, name, lambda *args: "source")
    monkeypatch.setattr(audit, "stage_key", lambda phase, *args: phase)
    pdf = tmp_path / "pdf"
    digest = put(pdf, {})
    manifest = {str(pdf): digest}
    identity = dict(protocol=audit.PROTOCOL, pdf=digest, source="source", python=sys.executable,
                    models=manifest, locks=manifest, config={}, pages=None, device="cuda")
    generation = audit.sha256_json_ascii(identity)
    req = dict(job_dir=str(tmp_path), generation=generation, identity=identity, stages={}, device="cuda",
               pdf_sha256=digest, pdf=str(pdf), text_python=sys.executable, source_fingerprint="source",
               config={}, model_hashes=manifest, lock_hashes=manifest)
    scheduler = dict(schema_version=audit.PROTOCOL, status="COMPLETED", device="cuda", generation=generation,
                     phases={}, events=[])
    last = None
    for name in audit.PHASES:
        directory = tmp_path if name == "export" else tmp_path / name
        filename = name + "/page-0001.json" if name != "export" else "export.json"
        meta = dict(docling_structure=dict(status="FAILED_FALLBACK"), diacritic_retry={"attempted": 3})
        quality = dict(time_taken_seconds=8, stage_seconds={"primary_ocr": 6, "docling_structure": 2})
        sha = put(directory / filename, dict(page_num=1, quality=quality, metadata=meta))
        rec = dict(key=name, generation=generation, phase=name, files={filename: sha}, total_pages=1,
                   selected_pages=[1], input_receipt_sha256=last)
        last = put(directory / "done.json", rec)
        put(directory / "exited.json", dict(tree_exited=True, receipt_sha256=last))
        req["stages"][name] = dict(dir=str(directory), receipt_sha256=last, key=name, code="source",
                                   reused=False, produced_by_generation=generation)
        scheduler["phases"][name] = dict(key=name, tree_exited=True, seconds=12)
        scheduler["events"].extend(dict(phase=name, event=event) for event in ["START", "TREE_EXITED"])
    put(tmp_path / "scheduler.json", scheduler)
    put(tmp_path / "request.json", req)
    return tmp_path / "request.json", tmp_path / "out"


def test_worker_only_once_and_no_overwrite(job):
    req, dest = job
    result = audit.audit_job(req, dest)
    assert result["stage_sum_s"] == {"a_stage_primary_ocr": 6, "b_seconds": 2}
    assert result["page_p95_s"]["a_plus_b_s"] == 10
    assert result["fresh_worker_sum_s"] == 36
    assert result["a_init_s"] is None and result["a_decoder"]["split_replay_fraction"] is None
    assert result["docling_review"] == [1]
    assert result["docling_status"] == {"FAILED_FALLBACK": 1}
    with pytest.raises(FileExistsError):
        audit.audit_job(req, dest)


@pytest.mark.parametrize("cached", [1, 2])
def test_reused_times_excluded(job, cached):
    req, dest = job
    scheduler = req.with_name("scheduler.json")
    data, s = audit.load(req), audit.load(scheduler)
    for name in audit.PHASES[:cached]:
        data["stages"][name]["reused"] = True
        s["phases"][name] = dict(resumed=True, key=name, generation=s["generation"])
    s["events"] = s["events"][2 * cached:]
    put(req, data)
    put(scheduler, s)
    report = audit.audit_job(req, dest)
    assert report["fresh_worker_pages_per_min"] is None
    assert report["page_p95_s"]["a_plus_b_s"] is None
    assert report["a_decoder"] is None
    assert report["stage_sum_s"] == ({"b_seconds": 2} if cached == 1 else {})


@pytest.mark.parametrize("filename", ["text/text/page-0001.json", "structure/exited.json", "export.json", "pdf"])
def test_bad_file_fails_closed(job, filename):
    req, dest = job
    put(req.parent / filename, {"changed": True})
    with pytest.raises(ValueError):
        audit.audit_job(req, dest)
    assert not dest.exists()


def test_wrong_order(job):
    req, dest = job
    file = req.with_name("scheduler.json")
    s = audit.load(file)
    s["events"].reverse()
    put(file, s)
    with pytest.raises(ValueError, match="event order"):
        audit.audit_job(req, dest)


def test_tracked_split_steps_only():
    graph = {"split": {"1": dict(captured_steps=1, replayed_steps=2, eager_steps=1)}}
    info = {"decoder": graph, "gpu_token_steps": 2000}
    rec = {"placement": {"recognizer": {"vietocr_inference": info}}}
    assert audit.decoder_metrics(rec)["split_replay_fraction"] == 0.5
    assert audit.p95(list(range(1, 21))) == 19 and audit.p95([1, None]) is None
    with pytest.raises(ValueError):
        audit.number(float("nan"))
