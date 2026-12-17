"""Renderer selection must be explicit and local to a single converter."""
import sys
from types import SimpleNamespace

import pytest

from ocr_runtime.config import ConfigError, load_profiles
from ocr_runtime.pipeline_policy import validate_profile
from ocr_workers import docling_server


def test_stock_and_unsupported_versions_do_not_import_backend(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "ocr_workers.docling_sync_backend", None)
    monkeypatch.setattr(docling_server, "version", lambda name: "other")
    assert docling_server._pdf_format_options({}) == {}
    assert docling_server._pdf_format_options({"synchronous_render": False}) == {}
    assert docling_server._pdf_format_options({"synchronous_render": True}) == {}
    assert "Using stock backend" in caplog.text


def test_worker_selects_only_requested_pinned_backend(monkeypatch):
    backend = object()
    monkeypatch.setitem(sys.modules, "ocr_workers.docling_sync_backend",
                        SimpleNamespace(SynchronousBridgeBackend=backend))
    monkeypatch.setattr(docling_server, "version", lambda name: "7.22.3")
    assert docling_server._pdf_format_options({"synchronous_render": True}) == {"backend": backend}
    assert docling_server._pdf_format_options({"synchronous_render": False}) == {}


@pytest.mark.parametrize("invalid", [0, "false", None])
def test_reject_non_boolean_render_flag(invalid):
    settings = load_profiles()[1]["unified_gpu_full_ocr"]
    settings["docling"]["synchronous_render"] = invalid
    with pytest.raises(ConfigError, match="synchronous_render"):
        validate_profile(settings)
    with pytest.raises(ValueError, match="synchronous_render"):
        docling_server._pdf_format_options(settings["docling"])


def test_structure_cache_tracks_synchronous_backend(monkeypatch, tmp_path):
    from ocr_structure import docling_client

    server = tmp_path / "docling_server.py"
    server.write_bytes(b"server")
    backend = tmp_path / "docling_sync_backend.py"
    monkeypatch.setattr(docling_client, "docling_server_module", lambda: server)
    extractor = docling_client.DoclingStructureExtractor({"synchronous_render": True})
    missing = extractor.cache_fingerprint()
    backend.write_bytes(b"first")
    first = extractor.cache_fingerprint()
    backend.write_bytes(b"second")
    assert len({missing, first, extractor.cache_fingerprint()}) == 3
    backend.write_bytes(b"first")
    assert first == extractor.cache_fingerprint()


def test_page_trace_follows_requests_and_cancels_on_errors(monkeypatch, capsys):
    import io
    import json

    calls = []
    def arm(seconds, *, repeat, file):
        assert file is sys.stderr and repeat is False
        calls.append(seconds)

    def convert(converter, pipeline, pdf, hints):
        calls.append(pdf)
        if pdf == "fail.pdf":
            raise ValueError("conversion failed")
        return {"status": "success", "errors": []}

    data = [{"id": "w", "op": "warmup", "options": {}},
            {"id": "a", "pdf": "fail.pdf"}, {"id": "b", "pdf": "next.pdf"}]
    monkeypatch.setattr(sys, "argv", ["docling", "--serve"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("".join(json.dumps(r) + "\n" for r in data)))
    monkeypatch.setattr(sys, "__stdout__", sys.stdout)
    monkeypatch.setattr(docling_server, "build_converter", lambda options: (object(), object()))
    monkeypatch.setattr(docling_server, "convert_structures", convert)
    monkeypatch.setattr(docling_server.faulthandler, "dump_traceback_later", arm)
    monkeypatch.setattr(docling_server.faulthandler, "cancel_dump_traceback_later", lambda: calls.append("off"))
    docling_server.main()
    captured = capsys.readouterr()
    assert calls == [34, "fail.pdf", "off", 34, "next.pdf", "off"]
    assert "Docling page: fail.pdf" in captured.err and "Docling page: next.pdf" in captured.err
    assert [(r["id"], r["status"]) for r in map(json.loads, captured.out.splitlines())] == [
        ("w", "success"), ("a", "error"), ("b", "success")]


def test_page_trace_unavailable_preserves_conversion(monkeypatch, caplog):
    def unavailable(*args, **kwargs):
        raise OSError("no file descriptor")

    monkeypatch.setattr(docling_server.faulthandler, "dump_traceback_later", unavailable)
    monkeypatch.setattr(docling_server.faulthandler, "cancel_dump_traceback_later",
                        lambda: pytest.fail("no timer was set"))
    with docling_server._trace_slow_page("page.pdf"):
        pass
    assert "no file descriptor" in caplog.text
