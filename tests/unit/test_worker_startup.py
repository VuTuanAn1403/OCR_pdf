"""Execution-only optimizations. Test verification gates, fallback and process boundaries."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ocr_artifacts.hashing import sha256_file
from ocr_runtime import preflight
from ocr_runtime.model_registry import first_changed_file


@pytest.mark.parametrize("parallel", ["0", "1"])
def test_rehash_does_not_trust_unchanged_size_or_mtime(tmp_path, monkeypatch, parallel):
    monkeypatch.setenv("OCR_PARALLEL_MODEL_HASH", parallel)
    expected = {}
    for i in range(7):
        p = tmp_path / str(i)
        p.write_bytes(b"A" * (i + 1))
        expected[str(p)] = sha256_file(p)
    assert first_changed_file(expected, sha256_file) is None
    for name in ("6", "1"):
        p = tmp_path / name
        prev = p.stat()
        p.write_bytes(b"X" * prev.st_size)
        os.utime(p, ns=(prev.st_atime_ns, prev.st_mtime_ns))
    assert first_changed_file(expected, sha256_file) == str(tmp_path / "1")
    with pytest.raises(FileNotFoundError):
        first_changed_file({str(tmp_path / "missing"): "", **expected}, sha256_file)


def test_preflight_grants_after_text_exit_and_reaps(monkeypatch):
    from ocr_runtime import process_tree
    events = []
    def child(command, **kw):
        assert command[-1] == "defer"
        events.append("imports")
        proc = Mock(args=command, returncode=0)
        proc.communicate.side_effect = lambda **kwargs: (events.append(kwargs["input"]) or
                (json.dumps(dict(packages={}, errors=[])), ""))
        proc.__enter__ = Mock(return_value=proc)
        proc.__exit__ = Mock(return_value=False)
        return proc
    def text(command, **kw):
        events.append("text_exit")
        return subprocess.CompletedProcess(command, 0, json.dumps(dict(
            packages={}, errors=[], available_providers=["CUDAExecutionProvider"])), "")
    monkeypatch.setattr(process_tree, "ProcessTree", lambda p: SimpleNamespace(close=lambda: events.append("reaped")))
    monkeypatch.setattr(preflight, "validate_ort_environment", lambda *a: {})
    monkeypatch.setattr(preflight.subprocess, "Popen", child)
    monkeypatch.setattr(preflight.subprocess, "run", text)
    with preflight.ProbeSequence("doc") as seq:
        assert preflight.inspect_environment("text", "cuda", sequence=seq)["status"] == "CAPABILITY_ONLY"
        with pytest.raises(RuntimeError, match="Mismatched"):
            seq.finish("other")
        assert preflight.inspect_environment("doc", "cuda", require_ort=False, sequence=seq)["status"] == "CAPABILITY_ONLY"
    assert events == ["imports", "text_exit", "probe\n", "reaped"]
    events.clear()
    with pytest.raises(TimeoutError):
        with preflight.ProbeSequence("doc") as seq:
            seq.start_imports()
            raise TimeoutError()
    assert events == ["imports", "reaped"]


def test_deferred_probe_real_subprocess_rejects_eof(tmp_path):
    (tmp_path / "torch.py").write_text(
        "class cuda:\n    @staticmethod\n    def is_initialized(): return False\n"
        "    @staticmethod\n    def is_available(): raise AssertionError('unexpected GPU work')\n",
        encoding="utf8")
    r = subprocess.run([sys.executable, "-c", preflight.CHILD_PROBE, "cuda", "false", "defer"],
                       cwd=tmp_path, input="", timeout=20, text=True, capture_output=True)
    assert r.returncode == 2 and not r.stdout


def test_meta_checkpoint_requires_full_state_and_identical_layout():
    torch = pytest.importorskip("torch")
    from ocr_recognition.vietocr_runtime import _compatible_state
    mod = torch.nn.Linear(3, 3, device="meta")
    state = torch.nn.Linear(3, 3).state_dict()
    assert _compatible_state(mod, state)
    assert not _compatible_state(mod, dict(weight=state["weight"]))
    assert not _compatible_state(mod, dict(state, bias=state["bias"].half()))
    assert not _compatible_state(mod, dict(state, weight=state["weight"].T))
    assert not _compatible_state(mod, dict(state, weight=torch.ones(9)))
    assert not _compatible_state(mod, dict(state, extra=state["bias"]))
    mod.register_buffer("extra", torch.empty(1, device="meta"), persistent=False)
    assert not _compatible_state(mod, state)


def test_meta_rollback_uses_predictor(monkeypatch):
    from ocr_recognition.vietocr_runtime import load_transformer_predictor
    monkeypatch.setenv("OCR_VIETOCR_META_LOAD", "0")
    cfg = {"device": "cuda"}
    predictor = Mock()
    assert load_transformer_predictor(cfg, predictor) is predictor.return_value
    predictor.assert_called_once_with(cfg)
