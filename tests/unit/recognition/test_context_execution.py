"""Context-only execution changes must preserve the original VietOCR contract."""
from types import SimpleNamespace
from unittest.mock import Mock
import threading

import pytest

from ocr_recognition.vietocr_decoder import _SplitReplay
from ocr_recognition.vietocr_runtime import CONTEXT_OPTIONS, OptimizedVietOCRPredictor, runtime_settings


@pytest.mark.parametrize("name", CONTEXT_OPTIONS)
def test_context_flags_are_optional_booleans(name):
    assert name not in runtime_settings()
    with pytest.raises(ValueError, match="vietocr_inference"):
        runtime_settings({name: 1})
    previous = runtime_settings({"gpu_token_selection": True, "cross_attention_cache": True,
                                 "split_cuda_graph": True})
    if name == "context_window_2":
        # The window writes the next token into the existing device prefix.
        with pytest.raises(ValueError, match="context_gpu_prefix"):
            runtime_settings({**previous, name: True})
        previous = runtime_settings({**previous, "context_gpu_prefix": True})
    assert runtime_settings({**previous, name: True}) == {**previous, name: True}


def test_extension_requires_long_prefix_history_and_memory_and_is_local(monkeypatch):
    torch = pytest.importorskip("torch")
    info = Mock(return_value=(_SplitReplay.EXTEND_FREE_BYTES - 1, 4 * 2**30))
    monkeypatch.setattr(torch.cuda, "mem_get_info", info)
    chain = _SplitReplay.__new__(_SplitReplay)
    chain.target = range(129)
    chain.record_limit = 64
    chain.eager_steps = 63
    chain.extend_for_context("cuda")
    info.assert_not_called()
    chain.eager_steps = 64
    chain.extend_for_context("cuda")
    assert chain.record_limit == 64
    info.return_value = (_SplitReplay.EXTEND_FREE_BYTES, 4 * 2**30)
    chain.extend_for_context("cuda")
    assert chain.record_limit == 129 and _SplitReplay.RECORD_LIMIT == 64
    chain.extend_for_context("cuda")
    assert info.call_count == 2


@pytest.mark.parametrize("never_eos", [True, False])
def test_device_prefix_preserves_post_eos_and_full_horizon(never_eos):
    torch = pytest.importorskip("torch")
    runtime = OptimizedVietOCRPredictor.__new__(OptimizedVietOCRPredictor)
    runtime.token_steps = runtime.cpu_selection_fallbacks = 0
    memory = torch.zeros(1, 2, 3)
    history = [[1, 1]]

    def decode(prefix, state):
        assert state is memory
        assert prefix.tolist() == history
        n = len(history)
        ids = [2 if n == 1 else 6, 2 if n == 3 and not never_eos else 7]
        history.append(ids)
        values = torch.zeros(2, 1, 8)
        for i, token in enumerate(ids):
            values[i, 0, token] = 2.0
        return values, state

    sentences, scores = runtime._context_greedy(decode, memory, 128, 1, 2)
    assert sentences == history
    assert len(history) == len(scores) == (130 if never_eos else 4)
    assert sentences[1][0] == 2 and sentences[-1][0] == 6


def test_tied_token_replaces_speculative_choice(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    runtime = OptimizedVietOCRPredictor.__new__(OptimizedVietOCRPredictor)
    runtime.token_steps = runtime.cpu_selection_fallbacks = 0
    dest = torch.empty(1, dtype=torch.long, device="cuda")
    output = torch.ones(1, 1, 12, device="cuda")
    alternate = (int(torch.topk(output[:, -1, :], 2).indices[0, 0]) + 1) % 12
    monkeypatch.setattr(runtime, "_cpu_selection", lambda x: ([1.0], [alternate]))
    assert runtime.select_next(output, destination=dest) == ([1.0], [alternate])
    assert dest.tolist() == [alternate] and runtime.cpu_selection_fallbacks == 1


def _engine(monkeypatch):
    pytest.importorskip("vietocr")
    from ocr_recognition.vietnamese_seq2seq_engine import VietnameseSeq2SeqEngine
    engine = object.__new__(VietnameseSeq2SeqEngine)
    rec = OptimizedVietOCRPredictor.__new__(OptimizedVietOCRPredictor)
    rec.options = {"context_prefetch": True}
    rec._context_pool = None
    rec.prefetched_crops = 0
    engine._recognizer = rec
    engine.optimize_context = True
    engine.line_upscale = 1
    engine.batch_size = 4
    observed = []

    def run(images, return_prob):
        assert return_prob and threading.current_thread() is threading.main_thread()
        observed.append([im.index for im in images])
        return [str(im.index) for im in images], [im.index / 100 for im in images]

    monkeypatch.setattr(rec, "predict_batch", run)
    monkeypatch.setattr(rec, "prepare_batch", lambda images: (len(images), images))
    monkeypatch.setattr(rec, "predict_prepared",
                        lambda batch, return_prob, line_context: run(batch[1], return_prob) if line_context else None)
    return engine, rec, observed


def test_prefetch_preserves_stable_sort_batch_boundaries_and_original_indices(monkeypatch):
    engine, rec, observed = _engine(monkeypatch)
    images = [SimpleNamespace(index=i, width=(i * 3) % 7 + 1, height=3) for i in range(69)]
    expected = engine._recognize_crops(images)
    assert rec._context_pool is None
    reference = observed[:]
    observed.clear()
    try:
        assert engine._recognize_context_crops(images) == expected
        assert observed == reference and rec.prefetched_crops == len(images)
        assert rec._context_pool is not None
    finally:
        rec.shutdown_prefetch()
    assert rec._context_pool is None


@pytest.mark.parametrize("enabled,count", [(False, 40), (True, 15)])
def test_prefetch_can_stay_off_without_disabling_context(monkeypatch, enabled, count):
    engine, rec, _ = _engine(monkeypatch)
    rec.options["context_prefetch"] = enabled
    images = [SimpleNamespace(index=i, width=9, height=2) for i in range(count)]
    monkeypatch.setattr(rec, "predict_batch", lambda *a, **kw: pytest.fail("context path was skipped"))
    texts, _ = engine._recognize_context_crops(images)
    assert texts == [str(i) for i in range(count)]
    assert rec._context_pool is None and rec.prefetched_crops == 0


def test_background_prepare_failure_retries_unconsumed_images_in_order(monkeypatch):
    engine, rec, observed = _engine(monkeypatch)
    images = [SimpleNamespace(index=i, width=8, height=1) for i in range(73)]
    prepare = rec.prepare_batch
    failed_threads = []

    def fail_in_second_group(batch):
        if batch[0].index == 36:
            failed_threads.append(threading.current_thread())
            raise ValueError("resize failed")
        return prepare(batch)

    monkeypatch.setattr(rec, "prepare_batch", fail_in_second_group)
    try:
        texts, scores = engine._recognize_context_crops(images)
    finally:
        rec.shutdown_prefetch()
    assert len(failed_threads) == 1 and failed_threads[0] is not threading.main_thread()
    assert rec.prefetched_crops == 32 and engine.batch_size == 4
    assert [idx for batch in observed for idx in batch] == list(range(len(images)))
    assert texts == [str(i) for i in range(len(images))]
    assert scores == [i / 100 for i in range(len(images))]


@pytest.mark.parametrize("reason", ["out of memory", "preparation failed"])
def test_prefetch_failure_does_not_shift_the_next_chunk(monkeypatch, reason):
    engine, rec, observed = _engine(monkeypatch)
    images = [SimpleNamespace(index=i, width=8, height=1) for i in range(37)]
    original = rec.predict_prepared

    def flaky(batch, return_prob, line_context):
        if batch[1][0].index == 4:
            raise RuntimeError(reason)
        return original(batch, return_prob, line_context)

    monkeypatch.setattr(rec, "predict_prepared", flaky)
    try:
        texts, scores = engine._recognize_context_crops(images)
    finally:
        rec.shutdown_prefetch()
    assert texts == [str(i) for i in range(37)]
    assert scores == [i / 100 for i in range(37)]
    assert [i for group in observed for i in group] == list(range(37))
    assert engine.batch_size == (2 if reason == "out of memory" else 4)
