"""Exact reference and failure isolation for the two decoder accelerators."""
from types import SimpleNamespace

import pytest

from ocr_recognition import vietocr_decoder as decoder


@pytest.mark.parametrize("length,batch,source", [(1, 1, 1), (2, 1, 17), (9, 2, 35), (31, 4, 64)])
def test_cross_attention_is_exact_and_refreshes_in_place(length, batch, source):
    torch = pytest.importorskip("torch")
    torch.manual_seed(913)
    module = torch.nn.MultiheadAttention(32, 4, dropout=0.2).eval()
    q = torch.randn(length, batch, 32)
    memory = torch.randn(source, batch, 32)
    with torch.no_grad():
        cache = decoder._CrossAttention(module, memory)
        ptr = cache.packed.data_ptr()
        for _ in range(2):
            expected = module(q, memory, memory, need_weights=False)[0]
            with decoder._projected([cache]):
                actual = module(q, memory, memory, need_weights=False)[0]
                assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
            assert "forward" not in vars(module)
            memory.normal_()
            cache.refresh()
            assert cache.packed.data_ptr() == ptr


def test_mask_different_memory_and_need_weights_preserve_the_original_path():
    torch = pytest.importorskip("torch")
    module = torch.nn.MultiheadAttention(16, 2).eval()
    q = torch.randn(3, 1, 16)
    x, y = torch.randn(5, 1, 16), torch.randn(5, 1, 16)
    mask = torch.zeros(3, 5, dtype=torch.bool)
    mask[:, -1] = True
    with torch.no_grad():
        cache = decoder._CrossAttention(module, x)
        for memory, kwargs in [(x, {}), (y, {"need_weights": False}), (x, {"need_weights": False, "attn_mask": mask})]:
            expected = module(q, memory, memory, **kwargs)
            with decoder._projected([cache]):
                actual = module(q, memory, memory, **kwargs)
            for a, b in zip(actual, expected):
                assert a is b if b is None else torch.equal(a, b)


def test_partial_install_and_forward_failure_restore_all_owners():
    torch = pytest.importorskip("torch")
    a, b = [torch.nn.MultiheadAttention(16, 2).eval() for _ in range(2)]
    mem = torch.randn(5, 1, 16)
    first, second = [decoder._CrossAttention(m, mem) for m in (a, b)]
    custom = b.forward
    b.forward = custom
    with pytest.raises(RuntimeError, match="ownership"):
        with decoder._projected([first, second]):
            pytest.fail("unexpected activation")
    assert "forward" not in vars(a) and b.forward is custom
    with pytest.raises(ValueError, match="abort"):
        with decoder._projected([first]):
            raise ValueError("abort")
    assert "forward" not in vars(a)


def test_replay_failure_restarts_the_whole_bucket_and_disables_replay(monkeypatch):
    # No model or GPU required. The first partial decode must never be returned.
    language = SimpleNamespace(forward_decoder=object())
    runtime = decoder.DecoderRuntime(language, cross_attention_cache=False, cuda_graph=True)
    attempts = []

    def greedy(decode):
        attempts.append(decode)
        if decode is not language.forward_decoder:
            raise RuntimeError("invalid replay")
        return "original"

    bad = SimpleNamespace(run=lambda memory, audits, call: call(object()))
    monkeypatch.setattr(decoder, "_supported", lambda *args: True)
    monkeypatch.setattr(runtime, "_graph", lambda *args: (bad, ()))
    assert runtime.run(None, 128, greedy) == "original"
    assert runtime.report()["disabled_reason"] == "invalid replay"
    assert runtime.run(None, 128, greedy) == "original" and len(attempts) == 3
    assert attempts[1:] == [language.forward_decoder, language.forward_decoder]


def test_graph_budget_does_not_limit_unusual_shapes_or_horizons():
    torch = pytest.importorskip("torch")
    runtime = decoder.DecoderRuntime(None, cross_attention_cache=False, cuda_graph=True)
    for shape, max_length in [((256, 4, 256), 129), ((128, 4, 256), 128), ((256, 3, 256), 128)]:
        assert runtime._graph(torch.empty(shape), max_length, []) == (None, ())
    assert runtime.wide_buckets == 0


def test_non_cuda_memory_falls_back_without_creating_graphs():
    torch = pytest.importorskip("torch")
    original = object()
    runtime = decoder.DecoderRuntime(SimpleNamespace(forward_decoder=original),
                                     cross_attention_cache=True, cuda_graph=True)
    assert runtime.run(torch.randn(3, 1, 8), 128, lambda f: f) is original
    assert not runtime.report()["projected_buckets"]
    assert runtime.replay is None


@pytest.mark.parametrize("cross", [False, True])
def test_cuda_full_prefix_replay_changes_inputs_checks_binding_and_rejects_mismatch(cross, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("vietocr")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from vietocr.model.seqmodel.transformer import LanguageTransformer
    from ocr_runtime.torch_placement import TorchPlacementAudit
    torch.manual_seed(321)
    language = LanguageTransformer(15, 256, 4, 1, 1, 256, 160, 0.0, 0.0).cuda().eval()
    audit = TorchPlacementAudit("cuda")
    audit.attach(language, "decoder")
    runtime = decoder.DecoderRuntime(language, cross_attention_cache=cross, cuda_graph=True)
    with torch.no_grad():
        memory = torch.randn(256, 4, 256, device="cuda")
        target = torch.randint(0, 15, (7, 4), device="cuda")

        def check(count):
            def greedy(decode):
                return [decode(target[:n], memory)[0].clone() for n in range(1, count + 1)]
            expected = greedy(language.forward_decoder)
            actual = runtime.run(memory, 128, greedy)
            assert all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(expected, actual))

        for length in (2, 2, 3, 5, 2, 6):
            memory.normal_()
            target.random_(0, 15)
            check(length)
        assert runtime.report()["captured_steps"] == 6
        assert runtime.report()["replayed_steps"] == 7
        assert audit.report(require_inference=True)["device"] == "cuda"
        assert not audit.recording_graph
        handle = language.fc.register_forward_hook(lambda *args: None)
        check(3)
        handle.remove()
        assert runtime.report()["replayed_steps"] == 7
        # A changed live parameter must not use the previous captured addresses.
        language.fc.bias = torch.nn.Parameter(language.fc.bias.clone() + 1)
        check(3)
        assert runtime.report()["replayed_steps"] == 7
        # Start another cache and force a bad capture. It must be discarded.
        runtime = decoder.DecoderRuntime(language, cross_attention_cache=cross, cuda_graph=True)
        normal = decoder.causal_decode

        def changed(*args):
            logits, state = normal(*args)
            return logits + 1, state

        monkeypatch.setattr(decoder, "causal_decode", changed)
        for _ in range(4):
            check(2)
        assert "differ" in runtime.report()["disabled_reason"]
        assert runtime.replay is None and not audit.recording_graph
        assert "forward" not in vars(language.transformer.decoder.layers[0].multihead_attn)
        for handle in audit.handles:
            handle.remove()


def test_split_graph_flag_needs_current_kv_and_token_selection():
    from ocr_recognition.vietocr_runtime import runtime_settings
    with pytest.raises(ValueError, match="cross_attention_cache"):
        runtime_settings({"split_cuda_graph": True, "gpu_token_selection": True})
    with pytest.raises(ValueError, match="gpu_token_selection"):
        runtime_settings({"split_cuda_graph": True, "cross_attention_cache": True})
    with pytest.raises(ValueError, match="boolean"):
        runtime_settings({"split_cuda_graph": 1})
    opts = runtime_settings({"split_cuda_graph": True, "gpu_token_selection": True,
                             "cross_attention_cache": True})
    assert opts["split_cuda_graph"] and not opts["cuda_graph"]
    assert not runtime_settings().get("split_cuda_graph", False)


def test_split_off_preserves_legacy_report_and_invalid_shapes_fall_back():
    torch = pytest.importorskip("torch")
    old = decoder.DecoderRuntime(None, cross_attention_cache=True, cuda_graph=True)
    assert "split" not in old.report()
    active = decoder.DecoderRuntime(None, cross_attention_cache=True, cuda_graph=False, split_cuda_graph=True)
    for shape, horizon in [((64, 5, 256), 128), ((64, 2, 256), 256), ((10, 1, 16), 128),
                           ((32, 256), 128), ((2, 1, 256), 128)]:
        assert active._graph(torch.empty(shape), horizon, []) == (None, ())
    assert not active.report()["split"]


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
def test_split_replay_real_cuda_width_prefix_budget_hooks_and_fallback(batch, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("vietocr")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from vietocr.model.seqmodel.transformer import LanguageTransformer
    from ocr_runtime.torch_placement import TorchPlacementAudit

    torch.manual_seed(500+batch)
    lang = LanguageTransformer(21, 256, 8, 1, 2, 384, 180, 0.0, 0.0).cuda().eval()
    audit = TorchPlacementAudit("cuda")
    audit.attach(lang, "decoder")
    monkeypatch.setattr(decoder._SplitReplay, "RECORD_LIMIT", 4)
    monkeypatch.setattr(decoder._SplitReplay, "MIN_FREE_BYTES", 0)

    def create():
        return decoder.DecoderRuntime(lang, cross_attention_cache=True, cuda_graph=True, split_cuda_graph=True)

    with torch.no_grad():
        rt = create()

        def exact(width, length):
            mem = torch.randn(width, batch, 256, device="cuda")
            tokens = torch.randint(0, 21, (length, batch), device="cuda")

            def run(decode):
                return [decode(tokens[:n], mem)[0].clone() for n in range(1, length + 1)]
            ref, actual = run(lang.forward_decoder), rt.run(mem, 128, run)
            assert len(actual) == length
            assert all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(ref, actual))
            assert not audit.recording_graph
            assert all("forward" not in vars(layer.multihead_attn) for layer in lang.transformer.decoder.layers)

        for width, n in [(17, 3), (21, 2), (41, 3), (22, 7), (180, 2), (7, 6)]:
            exact(width, n)
        stats = rt.report()["split"][str(batch)]
        assert stats["captured_steps"] == 4
        assert stats["replayed_steps"] == 9 and stats["eager_steps"] == 5
        assert rt.report()["disabled_reason"] is None
        handle = lang.fc.register_forward_hook(lambda *a: None)
        exact(30, 3)
        handle.remove()
        lang.fc.weight.add_(0.0001)
        exact(9, 3)
        assert rt.report()["split"][str(batch)] == stats

        rt = create()
        monkeypatch.setattr(decoder._SplitReplay, "MIN_FREE_BYTES", 2**60)
        for i in range(4):
            exact(31+i, 2)
        assert not rt.report()["split"]
        monkeypatch.setattr(decoder._SplitReplay, "MIN_FREE_BYTES", 0)

        # A wrong captured logit must invalidate the entire cache, restart
        # the bucket without the accelerator, and never leak a patched module.
        original = decoder.causal_decode
        def broken(*args):
            logits, mem = original(*args)
            return logits + 1.0, mem
        monkeypatch.setattr(decoder, "causal_decode", broken)
        exact(18, 4)
        assert "logits differ" in rt.report()["disabled_reason"]
        assert not rt.report()["split"]
        exact(24, 2)
        assert audit.report(require_inference=True)["device"] == "cuda"
    for h in audit.handles:
        h.remove()
