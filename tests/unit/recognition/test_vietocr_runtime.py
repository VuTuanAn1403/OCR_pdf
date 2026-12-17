"""Execution parity, ambiguity fallback and runtime ownership regressions."""
from types import SimpleNamespace
import pytest

from ocr_recognition.vietocr_runtime import runtime_settings


@pytest.mark.parametrize("value", [True, [], {"batch_size": 32}, {"gpu_token_selection": "true"}, {"causal_mask_cache": 1}])
def test_invalid_options_are_rejected(value):
    with pytest.raises(ValueError, match="vietocr_inference"):
        runtime_settings(value)


def test_legacy_options_are_off():
    assert runtime_settings() == dict(causal_mask_cache=False, gpu_token_selection=False,
                                      cross_attention_cache=False, cuda_graph=False)
    assert not runtime_settings({"gpu_token_selection": True})["cuda_graph"]


@pytest.mark.parametrize("option", ["cuda_graph", "cross_attention_cache"])
def test_decoder_switches_are_independent_and_require_the_greedy_path(option):
    with pytest.raises(ValueError, match="gpu_token_selection"):
        runtime_settings({option: True})
    with pytest.raises(ValueError, match="boolean"):
        runtime_settings({option: 1, "gpu_token_selection": True})
    options = runtime_settings({option: True, "gpu_token_selection": True})
    assert {key for key, active in options.items() if active} == {option, "gpu_token_selection"}


@pytest.fixture
def language():
    torch = pytest.importorskip("torch")
    pytest.importorskip("vietocr")
    from vietocr.model.seqmodel.transformer import LanguageTransformer
    torch.manual_seed(31)
    model = LanguageTransformer(12, 16, 2, 1, 1, 32, 256, 0.0, 0.0).eval()
    return model


@pytest.mark.parametrize("length", [1, 4, 17])
def test_cached_decoder_is_bitwise_equal(language, length):
    import torch
    from ocr_recognition.vietocr_runtime import CausalMaskRuntime
    target = torch.randint(0, 12, (length, 2))
    memory = torch.randn(7, 2, 16)
    original = language.forward_decoder
    with torch.no_grad():
        expected = original(target, memory)[0]
        runtime = CausalMaskRuntime(language)
        try:
            for _ in range(2):
                actual, actual_memory = language.forward_decoder(target, memory)
                assert torch.equal(actual, expected)
                assert actual_memory is memory
            assert runtime.misses == 1 and runtime.hits == 1
        finally:
            runtime.close()
    assert language.forward_decoder.__func__ is original.__func__
    assert not runtime.masks


def test_training_uses_original_decoder(language):
    import torch
    from ocr_recognition.vietocr_runtime import CausalMaskRuntime
    language.train()
    target, memory = torch.zeros(2, 1, dtype=torch.long), torch.randn(4, 1, 16)
    original = language.forward_decoder
    expected = original(target, memory)[0]
    runtime = CausalMaskRuntime(language)
    try:
        assert torch.equal(language.forward_decoder(target, memory)[0], expected)
        assert runtime.misses == runtime.hits == 0
    finally:
        runtime.close()


def test_cache_budget_does_not_limit_sequence_length(language):
    import torch
    from ocr_recognition.vietocr_runtime import CausalMaskRuntime
    target, memory = torch.zeros(130, 1, dtype=torch.long), torch.randn(3, 1, 16)
    expected = language.forward_decoder(target, memory)[0]
    runtime = CausalMaskRuntime(language)
    try:
        assert torch.equal(language.forward_decoder(target, memory)[0], expected)
        assert not runtime.masks
    finally:
        runtime.close()


def test_configuration_rollback_restores_model(language):
    from ocr_recognition.vietocr_runtime import configure_predictor
    predictor = SimpleNamespace(model=SimpleNamespace(transformer=language), config={}, vocab=None, device="cpu")
    before = language.forward_decoder
    wrapped = configure_predictor(predictor, dict(causal_mask_cache=True))
    assert wrapped.mask_runtime is not None
    assert configure_predictor(wrapped, dict(causal_mask_cache=True)) is wrapped
    assert configure_predictor(wrapped) is predictor
    assert language.forward_decoder.__func__ is before.__func__


@pytest.mark.parametrize("ambiguous", [False, "tie", "nan", "infinity"])
def test_cuda_token_choice_matches_original_cpu_topk(ambiguous):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from ocr_recognition.vietocr_runtime import OptimizedVietOCRPredictor
    runtime = OptimizedVietOCRPredictor.__new__(OptimizedVietOCRPredictor)
    runtime.token_steps = runtime.cpu_selection_fallbacks = 0
    torch.manual_seed(117)
    output = torch.softmax(torch.randn(4, 7, 12, device="cuda"), dim=-1)
    if ambiguous == "tie":
        output[0, -1, :] = 1.0
    elif ambiguous == "nan":
        output[0, -1, 2] = float("nan")
    elif ambiguous == "infinity":
        output[0, -1, 2] = float("inf")
    expected_values, expected_indices = runtime._cpu_selection(output)
    values, indices = runtime.select_next(output)
    torch.testing.assert_close(torch.tensor(values), torch.tensor(expected_values), rtol=0, atol=0, equal_nan=True)
    assert indices == expected_indices
    assert runtime.cpu_selection_fallbacks == int(bool(ambiguous))
    assert runtime.token_steps == int(not ambiguous)


@pytest.mark.parametrize("never_eos", [False, True])
@pytest.mark.parametrize("window", [False, True])
def test_greedy_lifetime_and_post_eos_confidence_match_upstream(never_eos, window):
    torch = pytest.importorskip("torch")
    pytest.importorskip("vietocr")
    import numpy as np
    from vietocr.tool.translate import translate
    from ocr_recognition.vietocr_runtime import OptimizedVietOCRPredictor
    class Program:
        def forward_encoder(self, source): return source
        def forward_decoder(self, target, memory):
            step = len(target)
            output = torch.zeros(2, step, 8, device=target.device)
            tokens = [2 if step == 1 else 6, 2 if step == 3 and not never_eos else 7]
            for index, token in enumerate(tokens): output[index, -1, token] = 1 + step / 17
            return output, memory
    model = SimpleNamespace(cnn=lambda image:image, transformer=Program(), eval=lambda:None)
    image = torch.zeros(2, 3, 4, 4)
    expected_tokens, expected_probabilities = translate(image, model)
    predictor = SimpleNamespace(model=model, config={}, vocab=None, device=image.device)
    options = {"context_gpu_prefix": True, "context_window_2": True} if window else {}
    runtime = OptimizedVietOCRPredictor(predictor, options)
    tokens, probabilities = runtime.translate(image)
    assert runtime.context_prefix_batches == 0
    assert np.array_equal(tokens, expected_tokens)
    assert np.array_equal(probabilities, expected_probabilities)
    assert tokens.shape[1] == (130 if never_eos else 4)
    assert tokens[0, 1] == 2 and tokens[0, -1] == 6
