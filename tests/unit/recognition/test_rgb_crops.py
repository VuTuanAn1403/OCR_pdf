"""Verify byte normalization independently from any CUDA benchmark."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ocr_recognition.vietocr_runtime import OptimizedVietOCRPredictor, _rgb_input


def test_non_rgb_always_uses_original():
    image_module = pytest.importorskip("PIL.Image")
    fallback = Mock(return_value="fallback")
    image = image_module.new("L", (100, 16))
    assert _rgb_input(image, 32, 32, 512, fallback) == "fallback"
    fallback.assert_called_once_with(image, 32, 32, 512)


def test_normalize_all_values_preserves_strides_and_rollback(monkeypatch):
    np = pytest.importorskip("numpy")
    image_module = pytest.importorskip("PIL.Image")
    raw = np.arange(32 * 32 * 3, dtype=np.uint8).reshape((32, 32, 3))
    image = image_module.fromarray(raw)
    original = Mock(return_value=np.empty((1, 3, 32, 32), dtype=np.float32))
    translate = SimpleNamespace(process_input=original, resize=lambda *args: (32, 32))
    monkeypatch.setitem(sys.modules, "vietocr.tool.translate", translate)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(from_numpy=lambda x: x))
    cfg = dict(image_height=32, image_min_width=32, image_max_width=512)
    owner = SimpleNamespace(config={"dataset": cfg})
    monkeypatch.delenv("OCR_FAST_RGB_CROPS", raising=False)
    count, batches, positions = OptimizedVietOCRPredictor.prepare_batch(owner, [image])
    assert count == 1 and positions == {32: [0]}
    result = batches[32][0]
    expected = (raw.transpose(2, 0, 1) / 255).astype(np.float32)[None, ...]
    assert result.strides == expected.strides
    np.testing.assert_array_equal(result.view("uint32"), expected.view("uint32"))
    original.assert_not_called()
    for flag in ("0", "invalid"):
        monkeypatch.setenv("OCR_FAST_RGB_CROPS", flag)
        assert OptimizedVietOCRPredictor.prepare_batch(owner, [image])[1][32][0] is original.return_value
    assert original.call_count == 2


def test_installed_worker_equivalence(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("vietocr")
    from PIL import Image
    from vietocr.tool.translate import process_input
    for size in ((4, 5), (256, 32), (2048, 22), (11, 48)):
        image = Image.frombytes("RGB", size, bytes(i % 256 for i in range(3 * size[0] * size[1])))
        a = process_input(image, 32, 32, 512)
        b = _rgb_input(image, 32, 32, 512, process_input)
        assert a.stride() == b.stride()
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))
