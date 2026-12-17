"""Compare the opt-in margin scheduler with complete voting on identical crops."""
import math
import random
import sys
from collections import defaultdict
from types import SimpleNamespace

import pytest
from PIL import Image

from ocr_recognition.context_groups import can_pair, schedule
from ocr_recognition.line_context import retry_line_context
from ocr_recognition.vietocr_runtime import runtime_settings


def test_width_partitions_are_never_repacked():
    rng = random.Random(85)
    for _ in range(100):
        lengths = {i: rng.randint(1, 5) for i in range(rng.randint(1, 60))}
        keys = [(i, j) for i, n in lengths.items() for j in range(n)]
        ratios = [rng.randrange(1, 220) / 10 for _ in keys]
        widths = [min(512, max(32, math.ceil(q * 32 / 10) * 10)) for q in ratios]
        groups, deferred = schedule(keys, ratios, widths, lengths)
        order = sorted(range(len(keys)), key=ratios.__getitem__)
        control = []
        for i in range(0, len(keys), 4):
            chunk = order[i:i + 4]
            for w in dict.fromkeys(widths[k] for k in chunk):
                control.append([j for j in chunk if widths[j] == w])
        assert groups == control
        selected = [keys[z][0] for i in deferred for z in groups[i]]
        assert len(selected) == len(set(selected))
        assert all(lengths[k] == 5 for k in selected)


def _resize(w, h, height, minimum, maximum):
    return min(maximum, max(minimum, math.ceil(int(height * w / h) / 10) * 10)), height


class _Predictor:
    config = {"dataset": {"image_height": 32, "image_min_width": 32, "image_max_width": 512}}

    def __init__(self, fn):
        self.fn = fn
        self.options = {}

    def prepare_batch(self, images):
        buckets, pos = defaultdict(list), defaultdict(list)
        for i, image in enumerate(images):
            width = _resize(*image.size, 32, 32, 512)[0]
            buckets[width].append(image)
            pos[width].append(i)
        return len(images), buckets, pos

    def prefetch_context(self, crops, groups):
        return (self.prepare_batch([crops[z] for z in group]) for group in groups)

    def predict_prepared(self, batch, **kwargs):
        _, buckets, _ = batch
        assert kwargs == dict(line_context=True, return_prob=True) and len(buckets) == 1
        return self.fn(next(iter(buckets.values())))


class _Engine:
    batch_size = 4
    line_upscale = 1
    optimize_context = True

    def __init__(self, fn):
        self._recognizer = _Predictor(fn)
        self.calls = []

    def recognize(self, images):
        self.calls.append(len(images))
        return self._recognizer.fn(images)


@pytest.fixture
def translate(monkeypatch):
    monkeypatch.setitem(sys.modules, "vietocr.tool.translate", SimpleNamespace(resize=_resize))


@pytest.mark.parametrize("seed", range(12))
def test_retain_pixels_scores_and_original_vote_order(seed, translate):
    rng = random.Random(seed)
    texts = ["Đã 45", "Đã 45", "Tổng", "Phí 17 đồng", "Ghi chú", "—", "new", "Nợ 125"] * 3
    sizes = [(rng.randrange(20, 900), rng.choice([1, 4, 5, 8, 12, 32, 38, 58])) for _ in texts]
    images = [Image.new("RGB", size, (i, 50, 60)) for i, size in enumerate(sizes)]
    scores = [.7] * len(texts)

    def fn(crops):
        rows = []
        for image in crops:
            i = image.getpixel((image.width // 2, image.height // 2))[0]
            value = ["Đã", "Đã 45", "Giá 60", "Phí", "Nợ 125", ".", texts[i], texts[i]][(image.width + seed) % 8]
            rows.append((value, [.99, .6, .91, .88, .99][image.width % 5]))
        return tuple(zip(*rows))

    rec = _Engine(fn)
    before = retry_line_context(images, texts, scores, rec.recognize)
    rec._recognizer.options = dict(context_group_skip=True, context_prefetch=bool(seed % 2))
    after = retry_line_context(images, texts, scores, rec.recognize)
    assert after[1:3] == before[1:3]
    assert [(z.size, z.tobytes()) for z in after[0]] == [(z.size, z.tobytes()) for z in before[0]]
    assert before[3].keys() == after[3].keys()
    for i, record in after[3].items():
        expected = before[3][i]
        omitted = record.pop("omitted_candidate", None)
        if omitted:
            assert not record["applied"] and record["selected_candidate"] is None
            old = expected["candidates"].pop(omitted["index"])
            assert old["padding_pixels"][0] == omitted["padding_pixels"]
            assert all(not can_pair(texts[i], x["text_raw"]) for x in record["candidates"])
            assert omitted["reason"] == "NO_COMPATIBLE_PARTNER"
        assert expected == record


def test_last_vote_can_win_and_must_run(translate):
    image = Image.new("RGB", (300, 60))

    def vote(crops):
        return (["Nợ" if im.width in (316, 348) else "Nợ x" for im in crops], [.99] * len(crops))

    rec = _Engine(vote)
    full = retry_line_context([image], ["Nợ x"], [.60], rec.recognize)
    rec._recognizer.options = {"context_group_skip": True}
    result = retry_line_context([image], ["Nợ x"], [.60], rec.recognize)
    assert result[1] == ["Nợ"]
    assert result[1:] == full[1:]
    assert len(result[3][0]["candidates"]) == 5
    for score in [.59, .90, float("nan")]:
        assert not retry_line_context([image], ["Nợ x"], [score], rec.recognize)[3]


@pytest.mark.parametrize("message", ["CUDA out of memory", "Unexpected VietOCR width partition"])
def test_restart_entire_context_on_failure(translate, monkeypatch, message):
    rec = _Engine(lambda crops: (["Nợ"] * len(crops), [.99] * len(crops)))
    rec._recognizer.options = {"context_group_skip": True}

    def fail(*args, **kwargs):
        raise RuntimeError(message)

    monkeypatch.setattr(rec._recognizer, "predict_prepared", fail)
    result = retry_line_context([Image.new("RGB", (110, 60))], ["Nợ x"], [.60], rec.recognize)
    assert rec.calls == [5] and result[1] == ["Nợ"]
    assert len(result[3][0]["candidates"]) == 5


def test_numeric_preservation_and_opt_in():
    assert can_pair("Phí", ".")
    assert not can_pair("X 1.250 VND", "1,250")
    assert not can_pair("Tổng 12 34 năm", "34 12")
    assert can_pair("Tổng 12 34 năm", "12 34")
    assert not can_pair("—", ".")
    for flag in ("context_group_skip", "context_window_2"):
        assert flag not in runtime_settings()
        assert runtime_settings({flag: False})[flag] is False
        with pytest.raises(ValueError):
            runtime_settings({flag: 1})
    with pytest.raises(ValueError):
        runtime_settings({"context_window_2": True})
    assert runtime_settings({"context_gpu_prefix": True, "context_window_2": True})["context_window_2"]


@pytest.mark.parametrize("key", ["context_group_skip", "context_window_2",
                                 "index_table_occurrences", "cache_layout_geometry"])
def test_one_flag_can_be_disabled_without_disabling_other_accelerators(key):
    from ocr_runtime.config import document_layout_settings, load_profiles

    profile = load_profiles()[1]["unified_gpu_full_ocr"]
    recognition = profile["vietocr_inference"]
    layout = profile["document_layout"]
    group = recognition if key in recognition else layout
    assert group[key] is True
    original = {**runtime_settings(recognition), **document_layout_settings(profile)}
    group[key] = False
    changed = {**runtime_settings(recognition), **document_layout_settings(profile)}
    assert changed == {**original, key: False}
    del group[key]
    assert key not in {**runtime_settings(recognition), **document_layout_settings(profile)}
