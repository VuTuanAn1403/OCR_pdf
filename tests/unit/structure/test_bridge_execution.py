"""A faster hidden-text bridge must retain pixels, text and geometry exactly."""
from copy import deepcopy
from types import SimpleNamespace

import pymupdf
import pytest

from ocr_contracts.geometry import LINE_ORIENTATION_METHOD
from ocr_contracts.text_block import TextBlock
from ocr_structure.ocr_bridge import ocr_bridge


def make_page(lines):
    blocks = [TextBlock(text=text, text_raw=text, page=1, source_id=f"line-{i}", bbox=box,
                        recognition_provenance={} if angle is None else
                        {"method": LINE_ORIENTATION_METHOD, "rotation_clockwise_degrees": angle})
              for i, (text, box, angle) in enumerate(lines)]
    return SimpleNamespace(width=400, height=400, blocks=blocks[::2],
                           metadata={"text_evidence": {"items": [b.model_dump() for b in blocks]}})


def observe(page, source):
    coverage, placements = {}, []
    with ocr_bridge(source, page, 144, orientation_placements=placements, source_coverage=coverage) as layer:
        with pymupdf.open(stream=layer.tobytes(), filetype="pdf") as saved:
            output = saved[0]
            raw = output.get_text("rawdict", flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
            assert "PRIVATE_NATIVE" not in output.get_text()
            return (output.get_pixmap(dpi=144, alpha=False).samples, raw, output.get_texttrace(),
                    coverage, placements), len(output.get_contents())


@pytest.mark.parametrize("mode", ["00", "01", "10", "11", "default"])
@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_hidden_stream_parity_after_serialization(monkeypatch, mode, angle):
    box = [250, 20, 278, 240] if angle in (90, 270) else [20, 160, 240, 183]
    lines = [
        ("Nợ ngắn hạn 01/01/2026", [20, 20, 215, 37], None),
        ("(12.340.000) VNĐ", [21, 43, 215, 60], None),
        ("Bảng tổng hợp\nđã kiểm toán", [22, 61, 216, 98], None),
        ("Đắk Lắk 5,2%", box, angle),
        ("1.000\u00a0đồng ", [26, 99, 230, 130], None),
        ("", [27, 134, 200, 150], None),
    ]
    page = make_page(lines)
    frozen = deepcopy(page.metadata)
    original = [b.model_dump() for b in page.blocks]
    flags = ("OCR_BRIDGE_BATCH_TEXT", "OCR_BRIDGE_GLYPH_PREFETCH")
    with pymupdf.open() as pdf:
        source = pdf.new_page(width=400, height=400)
        source.insert_text((20, 269), "PRIVATE_NATIVE")
        for key in flags:
            monkeypatch.setenv(key, "0")
        reference, old_streams = observe(page, source)
        for i, key in enumerate(flags):
            if mode == "default":
                monkeypatch.delenv(key, raising=False)
            else:
                monkeypatch.setenv(key, mode[i])
        trial, streams = observe(page, source)
        assert trial == reference
        assert all(span["type"] == 3 for span in trial[2])
        assert trial[4][0]["status"] == "PLACED_ORIENTATION_HYPOTHESIS"
        if mode in ("10", "11", "default"):
            assert streams < old_streams
        else:
            assert streams == old_streams
    assert page.metadata == frozen and [b.model_dump() for b in page.blocks] == original


def test_no_text_and_native_rejection(monkeypatch):
    monkeypatch.setenv("OCR_BRIDGE_BATCH_TEXT", "1")
    monkeypatch.setenv("OCR_BRIDGE_GLYPH_PREFETCH", "1")
    with pymupdf.open() as pdf:
        source = pdf.new_page(width=400, height=400)
        result, _ = observe(make_page([]), source)
        assert not result[2] and not result[4]
        page = make_page([("Not OCR", [30, 30, 250, 43], None)])
        page.blocks[0].source = "native"
        with pytest.raises(ValueError, match="refuses native text"):
            observe(page, source)


def test_prefetch_bound_and_unsupported_glyph(monkeypatch):
    calls = []
    original = pymupdf.Document.get_char_widths

    def record(doc, *args, **kwargs):
        calls.append((args, kwargs))
        return original(doc, *args, **kwargs)

    monkeypatch.setattr(pymupdf.Document, "get_char_widths", record)
    page = make_page([("Thông tin", [20, 20, 240, 47], None),
                      ("𐀀", [22, 50, 245, 77], 0)])
    with pymupdf.open() as pdf:
        source = pdf.new_page(width=400, height=400)
        monkeypatch.setenv("OCR_BRIDGE_GLYPH_PREFETCH", "0")
        before, _ = observe(page, source)
        baseline_calls = len(calls)
        calls.clear()
        monkeypatch.setenv("OCR_BRIDGE_GLYPH_PREFETCH", "1")
        after, _ = observe(page, source)
        assert after == before and len(calls) == baseline_calls
        assert after[4][0]["status"] == "KEPT_FOR_REVIEW"


def test_default_warms_vietnamese_widths_once_before_drawing(monkeypatch):
    calls = []
    widths = pymupdf.Document.get_char_widths
    insert = pymupdf.Shape.insert_text

    def record(doc, xref, *args, **kwargs):
        # insert_font initializes the font with its own default width table.
        limit = args[0] if args else kwargs.get("limit")
        if limit is not None:
            calls.append(limit)
        return widths(doc, xref, *args, **kwargs)

    def draw(shape, *args, **kwargs):
        calls.append("draw")
        return insert(shape, *args, **kwargs)

    monkeypatch.delenv("OCR_BRIDGE_GLYPH_PREFETCH", raising=False)
    monkeypatch.setattr(pymupdf.Document, "get_char_widths", record)
    monkeypatch.setattr(pymupdf.Shape, "insert_text", draw)
    text = "Thuyết minh số liệu, những khoản nợ"
    with pymupdf.open() as pdf:
        source = pdf.new_page(width=400, height=400)
        page = make_page([("001", [20, 20, 100, 45], None), (text, [20, 60, 310, 90], None)])
        observe(page, source)
        assert calls[:2] == [max(map(ord, text)) + 1, "draw"]
