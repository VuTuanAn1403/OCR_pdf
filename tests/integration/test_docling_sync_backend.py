"""Exercise the pinned PDF parser with real vector, text and bitmap content, offline."""
from pathlib import Path
import os
import subprocess

import pytest


def test_render_after_parse_retains_bitmap_and_vector(tmp_path):
    root = Path(__file__).resolve().parents[2]
    worker = root / ".venv-v62" / "docling" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not worker.is_file():
        pytest.skip("isolated Docling runtime unavailable")
    pdf = pytest.importorskip("pymupdf")
    bridge = tmp_path / "single.pdf"
    with pdf.open() as doc:
        page = doc.new_page(width=128, height=128)
        pixel = pdf.Pixmap(pdf.csRGB, pdf.IRect(0, 0, 4, 4), False)
        pixel.clear_with(32)
        page.insert_image((8, 8, 44, 44), pixmap=pixel)
        page.draw_rect((84, 84, 120, 120), color=None, fill=(0, 0, 0))
        page.insert_text((9, 65), "Revenue 2026")
        doc.save(bridge)
    script = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path('src').resolve()))
from docling.backend import docling_parse_backend as db
from docling.backend.pdf_backend import iter_pdf_page_backends
from docling.datamodel.document import InputDocument
from docling.datamodel.base_models import InputFormat
from docling.datamodel.backend_options import ThreadedDoclingParseBackendOptions
from docling_parse.pdf_parser import PageParseResult
from ocr_workers.docling_server import _pdf_format_options
parser = db.DoclingThreadedPdfParser
default_canvas = PageParseResult._default_canvas_size
backend = _pdf_format_options({'synchronous_render': True})['backend']
for attempt in range(2):
    doc = InputDocument(Path(sys.argv[1]), InputFormat.PDF, backend,
                        backend_options=ThreadedDoclingParseBackendOptions(parser_threads=2))
    assert doc.valid and doc.page_count == 1
    try:
        p, = list(iter_pdf_page_backends(doc._backend, [1]))
        try:
            image = p.get_page_image(scale=1).convert('L')
            assert image.getpixel((20, 20)) < 80 and image.getpixel((100, 100)) < 80
            assert image.getpixel((70, 12)) > 245
            result = p._result
            original = result.get_image()
            assert result._default_canvas_size() == original.size
            assert result.get_image(canvas_size=original.size) is original
            resized = result.get_image(canvas_size=(64, 64))
            assert resized.size == (64, 64) and resized.convert('L').getpixel((10, 10)) < 80
            assert result.get_image() is original
            for invalid in (dict(canvas_size=(0, 64)), dict(canvas_size=(64, 64), scale=2)):
                try:
                    result.get_image(**invalid)
                    raise AssertionError("Invalid canvas options must fail")
                except ValueError:
                    pass
            assert '2026' in ' '.join(v.text for v in p.get_segmented_page().textline_cells)
        finally:
            p.unload()
    finally:
        doc._backend.unload()
    assert db.DoclingThreadedPdfParser is parser
    assert PageParseResult._default_canvas_size is default_canvas
"""
    subprocess.run([str(worker), "-B", "-X", "utf8", "-c", script, str(bridge)], cwd=root,
                   env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"), timeout=120, check=True)
