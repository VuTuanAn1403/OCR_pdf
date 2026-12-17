"""Synchronous rasterization for the pinned Docling one-page OCR bridge.

Imported only in the Docling worker. The threaded backend constructs its own
parser, so the factory must select this backend before opening the PDF.
"""
from io import BytesIO

from docling.backend import docling_parse_backend as db
from docling_parse.pdf_parser import _copy_render_config


class SynchronousBridgeBackend(db.ThreadedDoclingParseDocumentBackend):
    """Keep Docling's text cells and geometry, but render after native parse."""

    def __init__(self, in_doc, path_or_stream, options=None):
        # Calling the threaded backend constructor would start the async renderer.
        options = options or db.PdfBackendOptions()
        db.PdfDocumentBackend.__init__(self, in_doc, path_or_stream, options)
        self._closed = True
        self._iterating = False
        settings = (options if isinstance(options, db.ThreadedDoclingParseBackendOptions)
                    else db.ThreadedDoclingParseBackendOptions())
        if not settings.render_pages:
            raise db.DocumentLoadError("The synchronous OCR bridge requires page images")
        self._render_pages = True
        self._render_config = db.RenderConfig()
        self._render_config.scale = settings.render_scale
        decode = db._make_docling_parse_decode_config(
            enforce_same_font=options.enforce_same_font,
            release_native_memory_every_n_pages=settings.release_native_memory_every_n_pages,
        )
        content = db._make_docling_parse_page_content_config(
            create_words=True, create_textlines=True, materialize_char_cells=options._materialize_char_cells,
            compute_shapes=True, include_bitmap_bytes=options.include_bitmap_images,
        )
        # In parse-only mode the native decoder must explicitly extract bitmap
        # bytes. Keep the original materialization policy for the returned cells.
        config = db.ThreadedPdfParserConfig(
            loglevel="fatal", threads=settings.parser_threads or db.AcceleratorOptions().num_threads,
            render_config=None, page_content_config=content.model_copy(update={"include_bitmap_bytes": True}),
        )
        self.parser = db.DoclingThreadedPdfParser(parser_config=config, decode_config=decode)
        self.parser._content_config = content
        if isinstance(self.path_or_stream, BytesIO):
            self.path_or_stream.seek(0)
        try:
            self.doc_key = self.parser.load(
                self.path_or_stream, password=options.password.get_secret_value() if options.password else None,
                page_range=in_doc.limits.page_range,
            )
        except (RuntimeError, ValueError) as exc:
            raise db.DocumentLoadError(f"Failed to load OCR bridge {self.document_hash}") from exc
        self._closed = False
        if self.page_count() != 1:
            self.unload()
            raise db.DocumentLoadError("The synchronous OCR bridge expects one page")

    def iter_pages(self):
        self._iterating = True
        try:
            for result in self.parser.iterate_results():
                if result.success:
                    config = _copy_render_config(self._render_config)
                    result._render_config = config
                    result._default_image = result._render_image_at_scale(config.scale)
                    # Parse-only results have no native bitmap shape. Bind the
                    # actual raster dimensions to this result, never the class.
                    result._default_canvas_size = lambda size=result._default_image.size: size
                yield db.ThreadedDoclingParsePageBackend(result, rendered=True)
        finally:
            self._iterating = False
