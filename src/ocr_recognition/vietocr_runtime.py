"""Conservative execution optimizations for the pinned VietOCR greedy decoder.

The batch membership, full-prefix model calls, softmax, EOS lifetime and NumPy
confidence formula stay identical to VietOCR 0.3.13 (Apache-2.0). Token ties and
non-finite values use the original CPU topk(5), including its tie breaking.
No global VietOCR functions or installed package files are modified.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import inspect
import math
import os

from ocr_recognition.context_steps import RetryBucket, window_greedy
from ocr_recognition.vietocr_decoder import DecoderRuntime, causal_decode

CONTEXT_OPTIONS = ("context_prefetch", "context_gpu_prefix", "context_graph_extension",
                   "context_group_skip", "context_window_2")


def _compatible_state(model, state):
    """A meta model must have no uninitialized or implicitly converted tensors."""
    import torch
    template = model.state_dict()
    registered = {k for k, _ in model.named_parameters()} | {k for k, _ in model.named_buffers()}
    if not isinstance(state, dict) or registered != template.keys() or state.keys() != template.keys():
        return False
    for name, target in template.items():
        source = state[name]
        if (not target.is_meta or type(source) is not torch.Tensor
                or source.dtype != target.dtype or source.shape != target.shape
                or source.layout != torch.strided or source.stride() != target.stride()
                or source.storage_offset() != 0):
            return False
    return True


def load_transformer_predictor(cfg, predictor):
    """Construct the pinned inference-only VGG transformer without random weight allocation."""
    if (os.environ.get("OCR_VIETOCR_META_LOAD", "1") != "1" or cfg["device"] != "cuda"
            or cfg.get("seq_modeling") != "transformer" or cfg.get("backbone") != "vgg19_bn"
            or cfg["cnn"].get("pretrained") is not False or predictor.__module__ != "vietocr.tool.predictor"):
        return predictor(cfg)
    import torch
    from vietocr.tool.translate import build_model
    if torch.__version__.split("+")[0] != "2.12.1" or torch.is_inference_mode_enabled():
        return predictor(cfg)
    try:
        with torch.device("meta"):
            model, vocab = build_model(dict(cfg, device="meta"))
    except (RuntimeError, TypeError, NotImplementedError):
        return predictor(cfg)
    if not _supported_language(model):
        return predictor(cfg)
    # A checkpoint read error must propagate. Do not retry with relaxed deserialization.
    state = torch.load(cfg["weights"], map_location=torch.device("cuda"), weights_only=True)
    if not _compatible_state(model, state):
        del state, model
        return predictor(cfg)
    model.load_state_dict(state, strict=True, assign=True)
    if any(t.device != torch.device("cuda", torch.cuda.current_device())
           for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("VietOCR checkpoint was not fully materialized on the selected GPU")
    # Same four fields initialized by VietOCR 0.3.13 Predictor.__init__.
    result = predictor.__new__(predictor)
    result.config, result.model, result.vocab, result.device = cfg, model, vocab, cfg["device"]
    return result


def runtime_settings(value=None):
    value = {} if value is None else value
    names = {"causal_mask_cache", "gpu_token_selection", "cross_attention_cache", "cuda_graph", "split_cuda_graph"}
    names.update(CONTEXT_OPTIONS)
    if not isinstance(value, dict) or set(value) - names or any(type(v) is not bool for v in value.values()):
        raise ValueError("vietocr_inference accepts only boolean options: " + ", ".join(sorted(names)))
    if any(value.get(k) for k in ("cross_attention_cache", "cuda_graph", "split_cuda_graph")) and not value.get("gpu_token_selection"):
        raise ValueError("vietocr_inference decoder accelerators require gpu_token_selection")
    if value.get("split_cuda_graph") and not value.get("cross_attention_cache"):
        raise ValueError("split_cuda_graph requires cross_attention_cache")
    if value.get("context_window_2") and not value.get("context_gpu_prefix"):
        raise ValueError("context_window_2 requires context_gpu_prefix")
    for name in ("split_cuda_graph", *CONTEXT_OPTIONS):
        if name not in value:
            names.remove(name)  # Match existing profiles and receipt schemas.
    return {name: value.get(name, False) for name in sorted(names)}


class CausalMaskRuntime:
    """Memoize the original mask, with an explicit, already-known causal hint."""
    def __init__(self, language):
        self.language = language
        self.original = language.forward_decoder
        self.masks = {}
        self.hits = self.misses = 0
        self.callback = self.decode
        language.forward_decoder = self.callback

    def decode(self, tgt, memory):
        if self.language.training:
            return self.original(tgt, memory)
        length = tgt.shape[0]
        key = (tgt.device, length)
        mask = self.masks.get(key)
        if mask is None:
            # Use the upstream construction and layout, not a differently
            # strided slice of a large GPU mask. This is a cache budget, not
            # a token limit: longer inputs still execute without caching.
            mask = self.language.gen_nopeek_mask(length).to(tgt.device)
            self.misses += 1
            if 1 <= length <= 129:
                self.masks[key] = mask
        else:
            self.hits += 1
        return causal_decode(self.language, tgt, memory, mask)

    def close(self):
        if self.language.__dict__.get("forward_decoder") is not self.callback:
            raise RuntimeError("VietOCR decoder runtime ownership changed")
        del self.language.forward_decoder
        self.masks.clear()


def _supported_language(model):
    import torch
    from vietocr.model.seqmodel.transformer import LanguageTransformer
    language = getattr(model, "transformer", None)
    # Future package/API changes fall back rather than applying an unchecked hint.
    return (torch.__version__.split("+")[0] == "2.12.1"
            and type(language) is LanguageTransformer
            and getattr(language.forward_decoder, "__func__", None) is LanguageTransformer.forward_decoder
            and getattr(language.gen_nopeek_mask, "__func__", None) is LanguageTransformer.gen_nopeek_mask
            and type(language.transformer.decoder) is torch.nn.TransformerDecoder
            and "tgt_is_causal" in inspect.signature(language.transformer.decoder.forward).parameters)


def _rgb_input(image, height, minimum, maximum, original):
    """Preserve VietOCR 0.3.13 resize, channel layout and all 256 FP32 pixel values."""
    from PIL import Image
    if type(image) is not Image.Image or image.mode != "RGB":
        return original(image, height, minimum, maximum)
    import numpy as np
    import torch
    from vietocr.tool.translate import resize

    # An RGB conversion here would just copy an already decoded image.
    size = resize(*image.size, height, minimum, maximum)
    rgb = image.resize(size, Image.LANCZOS)
    channels = np.asarray(rgb).transpose(2, 0, 1)
    # No float64 staging buffer. Keep the zero stride on the new batch axis.
    pixels = np.divide(channels, 255, dtype=np.float32)
    return torch.from_numpy(pixels[np.newaxis, ...])


class OptimizedVietOCRPredictor:
    def __init__(self, predictor, options):
        self.base = predictor
        self.options = runtime_settings(options)
        self.model, self.config = predictor.model, predictor.config
        self.vocab, self.device = predictor.vocab, predictor.device
        self.mask_runtime = None
        self.decoder_runtime = None
        self.token_steps = self.cpu_selection_fallbacks = 0
        self._context_pool = None
        self.prefetched_crops = self.context_prefix_batches = 0
        self.supported = _supported_language(self.model)
        if self.supported and self.options["causal_mask_cache"]:
            self.mask_runtime = CausalMaskRuntime(self.model.transformer)
        if self.supported and (self.options["cross_attention_cache"] or self.options["cuda_graph"]):
            self.decoder_runtime = DecoderRuntime(
                self.model.transformer, cross_attention_cache=self.options["cross_attention_cache"],
                cuda_graph=self.options["cuda_graph"], split_cuda_graph=self.options.get("split_cuda_graph", False),
                context_graph_extension=self.options.get("context_graph_extension", False))

    def shutdown_prefetch(self):
        if self._context_pool is not None:
            self._context_pool.shutdown(wait=True, cancel_futures=True)
            self._context_pool = None

    def close(self):
        self.shutdown_prefetch()
        self.decoder_runtime = None
        if self.mask_runtime is not None:
            self.mask_runtime.close()
            self.mask_runtime = None

    def report(self):
        result = dict(requested=self.options, supported=self.supported,
                    decoder=self.decoder_runtime.report() if self.decoder_runtime else None,
                    causal_mask_cache=self.mask_runtime is not None,
                    mask_cache_hits=self.mask_runtime.hits if self.mask_runtime else 0,
                    mask_cache_misses=self.mask_runtime.misses if self.mask_runtime else 0,
                    gpu_token_steps=self.token_steps, cpu_selection_fallbacks=self.cpu_selection_fallbacks)
        if any(self.options.get(key) for key in CONTEXT_OPTIONS):
            result.update(prefetched_crops=self.prefetched_crops, context_prefix_batches=self.context_prefix_batches)
        return result

    @staticmethod
    def _cpu_selection(output):
        import torch
        values, indices = torch.topk(output.to("cpu"), 5)
        return values[:, -1, 0].tolist(), indices[:, -1, 0].tolist()

    def _fallback_selection(self, output, destination):
        import torch
        self.cpu_selection_fallbacks += 1
        values, indices = self._cpu_selection(output)
        if destination is not None:
            destination.copy_(torch.LongTensor(indices))
        return values, indices

    def select_next(self, output, *, destination=None):
        import torch
        # Other dtypes/backends keep the original path. The fast path only
        # selects from the unchanged full-prefix FP32 softmax output.
        if (output.device.type != "cuda" or output.dtype != torch.float32
                or not 5 <= output.shape[-1] <= 2 ** 24):
            return self._fallback_selection(output, destination)
        values, indices = torch.topk(output[:, -1, :], 2)
        if destination is not None:
            destination.copy_(indices[:, 0])
        # A single small transfer; FP32 represents all vocabulary indices
        # exactly under the guard above. Probabilities are never cast.
        payload = torch.cat((values, indices[:, :1].to(values.dtype)), dim=1).to("cpu").tolist()
        if any(not math.isfinite(row[0]) or not math.isfinite(row[1]) or row[0] == row[1] for row in payload):
            # Replace the speculative GPU choice before the next decoder step.
            return self._fallback_selection(output, destination)
        self.token_steps += 1
        # A unique finite maximum has the same exact value/index on CPU and
        # GPU. Ties are handled above, without inventing a margin threshold.
        return [row[0] for row in payload], [int(row[2]) for row in payload]

    def _context_greedy(self, decode, memory, max_length, sos_token, eos_token):
        """Keep the prefix on device, including post-EOS tokens for shorter rows."""
        import torch
        batch = memory.size(1)
        prefix = torch.empty((max_length + 2, batch), dtype=torch.long, device=memory.device)
        prefix[0].fill_(sos_token)
        sentences, probabilities = [[sos_token] * batch], [[1] * batch]
        ended = [sos_token == eos_token] * batch
        state = memory
        for step in range(max_length + 1):
            if all(ended):
                break
            output, state = decode(prefix[:step + 1], state)
            values, indices = self.select_next(torch.softmax(output, dim=-1), destination=prefix[step + 1])
            probabilities.append(values)
            sentences.append(indices)
            ended = [done or token == eos_token for done, token in zip(ended, indices, strict=True)]
            del output
        return sentences, probabilities

    def translate(self, image, max_seq_length=128, sos_token=1, eos_token=2, *, line_context=False):
        import numpy as np
        import torch
        self.model.eval()
        with torch.no_grad():
            source = self.model.cnn(image)
            memory = self.model.transformer.forward_encoder(source)
            use_prefix = (line_context and self.options.get("context_gpu_prefix", False)
                          and max_seq_length == 128 and memory.is_cuda and memory.dtype == torch.float32)
            if use_prefix:
                self.context_prefix_batches += 1

            window = 2 if self.options.get("context_window_2") else 0

            def greedy(decode):
                if use_prefix and window:
                    try:
                        return window_greedy(self, decode, memory, max_seq_length, sos_token, eos_token, window)
                    except RuntimeError as exc:
                        raise RetryBucket from exc
                if use_prefix:
                    return self._context_greedy(decode, memory, max_seq_length, sos_token, eos_token)
                state = memory
                sentences, probabilities = [[sos_token] * len(image)], [[1] * len(image)]
                step = 0
                while step <= max_seq_length and not all(np.any(np.asarray(sentences).T == eos_token, axis=1)):
                    target = torch.LongTensor(sentences).to(image.device)
                    output, state = decode(target, state)
                    values, indices = self.select_next(torch.softmax(output, dim=-1))
                    probabilities.append(values)
                    sentences.append(indices)
                    step += 1
                    del output
                return sentences, probabilities

            runtime = getattr(self, "decoder_runtime", None)

            def run():
                if runtime is None:
                    return greedy(self.model.transformer.forward_decoder)
                return runtime.run(memory, max_seq_length, greedy, line_context=line_context)

            try:
                sentences, probabilities = run()
            except RetryBucket:
                window = 0
                sentences, probabilities = run()
            sentences = np.asarray(sentences).T
            probabilities = np.asarray(probabilities).T
            probabilities = np.multiply(probabilities, sentences > 3)
            probabilities = np.sum(probabilities, axis=-1) / (probabilities > 0).sum(-1)
        return sentences, probabilities

    def predict(self, image, return_prob=False):
        if not self.supported or not self.options["gpu_token_selection"] or self.config["predictor"]["beamsearch"]:
            return self.base.predict(image, return_prob=return_prob)
        from vietocr.tool.translate import process_input
        dataset = self.config["dataset"]
        tensor = process_input(image, dataset["image_height"], dataset["image_min_width"], dataset["image_max_width"])
        sentences, probabilities = self.translate(tensor.to(self.config["device"]))
        text, probability = self.vocab.decode(sentences[0].tolist()), probabilities[0]
        return (text, probability) if return_prob else text

    def predict_batch(self, images, return_prob=False):
        if not self.supported or not self.options["gpu_token_selection"]:
            return self.base.predict_batch(images, return_prob=return_prob)
        return self.predict_prepared(self.prepare_batch(images), return_prob)

    def prepare_batch(self, images):
        """CPU-only resize and bucketing. Never touch the model or a CUDA stream here."""
        from vietocr.tool.translate import process_input
        dataset = self.config["dataset"]
        buckets, positions = defaultdict(list), defaultdict(list)
        fast = os.environ.get("OCR_FAST_RGB_CROPS", "1") == "1"
        shape = dataset["image_height"], dataset["image_min_width"], dataset["image_max_width"]
        for index, image in enumerate(images):
            tensor = _rgb_input(image, *shape, process_input) if fast else process_input(image, *shape)
            buckets[tensor.shape[-1]].append(tensor)
            positions[tensor.shape[-1]].append(index)
        return len(images), buckets, positions

    def prefetch_context(self, crops, chunks):
        """Prepare one group ahead on CPU. The caller consumes batches in their original order."""
        if self._context_pool is None:
            self._context_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vietocr-context")

        def prepare(start):
            return [self.prepare_batch([crops[i] for i in indices]) for indices in chunks[start:start + 8]]

        pending = self._context_pool.submit(prepare, 0)
        try:
            for start in range(0, len(chunks), 8):
                group = pending.result()
                if start + 8 < len(chunks):
                    pending = self._context_pool.submit(prepare, start + 8)
                for batch in group:
                    self.prefetched_crops += batch[0]
                    yield batch
        finally:
            pending.cancel()

    def predict_prepared(self, prepared, return_prob=False, *, line_context=False):
        import torch
        count, buckets, positions = prepared
        texts, probabilities = [0] * count, [0] * count
        for width, batch in buckets.items():
            tensor = torch.cat(batch, 0).to(self.device)
            sentences, values = self.translate(tensor, line_context=line_context)
            decoded = self.vocab.batch_decode(sentences.tolist())
            for index, text, probability in zip(positions[width], decoded, values.tolist()):
                texts[index], probabilities[index] = text, probability
        return (texts, probabilities) if return_prob else texts


def configure_predictor(predictor, options=None):
    options = runtime_settings(options)
    if isinstance(predictor, OptimizedVietOCRPredictor):
        if predictor.options == options:
            return predictor
        predictor.close()
        predictor = predictor.base
    if not any(options.values()):
        return predictor
    return OptimizedVietOCRPredictor(predictor, options)
