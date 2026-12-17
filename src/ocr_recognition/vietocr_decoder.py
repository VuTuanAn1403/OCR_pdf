"""Execution-only accelerators for the pinned VietOCR FP32 decoder.

Cache encoder projections only within one image bucket. Never approximate the
autoregressive self-attention, pad a prefix, or truncate a sequence. The graph
cache holds executable kernels and scratch buffers, not prior OCR predictions.
"""
from contextlib import contextmanager
import math
from threading import Lock


def causal_decode(language, target, memory, mask):
    embedded = language.pos_enc(language.embed_tgt(target) * math.sqrt(language.d_model))
    output = language.transformer.decoder(embedded, memory, tgt_mask=mask, tgt_is_causal=True)
    return language.fc(output.transpose(0, 1)), memory


def _heads(x, heads):
    length, batch, dim = x.shape
    depth = dim // heads
    return x.view(length, batch * heads, depth).transpose(0, 1).view(batch, heads, length, depth)


class _CrossAttention:
    """Packed K/V for a single immutable encoder output, as in PyTorch 2.12.1."""

    def __init__(self, module, memory):
        from torch.nn import functional as F
        self.module = module
        self.memory = memory
        self.original = module.forward
        dim = module.embed_dim
        self.qw, self.kw = module.in_proj_weight.split((dim, 2 * dim))
        self.qb, self.kb = module.in_proj_bias.split((dim, 2 * dim))
        self.linear = F.linear
        self.sdpa = F.scaled_dot_product_attention
        self.packed = None
        self.refresh()

    def refresh(self):
        # Same GEMM shape, packed projection and layout as _in_projection_packed.
        projected = self.linear(self.memory, self.kw, self.kb)
        packed = projected.unflatten(-1, (2, self.module.embed_dim)).movedim(-2, 0).contiguous()
        if self.packed is None:
            self.packed = packed
            self.k, self.v = (_heads(x, self.module.num_heads) for x in packed.unbind(0))
        else:
            # Captured kernels require stable addresses, even for new images.
            self.packed.copy_(packed)

    def __call__(self, query, key, value, *, need_weights=True, attn_mask=None,
                 key_padding_mask=None, is_causal=False):
        module = self.module
        if (key is not self.memory or value is not key or need_weights or is_causal
                or attn_mask is not None or key_padding_mask is not None or module.training):
            return self.original(query, key, value, need_weights=need_weights, attn_mask=attn_mask,
                                 key_padding_mask=key_padding_mask, is_causal=is_causal)
        length, batch, dim = query.shape
        q = _heads(self.linear(query, self.qw, self.qb), module.num_heads)
        out = self.sdpa(q, self.k, self.v, None, 0.0, False)
        out = out.permute(2, 0, 1, 3).contiguous().view(length * batch, dim)
        return self.linear(out, module.out_proj.weight, module.out_proj.bias).view(length, batch, dim), None


@contextmanager
def _projected(attentions):
    # Only touch the predictor's own instances, under its lock. Invoking
    # module(...) still runs placement hooks on every actual eager forward.
    installed = []
    try:
        for attention in attentions:
            module = attention.module
            if "forward" in vars(module):
                raise RuntimeError("Attention ownership changed")
            module.forward = attention
            installed.append(module)
        yield
    finally:
        for module in reversed(installed):
            del module.forward


def _supported(language, memory):
    import torch
    if (memory.device.type != "cuda" or memory.dtype != torch.float32 or not memory.is_contiguous()
            or torch.is_grad_enabled() or torch.is_autocast_enabled("cuda") or language.training
            or torch.is_inference_mode_enabled() or torch.cuda.is_current_stream_capturing()):
        return False
    for layer in language.transformer.decoder.layers:
        if type(layer) is not torch.nn.TransformerDecoderLayer:
            return False
        module = layer.multihead_attn
        if (type(module) is not torch.nn.MultiheadAttention or module.training
                or "forward" in vars(module) or module.batch_first or not module._qkv_same_embed_dim
                or module.bias_k is not None or module.bias_v is not None or module.add_zero_attn
                or module.in_proj_bias is None or module.in_proj_weight.dtype != memory.dtype):
            return False
    return True


def _binding(language, memory):
    """Refuse replay after code, parameter storage, stream or math-mode changes."""
    import torch
    from torch.nn.modules import module as hooks
    if hooks._global_forward_hooks or hooks._global_forward_pre_hooks:
        return None, ()
    modules, audits = [], set()
    for module in language.modules():
        if module.training or module._forward_pre_hooks or "forward" in vars(module):
            return None, ()
        modules.append(id(module))
        for hook in module._forward_hooks.values():
            audit = getattr(hook, "placement_audit", None)
            if audit is None:
                return None, ()
            audits.add(audit)
    tensors = []
    for value in (*language.parameters(), *language.buffers()):
        if value.device != memory.device or value.dtype != memory.dtype or value.is_inference():
            return None, ()
        tensors.append((id(value), value.data_ptr(), value._version, value.shape, value.stride()))
    return (modules, tensors, memory.device, torch.cuda.current_stream().cuda_stream,
            torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled(),
            torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled(),
            torch.backends.cuda.math_sdp_enabled(), torch.backends.cuda.cudnn_sdp_enabled()), audits


class _Replay:
    """One ordered prefix chain for the common [256, 4, 256] memory shape."""

    def __init__(self, language, memory, modules, binding):
        import torch
        self.language = language
        self.binding = binding
        self.stream = torch.cuda.Stream(device=memory.device)
        self.pool = torch.cuda.graph_pool_handle()
        self.memory = memory.clone()
        self.target = torch.empty((129, memory.size(1)), dtype=torch.long, device=memory.device)
        self.attentions = [_CrossAttention(module, self.memory) for module in modules]
        self.steps = []
        self.calls = 0

    def refresh(self, memory):
        self.memory.copy_(memory)
        for attention in self.attentions:
            attention.refresh()

    def _record(self, n, mask, audits):
        import torch
        graph = torch.cuda.CUDAGraph()
        with _projected(self.attentions):
            for audit in audits:
                audit.recording_graph = True
            try:
                # All prefix captures share a private pool. Replays run
                # serially from SOS to group EOS, in capture order.
                graph.capture_begin(pool=self.pool)
                try:
                    output, _ = causal_decode(self.language, self.target[:n], self.memory, mask)
                finally:
                    graph.capture_end()
            finally:
                for audit in audits:
                    audit.recording_graph = False
        return graph, output

    def capture(self, target, memory, audits):
        import torch
        n = len(target)
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        try:
            with torch.cuda.stream(self.stream):
                reference = self.language.forward_decoder(target, memory)[0]
                mask = self.language.gen_nopeek_mask(n).to(target.device)
                graph, output = self._record(n, mask, audits)
                graph.replay()
                if not torch.equal(reference.view(torch.int32), output.view(torch.int32)):
                    raise RuntimeError("Decoder replay logits differ from eager FP32")
                self.steps.append((graph, output, mask))
        finally:
            current.wait_stream(self.stream)

    def run(self, memory, audits, greedy):
        next_length = 1

        def decode(target, source):
            nonlocal next_length
            n = len(target)
            if n != next_length or source is not memory or target.device != source.device:
                raise RuntimeError("Unexpected decoder graph input")
            next_length += 1
            self.target[:n].copy_(target)
            if n > len(self.steps):
                self.capture(target, source, audits)
            else:
                self.steps[n - 1][0].replay()
                self.calls += 1
            return self.steps[n - 1][1], source

        return greedy(decode)


class _SplitReplay:
    """One chain per batch size. The memory length is never captured.

    Cross-attention calls are strict graph boundaries: keep Q alive, launch
    SDPA in eager mode on the current bucket's K/V, and copy its result into
    one shared slot before the next segment. No padding or re-batching.
    """

    # Only a recording budget. Longer prefixes run through the original
    # full-prefix decoder on the very same batch, with the same projected K/V.
    RECORD_LIMIT = 64
    MIN_FREE_BYTES = 1024 ** 3
    EXTENDED_LIMIT = 129
    EXTEND_FREE_BYTES = 1280 * 1024 ** 2

    def __init__(self, language, memory, binding, *, allow_extension=False):
        import torch
        self.language = language
        self.binding = binding
        self.stream = torch.cuda.Stream(device=memory.device)
        self.pool = torch.cuda.graph_pool_handle()
        # Graphs retain pointers to both buffers. Never resize a live capture.
        self.record_limit = self.RECORD_LIMIT
        capacity = self.EXTENDED_LIMIT if allow_extension else self.RECORD_LIMIT
        self.target = torch.empty((capacity, memory.size(1)), device=memory.device, dtype=torch.long)
        self.slot = memory.new_empty((capacity, *memory.shape[1:]))
        self.steps = []
        self.calls = self.eager_steps = 0

    def extend_for_context(self, device):
        import torch
        if (self.record_limit < len(self.target) and self.eager_steps >= self.RECORD_LIMIT
                and torch.cuda.mem_get_info(device)[0] >= self.EXTEND_FREE_BYTES):
            self.record_limit = len(self.target)

    @staticmethod
    def _execute(entry, attentions):
        from torch.nn.functional import scaled_dot_product_attention
        segments, final, output, _mask = entry
        if len(segments) != len(attentions):
            raise RuntimeError("Unexpected number of decoder boundaries")
        for (graph, query, slot), attention in zip(segments, attentions):
            graph.replay()
            slot.copy_(scaled_dot_product_attention(query, attention.k, attention.v, None, 0.0, False))
        final.replay()
        return output

    def _record(self, attentions, target, source, audits):
        import torch
        n = len(target)
        reference = self.language.forward_decoder(target, source)[0]
        mask = self.language.gen_nopeek_mask(n).to(target.device)
        segments = []
        active = None

        def start():
            nonlocal active
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=self.pool)
            active = graph

        def boundary(q, k, v, attn_mask, dropout, is_causal):
            nonlocal active
            previous, active = active, None
            previous.capture_end()
            i = len(segments)
            if (i >= len(attentions) or k is not attentions[i].k or v is not attentions[i].v
                    or attn_mask is not None or dropout != 0.0 or is_causal
                    or q.ndim != 4 or q.size(2) != n or q.size(0) != self.slot.size(1)
                    or q.size(1) * q.size(3) != self.slot.size(2)):
                raise RuntimeError("Unexpected cross-attention boundary")
            # _CrossAttention permutes back to [length, batch, heads, depth].
            slot = self.slot[:n].view(n, q.size(0), q.size(1), q.size(3)).permute(1, 2, 0, 3)
            segments.append((previous, q, slot))
            start()
            return slot

        originals = [attention.sdpa for attention in attentions]
        try:
            for attention in attentions:
                attention.sdpa = boundary
            with _projected(attentions):
                for audit in audits:
                    audit.recording_graph = True
                try:
                    start()
                    result = causal_decode(self.language, self.target[:n], source, mask)[0]
                finally:
                    if active is not None:
                        active.capture_end()
        finally:
            for audit in audits:
                audit.recording_graph = False
            for attention, original in zip(attentions, originals):
                attention.sdpa = original
        entry = (segments, active, result, mask)
        actual = self._execute(entry, attentions)
        if not torch.equal(actual.view(torch.int32), reference.view(torch.int32)):
            raise RuntimeError("Split decoder logits differ from eager FP32")
        self.steps.append(entry)
        return actual

    def run(self, memory, audits, greedy):
        import torch
        attentions = [_CrossAttention(layer.multihead_attn, memory)
                      for layer in self.language.transformer.decoder.layers]
        expected = 1
        can_record = True

        def decode(target, source):
            nonlocal expected, can_record
            n = len(target)
            if (n != expected or target.shape[1:] != self.target.shape[1:] or source is not memory
                    or target.device != source.device or target.dtype != self.target.dtype):
                raise RuntimeError("Unexpected split decoder input")
            expected += 1
            if n > len(self.steps) and can_record:
                can_record = (n <= self.record_limit
                              and torch.cuda.mem_get_info(memory.device)[0] >= self.MIN_FREE_BYTES)
            if not can_record:
                self.eager_steps += 1
                with _projected(attentions):
                    return self.language.forward_decoder(target, memory)
            self.target[:n].copy_(target)
            if n <= len(self.steps):
                self.calls += 1
                return self._execute(self.steps[n - 1], attentions), memory
            current = torch.cuda.current_stream()
            self.stream.wait_stream(current)
            try:
                with torch.cuda.stream(self.stream):
                    result = self._record(attentions, target, memory, audits)
                    return result, memory
            finally:
                current.wait_stream(self.stream)

        return greedy(decode)


class DecoderRuntime:
    """Per-predictor state. Bounded private graph pools, no OCR result cache."""

    # Number of complete eager buckets before recording. The ordinary
    # ordered replay path retains its original thresholds.
    split_warmup = 2
    wide_warmup = 3

    def __init__(self, language, *, cross_attention_cache, cuda_graph, split_cuda_graph=False,
                 context_graph_extension=False):
        self.language = language
        self.cross = cross_attention_cache
        self.graph = cuda_graph
        self.split = split_cuda_graph
        self.context_graph_extension = context_graph_extension
        self.chains = {}
        self.warmup = {}
        self.lock = Lock()
        self.replay = None
        self.wide_buckets = self.projected_buckets = 0
        self.disabled_reason = None

    def report(self):
        status = dict(projected_buckets=self.projected_buckets, wide_buckets=self.wide_buckets,
                      captured_steps=len(self.replay.steps) if self.replay else 0,
                      replayed_steps=self.replay.calls if self.replay else 0,
                      disabled_reason=self.disabled_reason)
        if self.split:
            status["split"] = {
                str(size): dict(captured_steps=len(chain.steps), replayed_steps=chain.calls,
                                eager_steps=chain.eager_steps)
                for size, chain in self.chains.items()
            }
            if self.context_graph_extension:
                status["extended_batches"] = sorted(
                    size for size, chain in self.chains.items() if chain.record_limit > chain.RECORD_LIMIT)
        return status

    def _graph(self, memory, max_length, modules):
        import torch
        if (self.split and self.cross and modules and memory.ndim == 3 and memory.dtype == torch.float32
                and memory.device.type == "cuda" and memory.device.index == torch.cuda.current_device()
                and 0 < memory.size(0) <= 256 and 1 <= memory.size(1) <= 4 and memory.size(2) == 256
                and max_length <= 128 and tuple(memory.shape) != (256, 4, 256)):
            batch = memory.size(1)
            self.warmup[batch] = self.warmup.get(batch, 0) + 1
            if self.warmup[batch] <= self.split_warmup:
                return None, ()
            binding, audits = _binding(self.language, memory)
            if binding is None:
                return None, ()
            chain = self.chains.get(batch)
            if chain is None:
                if torch.cuda.mem_get_info(memory.device)[0] < _SplitReplay.MIN_FREE_BYTES:
                    return None, ()
                chain = self.chains[batch] = _SplitReplay(
                    self.language, memory, binding, allow_extension=self.context_graph_extension)
            if chain.binding != binding:
                return None, ()
            return chain, audits
        if (not self.graph or tuple(memory.shape) != (256, 4, 256) or max_length > 128
                or memory.device.index != torch.cuda.current_device()):
            return None, ()
        self.wide_buckets += 1
        if self.wide_buckets <= self.wide_warmup:
            return None, ()
        binding, audits = _binding(self.language, memory)
        if binding is None:
            return None, ()
        if self.replay is None:
            if torch.cuda.mem_get_info(memory.device)[0] < 1024 ** 3:
                return None, ()
            self.replay = _Replay(self.language, memory, modules, binding)
        elif self.replay.binding != binding:
            return None, ()
        else:
            self.replay.refresh(memory)
        return self.replay, audits

    def run(self, memory, max_length, greedy, *, line_context=False):
        with self.lock:
            native = self.language.forward_decoder
            if self.disabled_reason or not _supported(self.language, memory):
                return greedy(native)
            modules = [layer.multihead_attn for layer in self.language.transformer.decoder.layers] if self.cross else []
            try:
                replay, audits = self._graph(memory, max_length, modules)
                if modules:
                    self.projected_buckets += 1
                if replay is not None:
                    if line_context and self.context_graph_extension and isinstance(replay, _SplitReplay):
                        replay.extend_for_context(memory.device)
                    return replay.run(memory, audits, greedy)
                if modules:
                    with _projected([_CrossAttention(module, memory) for module in modules]):
                        return greedy(native)
            except RuntimeError as exc:
                # Retry this entire bucket with the same batch membership,
                # source and EOS rules, before the engine's OOM/split policy.
                self.disabled_reason = str(exc)[:240] or type(exc).__name__
                self.replay = None
                self.chains.clear()
            return greedy(native)
