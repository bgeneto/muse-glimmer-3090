# SPDX-License-Identifier: Apache-2.0
"""Keep the vision tower's block weights in host RAM, on the GPU one block at a time.

Enabled by GLIMMER_Q4_VISION_OFFLOAD=1 (see __init__.register).  After
GPUModelRunner.load_model, every block of `vision_encoder.transformer` copies its
parameters into one contiguous host buffer (pinned when possible) and drops its
GPU storage.  While a block runs, a forward pre-hook copies the buffer into ONE
GPU staging buffer shared by all blocks and points the parameters at it; a
forward hook points them back at a storage-free placeholder.

Why one staging buffer is safe: the copy, the block's kernels and the next
block's copy are all queued on the current stream, so they run in order.  If the
encoder is ever run from a different stream than the previous image, an event
recorded after each block makes the next copy wait for it.

Between forwards a parameter keeps its shape, dtype and device (the placeholder
is a stride-0 expand of one element), so queries on it keep working.  The bytes
that reach the kernels are the checkpoint's, so the output is bit-identical.
Cost: one host-to-device copy of the tower (~3.5 GB) per image batch.
"""

import logging

log = logging.getLogger("vllm.glimmer_q4.vision_offload")

_RUNNER = "vllm.v1.worker.gpu.model_runner"
_ALIGN = 512  # same alignment as the caching allocator gives the original weights


class _Block:
    __slots__ = ("module", "params", "layout", "size", "host", "views", "holders")


class VisionOffload:
    def __init__(self, blocks, device, pin: bool):
        import torch

        self.torch = torch
        self.device = device
        self.pin = pin
        self.active = False
        self.event = torch.cuda.Event()
        self.event_recorded = False
        self.placeholders: dict = {}
        self.entries: list[_Block] = []
        self.staging = None
        self.handles: list = []
        for module in blocks:
            e = _Block()
            e.module = module
            self.entries.append(e)

    # ---- layout -------------------------------------------------------------
    @staticmethod
    def offloadable(module) -> bool:
        return all(
            p.is_cuda and p.is_contiguous()
            for p in module.parameters()
        )

    def _layout(self, e: _Block) -> int:
        e.params, e.layout, off = [], [], 0
        for p in e.module.parameters():
            n = p.numel() * p.element_size()
            e.params.append(p)
            e.layout.append((off, n, p.dtype, tuple(p.shape)))
            off += -(-n // _ALIGN) * _ALIGN
        e.size = off
        return off

    def _placeholder(self, dtype, shape):
        torch = self.torch
        base = self.placeholders.get(dtype)
        if base is None:
            base = self.placeholders[dtype] = torch.zeros(1, dtype=dtype, device=self.device)
        return base.expand(shape)

    # ---- offload / restore ----------------------------------------------------
    def offload(self) -> int:
        """Copy every block to host memory and free its GPU storage.  Returns bytes."""
        torch = self.torch
        total, biggest = 0, 0
        for e in self.entries:
            size = self._layout(e)
            e.host = torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=self.pin)
            for p, (off, n, dtype, shape) in zip(e.params, e.layout):
                e.host[off : off + n].view(dtype).view(shape).copy_(p.data)
            total += size
            biggest = max(biggest, size)
        torch.cuda.synchronize(self.device)
        if self.staging is None or self.staging.numel() < biggest:
            self.staging = torch.empty(biggest, dtype=torch.uint8, device=self.device)
        for e in self.entries:
            e.views = [
                self.staging[off : off + n].view(dtype).view(shape)
                for off, n, dtype, shape in e.layout
            ]
            e.holders = [self._placeholder(d, shp) for _, _, d, shp in e.layout]
            for p, ph in zip(e.params, e.holders):
                p.data = ph
        self.active = True
        torch.cuda.empty_cache()
        return total

    def restore(self) -> None:
        """Back to ordinary GPU weights (the hooks become no-ops)."""
        self.active = False
        self.torch.cuda.synchronize(self.device)
        for e in self.entries:
            for p, (off, n, dtype, shape) in zip(e.params, e.layout):
                p.data = e.host[off : off + n].view(dtype).view(shape).to(self.device)
            e.host = e.views = e.holders = None

    # ---- hooks -------------------------------------------------------------------
    def attach(self) -> None:
        torch = self.torch
        non_blocking = self.pin
        stream = torch.cuda.current_stream

        def make(e: _Block):
            def pre(module, args):
                if not self.active:
                    return
                if self.event_recorded:
                    stream().wait_event(self.event)
                self.staging[: e.size].copy_(e.host, non_blocking=non_blocking)
                for p, v in zip(e.params, e.views):
                    p.data = v

            def post(module, args, output):
                if not self.active:
                    return
                for p, ph in zip(e.params, e.holders):
                    p.data = ph
                self.event.record()
                self.event_recorded = True

            return pre, post

        for e in self.entries:
            pre, post = make(e)
            self.handles.append(e.module.register_forward_pre_hook(pre))
            self.handles.append(e.module.register_forward_hook(post, always_call=True))


def find_blocks(model):
    for name, module in model.named_modules():
        if name.endswith("vision_encoder.transformer") and hasattr(module, "__len__"):
            return list(module)
    return []


def apply(model, device, pin: bool | None = None) -> VisionOffload | None:
    """Offload the vision blocks of `model`; None if it has none."""
    import torch

    blocks = find_blocks(model)
    if not blocks:
        return None
    if pin is None:
        try:
            from vllm.utils.torch_utils import PIN_MEMORY as pin
        except Exception:
            pin = False
    skipped = [b for b in blocks if not VisionOffload.offloadable(b)]
    blocks = [b for b in blocks if b not in skipped]
    if not blocks:
        return None
    off = VisionOffload(blocks, device, bool(pin))
    try:
        moved = off.offload()
    except RuntimeError as e:
        if not pin:
            raise
        # nothing was freed yet: the host buffers are allocated before any GPU storage is dropped
        log.warning("glimmer_q4 vision offload: pinned memory failed (%s), using pageable", e)
        off = VisionOffload(blocks, device, False)
        moved = off.offload()
    off.attach()
    log.info(
        "glimmer_q4 vision offload: %d blocks (%d left on GPU), %.0f MiB moved to host "
        "RAM (%s), GPU staging buffer %.1f MiB",
        len(blocks),
        len(skipped),
        moved / 2**20,
        "pinned" if off.pin else "pageable",
        off.staging.numel() / 2**20,
    )
    return off


# ---- vLLM glue ----------------------------------------------------------------
def _unsupported(runner) -> str | None:
    mc, cc = runner.model_config, runner.compilation_config
    if getattr(mc, "enable_sleep_mode", False) or getattr(mc, "enable_cumem_allocator", False):
        return "sleep mode / cumem allocator keep weights in a memory pool"
    if "STOCK" in str(getattr(cc, "mode", "")):
        return "stock torch.compile of the whole model"
    ms = getattr(runner, "model_state", None)
    if getattr(ms, "supports_mm_inputs", False) and ms.encoder_runner.has_cudagraph():
        return "the encoder runs in a CUDA graph (cudagraph_mm_encoder)"
    return None


def _patch_runner(mod) -> None:
    from .tree import wrap_method

    cls = mod.GPUModelRunner

    def load_model(orig):
        def load(self, *args, **kwargs):
            out = orig(self, *args, **kwargs)
            if getattr(self, "_glimmer_vision_offload", None) is None:
                reason = _unsupported(self)
                if reason is not None:
                    if find_blocks(self.model):
                        log.warning("glimmer_q4 vision offload disabled: %s", reason)
                else:
                    self._glimmer_vision_offload = apply(self.model, self.device)
            return out

        return load

    def reload_weights(orig):
        def reload(self, *args, **kwargs):
            off = getattr(self, "_glimmer_vision_offload", None)
            if off is None:
                return orig(self, *args, **kwargs)
            off.restore()  # the loader must see real GPU weights
            try:
                return orig(self, *args, **kwargs)
            finally:
                off.offload()

        return reload

    wrap_method(cls, "load_model", load_model, tag="vision")
    wrap_method(cls, "reload_weights", reload_weights, tag="vision")


def install() -> None:
    from .tree import on_import

    on_import(_RUNNER, _patch_runner)
