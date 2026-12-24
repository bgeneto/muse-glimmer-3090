# SPDX-License-Identifier: Apache-2.0
"""Probability-tree verification for vLLM's DFlash-2 speculator (v2 model runner).

The drafter proposes a tree of N = K + 1 nodes instead of a chain, the target
verifies all nodes in one forward pass (tree attention mask, RoPE position =
base + depth, KV slot = base + node index), samples every node with its normal
sampler, and walks from the root along its own samples.  The accepted path is
then compacted to consecutive KV slots, so the rest of vLLM sees an ordinary
chain.  Kernels: tree_kernels.py, attention: tree_attention.py.

Enabled by GLIMMER_Q4_TREE=1 (see __init__.register).  Everything is patched
from the plugin at class level, and only when the vLLM modules get imported (a
post-import hook): the API-server process never imports the worker code.

Env: GLIMMER_Q4_TREE_TAU (1.65), GLIMMER_Q4_TREE_TAU_SAMPLE (= TAU),
GLIMMER_Q4_TREE_CHAIN=1 (force chains, A/B tests), GLIMMER_Q4_TREE_DEBUG=1.
"""

import functools
import importlib.abc
import importlib.machinery
import logging
import os
import sys

log = logging.getLogger("vllm.glimmer_q4.tree")

_RUNNER = "vllm.v1.worker.gpu.model_runner"
_REJECTION = "vllm.v1.worker.gpu.spec_decode.rejection_sampler"
_DFLASH2 = "vllm.v1.worker.gpu.spec_decode.dflash2.speculator"

_patched: set[str] = set()
_warned: set[str] = set()


def _warn(msg: str) -> None:
    if msg not in _warned:
        _warned.add(msg)
        log.warning("glimmer_q4 tree verification disabled: %s", msg)


def _chain_only(sp) -> bool:
    """Requests whose sampling depends on the tokens before a node (or needs
    chain-ordered logits/logprobs) must get a plain chain."""
    if sp is None:
        return True
    return bool(
        sp.structured_outputs is not None
        or sp.logprobs is not None
        or sp.logprob_token_ids
        or sp.presence_penalty
        or sp.frequency_penalty
        or sp.repetition_penalty != 1.0
        or sp.bad_words
        or getattr(sp, "_bad_words_token_ids", None)
        or sp.thinking_token_budget is not None
        or sp.extra_args
        or sp.watermarking
        or sp.trace_decode_token_ids
    )


def _check_impl(impl) -> None:
    """tree_attention replaces exactly this configuration of FlashAttention."""
    assert type(impl).__name__ == "FlashAttentionImpl", type(impl).__name__
    attn_type = getattr(impl.attn_type, "value", impl.attn_type)
    assert attn_type == "decoder", attn_type
    assert impl.alibi_slopes is None and impl.sinks is None
    assert not impl.logits_soft_cap and impl.dcp_world_size == 1
    assert impl.kv_sharing_target_layer_name is None
    assert impl.kv_cache_dtype in ("auto", "bfloat16"), impl.kv_cache_dtype


class TreeState:
    """Static GPU buffers (addresses are baked into CUDA graphs) and per-step
    host state.  One per model runner; created once, tables rebuilt per KV init."""

    def __init__(self, runner, spec):
        import torch

        dev, R = runner.device, runner.max_num_reqs
        self.device, self.R = dev, R
        self.K = spec.num_speculative_steps
        self.N = N = self.K + 1
        i32 = {"dtype": torch.int32, "device": dev}
        n = torch.arange(N, **i32)
        chain_bits = torch.bitwise_left_shift(torch.full_like(n, 2), n) - 1

        def rows(t):  # [R, N], a chain in every row
            return t.expand(R, N).contiguous()

        # per request slot (written by the drafter, read by the verifier)
        self.parent, self.depth, self.bits = rows(n - 1), rows(n), rows(chain_bits)
        self.path, self.path_len = rows(n), torch.ones(R, **i32)
        self.chain_only = torch.zeros(R, **i32)
        # per batch row (read by the attention kernel, also inside CUDA graphs)
        self.row_bits, self.row_depth = rows(chain_bits), rows(n)
        self.row_len = torch.full((R,), N, **i32)
        self.no_drafts = torch.zeros(R, dtype=torch.bool, device=dev)

        self.tau = float(os.environ.get("GLIMMER_Q4_TREE_TAU", "1.65"))
        self.tau_sample = float(os.environ.get("GLIMMER_Q4_TREE_TAU_SAMPLE", self.tau))
        self.force_chain = os.environ.get("GLIMMER_Q4_TREE_CHAIN") == "1"
        self.debug = os.environ.get("GLIMMER_Q4_TREE_DEBUG") == "1"

        # per step (set by the prepare_attn hook, cleared by the propose hook)
        self.enabled = True
        self.step_tree = False
        self.has_drafts = self.no_drafts
        self.batch = None
        self.capturing = False  # inside GPUModelRunner.capture_model
        self.kv_groups: list = []  # one compact_kv launch per entry
        self.num_wrapped = 0
        self.num_table_layers = 0

    # ---- KV pointer tables / layer wrappers (every KV cache init) ----------
    def rebuild(self, runner, is_profiling: bool) -> None:
        import torch

        ctx = runner.compilation_config.static_forward_context
        cfg, tables = runner.kv_cache_config, runner.block_tables
        draft = runner.speculator.draft_attn_layer_names
        groups: dict = {}
        wrapped = 0
        for gid, group in enumerate(cfg.kv_cache_groups):
            slot_row = tables.slot_mappings[gid]
            assert slot_row.dtype == torch.int64 and slot_row.stride(0) == 1
            for name in group.layer_names:
                if name in draft:
                    continue
                layer = ctx[name]
                impl = layer.impl
                _check_impl(impl)
                kv = layer.kv_cache
                assert kv.dim() == 4 and kv.dtype == torch.bfloat16, name
                assert kv.stride(3) == 1 and kv.shape[3] == 2 * impl.head_size, name
                assert kv.shape[1] == impl.num_kv_heads, name
                assert kv.shape[2] == tables.block_sizes[gid], name
                key = (tuple(kv.stride()[:3]), kv.shape[1], kv.shape[3], kv.shape[2])
                ptrs = groups.setdefault(key, ([], []))
                ptrs[0].append(kv.data_ptr())
                ptrs[1].append(slot_row.data_ptr())
                if getattr(impl, "_glimmer_tree", None) is None:
                    self._wrap(impl)
                impl._glimmer_tree = True
                wrapped += 1
        dev = self.device
        self.kv_groups = [
            (
                torch.tensor(p[0], dtype=torch.uint64, device=dev),
                torch.tensor(p[1], dtype=torch.uint64, device=dev),
                key[0],
                key[1],
                key[2],
                key[3],
            )
            for key, p in groups.items()
        ]
        self.num_wrapped = wrapped
        self.num_table_layers = sum(len(p[0]) for p in groups.values())
        if self.debug and not is_profiling:
            log.info(
                "glimmer_q4 tree: %d target layers wrapped, %d layers in the KV "
                "pointer table (%d launch group(s)), N=%d, tau=%s (sampling %s)%s",
                self.num_wrapped,
                self.num_table_layers,
                len(self.kv_groups),
                self.N,
                self.tau,
                self.tau_sample,
                ", forced chains" if self.force_chain else "",
            )

    def _wrap(self, impl) -> None:
        """Route one target attention layer through tree_attention when the
        step has tree rows (or while a CUDA graph is captured)."""
        import torch

        from .tree_attention import tree_attention

        orig = impl.forward
        left = impl.sliding_window[0]
        window = left + 1 if left >= 0 else 0
        scale, head_size, N = impl.scale, impl.head_size, self.N
        st = self
        cache = [None, None, None]  # kv tensor, key view, value view
        capturing = torch.cuda.is_current_stream_capturing

        @functools.wraps(orig)
        def forward(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale=None,
            output_block_scale=None,
        ):
            if attn_metadata is None or not st.enabled or not (
                st.step_tree
                or (st.capturing and attn_metadata.max_query_len == N)
                or capturing()
            ):
                return orig(
                    layer,
                    query,
                    key,
                    value,
                    kv_cache,
                    attn_metadata,
                    output,
                    output_scale,
                    output_block_scale,
                )
            if kv_cache is not cache[0]:
                k, v = kv_cache.transpose(1, 2).split(head_size, dim=-1)
                cache[:] = (kv_cache, k, v)
            tree_attention(
                q=query,
                key_cache=cache[1],
                value_cache=cache[2],
                out=output,
                query_start_loc=attn_metadata.query_start_loc,
                seq_lens=attn_metadata.seq_lens,
                block_table=attn_metadata.block_table,
                max_query_len=attn_metadata.max_query_len,
                max_seq_len=attn_metadata.max_seq_len,
                scale=scale,
                sliding_window=window,
                row_bits=st.row_bits,
                row_depth=st.row_depth,
                row_len=st.row_len,
                num_tokens=attn_metadata.num_actual_tokens,
            )
            return output

        impl.forward = forward

    # ---- per-step hooks ------------------------------------------------------
    def stage(self, batch) -> None:
        """After GPUModelRunner.prepare_attn (slot mappings already use chain
        positions): stage the row masks and move positions to base + depth."""
        from vllm.utils.torch_utils import async_tensor_h2d

        from .tree_kernels import stage_batch

        n = batch.num_reqs
        counts = batch.num_draft_tokens_per_req
        has = None
        if counts is not None:
            has = counts[:n] > 0
            if batch.has_prefill:  # prefill rows (incl. prefill_runs_as_decode) stay causal
                has &= ~batch.is_prefilling_np[:n]
            if not has.any():
                has = None
        self.step_tree = has is not None
        self.has_drafts = (
            self.no_drafts
            if has is None
            else async_tensor_h2d(has, device=self.device)
        )
        self.batch = batch
        # Always staged: a FULL graph replays tree_attention for every batch.
        stage_batch(
            batch.idx_mapping,
            batch.query_start_loc,
            self.has_drafts,
            self.depth,
            self.bits,
            batch.positions,
            self.row_bits,
            self.row_depth,
            self.row_len,
            n,
            self.N,
        )

    def restore(self, batch) -> None:
        from .tree_kernels import restore_positions

        restore_positions(
            batch.query_start_loc, self.has_drafts, batch.positions, batch.num_reqs, self.N
        )

    def compact(self, batch, last_hidden, aux_hidden):
        """Before the drafter runs: move the accepted path's KV rows to
        consecutive slots (the drafter overwrites the slot mapping buffers) and
        permute the hidden-state taps the same way."""
        from .tree_kernels import compact_kv, path_permutation

        n = batch.num_reqs
        for kv_ptrs, slot_ptrs, strides, heads, content, block_size in self.kv_groups:
            compact_kv(
                kv_ptrs,
                slot_ptrs,
                batch.idx_mapping,
                batch.query_start_loc,
                self.has_drafts,
                self.path,
                self.path_len,
                strides,
                heads,
                content,
                block_size,
                n,
            )
        perm = path_permutation(
            batch.query_start_loc,
            self.has_drafts,
            batch.idx_mapping,
            self.path,
            self.path_len,
            batch.num_tokens,
            n,
        )
        if aux_hidden:
            return last_hidden, [h.index_select(0, perm) for h in aux_hidden]
        return last_hidden.index_select(0, perm), aux_hidden

    def set_chain_only(self, slot: int, sampling_params) -> None:
        self.chain_only[slot] = int(self.force_chain or _chain_only(sampling_params))


# ---- set-up (after every GPUModelRunner.initialize_kv_cache) --------------
def _unsupported(runner, spec) -> str | None:
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

    if not isinstance(spec, DFlash2Speculator):
        return "the speculator is not DFlash2"
    if _patched != {_RUNNER, _REJECTION, _DFLASH2}:
        return "not every vLLM hook point could be patched"
    if not 1 <= spec.num_speculative_steps <= 15:
        return "num_speculative_tokens must be in 1..15"
    if runner.decode_query_len != spec.num_speculative_steps + 1:
        return "unexpected decode query length"
    rs, sampler = runner.rejection_sampler, runner.sampler
    if rs is None or sampler is None:
        return "no rejection sampler"
    if (
        rs.use_block_verification
        or rs.synthetic_conditional_rates is not None
        or rs.fly_window_size
        or rs.watermark_key is not None
    ):
        return "non-default rejection_sample_method / watermarking"
    if sampler.return_sampling_mask or len(sampler.logits_processors) != 3:
        return "sampling masks or custom logits processors"
    if (
        spec.enable_adaptive_verification
        or runner.pcp_manager is not None
        or runner.dcp_size > 1
        or runner.use_pp
        or runner.batch_sharder is not None
    ):
        return "adaptive verification / context parallelism / PP / batch sharding"
    if getattr(runner.model_state, "rope_state", None) is not None:
        return "M-RoPE positions"
    return None


def _setup(runner, is_profiling: bool) -> None:
    spec = runner.speculator
    reason = _unsupported(runner, spec) if spec is not None else "no speculator"
    holders = [runner, spec, runner.rejection_sampler]
    if reason is None:
        try:
            st = runner._glimmer_tree or TreeState(runner, spec)
            st.enabled = True
            st.rebuild(runner, is_profiling)
        except Exception as e:  # unsupported layer / layout: stay on the stock path
            log.debug("glimmer_q4 tree set-up failed", exc_info=True)
            reason, st = f"{type(e).__name__}: {e}", None
    if reason is not None:
        _warn(reason)
        if runner._glimmer_tree is not None:
            runner._glimmer_tree.enabled = False  # wrapped layers fall back
        st = None
    for h in holders:
        if h is not None:
            h._glimmer_tree = st


def _prepare_scratch(runner) -> None:
    """Allocate tree_attention's split-K scratch before memory profiling."""
    from . import tree_attention as ta

    cfg = runner.model_config
    spec = runner.speculator
    heads = cfg.get_num_attention_heads(runner.parallel_config)
    max_tokens = (spec.num_speculative_steps + 1) * runner.max_num_reqs
    if max_tokens > ta._SCRATCH_TOKENS:
        ta.configure_scratch(max_tokens)
    ta.prepare(runner.device, heads, cfg.get_head_size())


# ---- patches --------------------------------------------------------------
def wrap_method(cls, name, make, tag="tree"):
    """cls.name = make(cls.name), once per tag (several glimmer_q4 modules may wrap
    the same method; functools.wraps copies the markers of the inner wrappers)."""
    orig = getattr(cls, name)
    marker = f"_glimmer_{tag}_wrapped"
    if getattr(orig, marker, False):
        return
    new = functools.wraps(orig)(make(orig))
    setattr(new, marker, True)
    setattr(cls, name, new)


def _patch_runner(mod) -> None:
    cls = mod.GPUModelRunner
    cls._glimmer_tree = None

    def init_kv(orig):
        def initialize_kv_cache(self, kv_cache_config, *args, **kwargs):
            out = orig(self, kv_cache_config, *args, **kwargs)
            _setup(self, bool(kwargs.get("is_profiling", args[0] if args else False)))
            return out

        return initialize_kv_cache

    def load_model(orig):
        def load(self, *args, **kwargs):
            out = orig(self, *args, **kwargs)
            try:
                from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
                    DFlash2Speculator,
                )

                if isinstance(self.speculator, DFlash2Speculator):
                    _prepare_scratch(self)
            except Exception:
                log.debug("glimmer_q4 tree scratch allocation failed", exc_info=True)
            return out

        return load

    def add_requests(orig):
        def add(self, scheduler_output):
            orig(self, scheduler_output)
            st = self._glimmer_tree
            if st is not None:
                index = self.req_states.req_id_to_index
                for r in scheduler_output.scheduled_new_reqs:
                    st.set_chain_only(index[r.req_id], r.sampling_params)

        return add

    def prepare_attn(orig):
        def prepare(self, input_batch):
            out = orig(self, input_batch)
            st = self._glimmer_tree
            if st is not None:
                st.stage(input_batch)
            return out

        return prepare

    def sample(orig):
        def run(self, hidden_states, input_batch, grammar_output):
            st = self._glimmer_tree
            if st is not None and st.step_tree and input_batch is st.batch:
                st.restore(input_batch)
            return orig(self, hidden_states, input_batch, grammar_output)

        return run

    def capture_model(orig):
        def capture(self, *args, **kwargs):
            st = self._glimmer_tree
            if st is None:
                return orig(self, *args, **kwargs)
            st.capturing = True
            try:
                return orig(self, *args, **kwargs)
            finally:
                st.capturing = False

        return capture

    for name, make in (
        ("initialize_kv_cache", init_kv),
        ("load_model", load_model),
        ("add_requests", add_requests),
        ("prepare_attn", prepare_attn),
        ("sample", sample),
        ("capture_model", capture_model),
    ):
        wrap_method(cls, name, make)
    _patched.add(_RUNNER)


def _patch_rejection(mod) -> None:
    cls = mod.RejectionSampler
    cls._glimmer_tree = None

    def verify(orig):
        def _verify(
            self,
            logits,
            draft_logits,
            draft_sampled,
            pos,
            cu_num_logits,
            idx_mapping,
            idx_mapping_np,
            expanded_idx_mapping,
            expanded_local_pos,
            seq_lens_upper_bound_np,
        ):
            st = self._glimmer_tree
            if st is None or not st.step_tree:
                return orig(
                    self,
                    logits,
                    draft_logits,
                    draft_sampled,
                    pos,
                    cu_num_logits,
                    idx_mapping,
                    idx_mapping_np,
                    expanded_idx_mapping,
                    expanded_local_pos,
                    seq_lens_upper_bound_np,
                )
            from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

            from .tree_kernels import tree_positions, tree_walk

            sampler = self.sampler
            # The target's own sample at every node, keyed like the plain
            # sampler: position of the node's input token (base + depth).  The
            # temperature is applied by apply_sampling_params, as for a plain step.
            pos = tree_positions(pos, expanded_idx_mapping, expanded_local_pos, st.depth)
            processed = sampler.apply_sampling_params(
                logits,
                expanded_idx_mapping,
                idx_mapping,
                idx_mapping_np,
                pos,
                draft_sampled,
                expanded_local_pos,
                seq_lens_upper_bound_np,
            )
            states = sampler.sampling_states
            node_samples = gumbel_sample(
                processed,
                expanded_idx_mapping,
                states.temperature.gpu,
                states.seeds.gpu,
                pos,
                apply_temperature=False,
                is_drafting=False,
                use_fp64=sampler.use_fp64_gumbel,
            )
            sampled, num_sampled = tree_walk(
                node_samples,
                draft_sampled,
                cu_num_logits,
                idx_mapping,
                st.parent,
                st.path,
                st.path_len,
                self.num_speculative_steps + 1,
            )
            if sampler.trace_replay_state is not None:
                sampler.trace_replay_state.apply_trace_to_verified(
                    sampled, num_sampled, draft_sampled, cu_num_logits, idx_mapping
                )
            return processed, sampled, num_sampled

        return _verify

    wrap_method(cls, "_verify", verify)
    _patched.add(_REJECTION)


def _patch_dflash2(mod) -> None:
    cls = mod.DFlash2Speculator
    cls._glimmer_tree = None

    from vllm.config.compilation import CUDAGraphMode

    def generate_draft(orig):
        def _generate_draft(
            self,
            num_reqs,
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
        ):
            st = self._glimmer_tree
            if st is None:
                return orig(
                    self,
                    num_reqs,
                    num_tokens_padded,
                    attn_metadata,
                    slot_mappings,
                    num_tokens_across_dp,
                    cudagraph_runtime_mode,
                )
            from .tree_kernels import build_tree

            model_output = self._run_model(
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )
            candidate_ids, scores = self._prepare_candidates(model_output, num_reqs)
            # Static buffers only: this runs inside a captured CUDA graph.
            build_tree(
                scores.contiguous(),
                candidate_ids.contiguous(),
                self.sample_idx_mapping,
                st.chain_only,
                self.temperature,
                self.draft_tokens,
                st.parent,
                st.depth,
                st.bits,
                self.num_speculative_steps,
                st.tau,
                st.tau_sample,
                num_reqs,
            )

        return _generate_draft

    def propose(orig):
        def run(
            self,
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            *args,
            **kwargs,
        ):
            st = self._glimmer_tree
            if st is not None:
                tree_step = st.step_tree and input_batch is st.batch
                st.step_tree = False  # the step is over after this call
                if tree_step and not kwargs.get("dummy_run"):
                    last_hidden_states, aux_hidden_states = st.compact(
                        input_batch, last_hidden_states, aux_hidden_states
                    )
            return orig(
                self,
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                *args,
                **kwargs,
            )

        return run

    wrap_method(cls, "_generate_draft", generate_draft)
    wrap_method(cls, "propose", propose)
    _patched.add(_DFLASH2)


# ---- post-import patching ------------------------------------------------
_hooks: dict[str, list] = {}


class _PostImport(importlib.abc.MetaPathFinder):
    """Runs the hooks registered for a module right after it finished importing,
    so nothing heavy is imported by the plugin itself (it also loads in the
    API-server process)."""

    def find_spec(self, name, path=None, target=None):
        hooks = _hooks.pop(name, None)
        if not hooks:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return None
        loader, exec_module = spec.loader, spec.loader.exec_module

        def run(module):
            exec_module(module)
            for hook in hooks:
                _apply(hook, module)

        loader.exec_module = run
        return spec


def _apply(hook, module) -> None:
    try:
        hook(module)
    except Exception as e:
        log.warning(
            "glimmer_q4: %s on %s failed (%s: %s)",
            getattr(hook, "__name__", hook),
            module.__name__,
            type(e).__name__,
            e,
        )


def on_import(name: str, hook) -> None:
    """Call hook(module) once `name` is imported (now, if it already is).
    Any number of modules can register for the same name."""
    if name in sys.modules:
        _apply(hook, sys.modules[name])
        return
    _hooks.setdefault(name, []).append(hook)
    if not any(isinstance(f, _PostImport) for f in sys.meta_path):
        sys.meta_path.insert(0, _PostImport())


def install() -> None:
    if getattr(install, "done", False):
        return
    install.done = True
    on_import(_RUNNER, _patch_runner)
    on_import(_REJECTION, _patch_rejection)
    on_import(_DFLASH2, _patch_dflash2)
