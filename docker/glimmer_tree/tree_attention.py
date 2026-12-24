# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Derived from vllm/v1/attention/ops/triton_unified_attention.py (vLLM, Apache-2.0),
# whose authors are:
#  - Burkhard Ringlein <ngl@zurich.ibm.com>
#  - Jan van Lunteren <jvl@zurich.ibm.com>
#  - Chih-Chieh Yang <chih.chieh.yang@ibm.com>
#  - Thomas Parnell <tpa@zurich.ibm.com>
# Modified: stripped down to BF16 K/V, causal attention with an optional sliding
# window, and a per-row "tree" mask (speculative-decoding verification of a
# token tree). The tile-loop helpers are imported from vLLM unchanged.
"""Tree attention for speculative-decoding verification (vLLM, Triton).

A request in the batch is either

* a *tree row* (``row_len[req] > 0``): ``q_len = row_len[req]`` (<= 16) query tokens,
  node ``n`` of a token tree (topological order, root = node 0). The nodes were
  written to KV slots ``context_len + n``. Node ``n`` sees every key slot
  ``s < context_len`` (inside the sliding window, if any, measured from the
  position ``context_len + row_depth[req, n]``) and the tree slots
  ``context_len + i`` for which bit ``i`` of ``row_bits[req, n]`` is set
  (ancestors and itself), or
* a plain row (``row_len[req] == 0``): ordinary causal / sliding-window attention
  (e.g. a prefill chunk of the same batch).

Layout (as ``kv_cache.transpose(1, 2).split(head_size, -1)`` in the vLLM
backends): ``key_cache`` / ``value_cache`` are ``[num_blocks, block_size,
num_kv_heads, head_size]`` views of one ``[num_blocks, block_size, num_kv_heads,
2 * head_size]`` tensor, last dim contiguous. ``q`` / ``out``:
``[num_tokens, num_q_heads, head_size]``.

Launch forms (chosen from static shapes only, so a CUDA graph can be replayed
for every context length): the 2D form (one program per (q block, kv head
group)) and a K-split form (extra grid axis of ``segments`` programs that each
handle a slice of the key tiles, followed by a reduce kernel). The work of each
segment is computed at run time inside the kernel from ``seq_lens``. For sliding
layers the segments are laid over the window only.

Environment (read at first use, per layer kind):

``GLIMMER_TREE_SEGS_GLOBAL`` / ``GLIMMER_TREE_SEGS_SLIDING``
    segment count of the K-split form (0 or 1 = 2D form).
``GLIMMER_TREE_LAUNCH_GLOBAL`` / ``GLIMMER_TREE_LAUNCH_SLIDING``
    optional ``"BLOCK_M,TILE_SIZE,NUM_WARPS,NUM_STAGES,HEAD_SPLIT"`` (empty field =
    default), see ``DEFAULT_LAUNCH``.
``GLIMMER_TREE_SCRATCH_TOKENS``
    capacity of the split-form scratch buffers in tokens x 32 segments (default 64).
"""

from __future__ import annotations

import os

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.triton_attention_helpers import (
    cdiv_fn,
    find_seq_idx,
    resolve_seq_and_query_len,
    softmax_step,
)

__all__ = ["tree_attention", "configure_scratch", "DEFAULT_LAUNCH", "DEFAULT_SEGMENTS"]

# --------------------------------------------------------------------------
# Defaults (chosen with the micro-benchmark in tests/test_tree_attention.py --bench)
# --------------------------------------------------------------------------
# launch = (BLOCK_M, TILE_SIZE, NUM_WARPS, NUM_STAGES, HEAD_SPLIT)
#   BLOCK_M     rows of the Q tile = (query tokens) x (query heads of one group)
#   HEAD_SPLIT  the query heads of one KV head are split in this many groups,
#               each handled by its own program (16 heads per KV head in Muse Glimmer: 1, 2, 4, 8)
DEFAULT_LAUNCH = {
    "global": (32, 64, 4, 2, 8),
    "sliding": (32, 32, 4, 2, 8),
}
DEFAULT_SEGMENTS = {"global": 8, "sliding": 8}

_SCRATCH_SEGS_MAX = 32
_SCRATCH_TOKENS = int(os.environ.get("GLIMMER_TREE_SCRATCH_TOKENS", "64"))


# --------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------
@triton.jit
def _segment_layout(
    context_len,
    seq_len,
    NUM_SEGMENTS: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    TILE_SIZE: tl.constexpr,
):
    """Tile layout of the K-split form: (first tile, tiles per segment, active
    segments). Covers the whole sequence, or for sliding layers the tiles from
    the window of the oldest query (the root, position ``context_len``)."""
    if SLIDING_WINDOW > 0:
        base_tile = tl.maximum(context_len - SLIDING_WINDOW + 1, 0) // TILE_SIZE
    else:
        base_tile = 0
    num_tiles = cdiv_fn(seq_len, TILE_SIZE) - base_tile
    tiles_per_segment = cdiv_fn(num_tiles, NUM_SEGMENTS)
    num_active = cdiv_fn(num_tiles, tiles_per_segment)
    return base_tile, tiles_per_segment, num_active


@triton.jit
def _kernel_tree_attention(
    out_ptr,
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    query_start_ptr,
    row_bits_ptr,
    row_depth_ptr,
    row_len_ptr,
    segm_out_ptr,
    segm_max_ptr,
    segm_sum_ptr,
    scale,
    num_seqs,
    block_table_stride: tl.int64,
    q_stride_0: tl.int64,
    q_stride_1: tl.int64,
    out_stride_0: tl.int64,
    out_stride_1: tl.int64,
    row_bits_stride: tl.int64,
    row_depth_stride: tl.int64,
    k_stride_0: tl.int64,
    k_stride_1: tl.int64,
    k_stride_2: tl.int64,
    v_stride_0: tl.int64,
    v_stride_1: tl.int64,
    v_stride_2: tl.int64,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_QUERIES_PER_KV: tl.constexpr,
    HEAD_SPLIT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NUM_SEGMENTS: tl.constexpr,
    IS_3D: tl.constexpr,
):
    HEADS_PER_GROUP: tl.constexpr = NUM_QUERIES_PER_KV // HEAD_SPLIT

    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1) // HEAD_SPLIT
    head_group = tl.program_id(1) % HEAD_SPLIT
    segm_idx = tl.program_id(2) if IS_3D else 0

    (
        seq_idx,
        q_block_local_idx,
        q_start,
        q_len,
        seq_len,
    ) = resolve_seq_and_query_len(
        query_start_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q
    )
    if q_block_local_idx * BLOCK_Q >= q_len:
        return

    context_len = seq_len - q_len

    if IS_3D:
        segm_base_tile, tiles_per_segment, num_active = _segment_layout(
            context_len, seq_len, NUM_SEGMENTS, SLIDING_WINDOW, TILE_SIZE
        )
        if segm_idx >= num_active:
            return

    # ---- Q tile: (query token, query head) pairs, token-major --------------
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE)
    offs_t = tl.arange(0, TILE_SIZE)
    row_in_block = offs_m // HEADS_PER_GROUP
    query_pos = q_block_local_idx * BLOCK_Q + row_in_block
    query_head = (
        kv_head_idx * NUM_QUERIES_PER_KV
        + head_group * HEADS_PER_GROUP
        + offs_m % HEADS_PER_GROUP
    )
    # BLOCK_M need not be a multiple of HEADS_PER_GROUP: the tail rows are padding
    m_valid = (row_in_block < BLOCK_Q) & (query_pos < q_len)

    q_offset = (
        (q_start + query_pos)[:, None].to(tl.int64) * q_stride_0
        + query_head[:, None] * q_stride_1
        + offs_d[None, :]
    )
    Q = tl.load(q_ptr + q_offset, mask=m_valid[:, None], other=0.0)

    # ---- tree description of this request ----------------------------------
    tree_len = tl.load(row_len_ptr + seq_idx)
    is_tree = tree_len > 0
    node_mask = m_valid & (query_pos < tree_len)
    bits = tl.load(
        row_bits_ptr + seq_idx * row_bits_stride + query_pos, mask=node_mask, other=0
    )
    depth = tl.load(
        row_depth_ptr + seq_idx * row_depth_stride + query_pos, mask=node_mask, other=0
    )
    # position (relative to the first new token) the row is attending from
    q_rel_pos = tl.where(is_tree, depth, query_pos)
    q_abs_pos = context_len + q_rel_pos  # window anchor
    q_causal_pos = context_len + query_pos  # plain rows: causal limit

    # ---- tile loop bounds ----------------------------------------------------
    # Tree rows: every tree row may see any key below seq_len, and the oldest
    # window starts at the root (depth 0 = context_len) whatever the block's
    # first query is. Plain rows: the original bounds of the first / last query.
    qpos_lo = q_block_local_idx * BLOCK_Q
    qpos_hi = tl.minimum(qpos_lo + BLOCK_Q - 1, q_len - 1)
    max_seq_prefix_len = tl.where(is_tree, seq_len, context_len + qpos_hi + 1)
    q_lo_abs = tl.where(is_tree, context_len, context_len + qpos_lo)
    num_tiles = cdiv_fn(max_seq_prefix_len, TILE_SIZE)
    tile_start = 0
    if SLIDING_WINDOW > 0:
        tile_start = tl.maximum(q_lo_abs - SLIDING_WINDOW + 1, 0) // TILE_SIZE
    loop_lo = tile_start
    loop_hi = num_tiles
    if IS_3D:
        segm_lo = segm_base_tile + segm_idx * tiles_per_segment
        loop_lo = tl.maximum(segm_lo, tile_start)
        loop_hi = tl.minimum(segm_lo + tiles_per_segment, num_tiles)

    M = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_SIZE], dtype=tl.float32)

    block_table_offset = seq_idx * block_table_stride

    for j in range(loop_lo, loop_hi):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len

        physical_block_idx = tl.load(
            block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
        ).to(tl.int64)
        slot = seq_offset % BLOCK_SIZE

        # K : (HEAD_SIZE, TILE_SIZE)
        k_offset = (
            physical_block_idx[None, :] * k_stride_0
            + kv_head_idx * k_stride_2
            + offs_d[:, None]
            + slot[None, :] * k_stride_1
        )
        K = tl.load(k_cache_ptr + k_offset, mask=tile_mask[None, :], other=0.0)
        # V : (TILE_SIZE, HEAD_SIZE)
        v_offset = (
            physical_block_idx[:, None] * v_stride_0
            + kv_head_idx * v_stride_2
            + offs_d[None, :]
            + slot[:, None] * v_stride_1
        )
        V = tl.load(v_cache_ptr + v_offset, mask=tile_mask[:, None], other=0.0)

        # ---- visibility -------------------------------------------------------
        rel = seq_offset - context_len  # slot index inside the new tokens
        in_new = (rel >= 0) & (rel < 32)
        tree_vis = (
            (bits[:, None] >> tl.maximum(rel, 0)[None, :]) & 1
        ) != 0
        tree_vis = tree_vis & in_new[None, :]
        causal_vis = seq_offset[None, :] <= q_causal_pos[:, None]
        past = (seq_offset < context_len)[None, :]
        seq_mask = (past | tl.where(is_tree, tree_vis, causal_vis)) & tile_mask[None, :]
        if SLIDING_WINDOW > 0:
            seq_mask = seq_mask & (
                (q_abs_pos[:, None] - seq_offset[None, :]) < SLIDING_WINDOW
            )

        S = scale * tl.dot(Q, K)
        S = tl.where(m_valid[:, None] & seq_mask, S, float("-inf"))

        M, L, P, alpha = softmax_step(S, M, L)
        acc = acc * alpha[:, None]

        if SLIDING_WINDOW > 0:
            # keys before the window of the oldest query of the block can hold
            # anything (null blocks, stale data): zero V so 0 * garbage = 0
            sw_mask_v = (q_lo_abs - seq_offset[:, None]) < SLIDING_WINDOW
            V = tl.where(sw_mask_v, V, 0.0)
        acc += tl.dot(P.to(V.dtype), V)

    # ---- epilogue --------------------------------------------------------------
    if IS_3D:
        segm_row = (
            (q_start + query_pos).to(tl.int64) * NUM_QUERY_HEADS + query_head
        ) * NUM_SEGMENTS + segm_idx
        tl.store(
            segm_out_ptr + segm_row[:, None] * HEAD_SIZE + offs_d[None, :],
            acc,
            mask=m_valid[:, None],
        )
        tl.store(segm_max_ptr + segm_row, M, mask=m_valid)
        tl.store(segm_sum_ptr + segm_row, L, mask=m_valid)
    else:
        acc = acc / L[:, None]
        out_offset = (
            (q_start + query_pos)[:, None].to(tl.int64) * out_stride_0
            + query_head[:, None] * out_stride_1
            + offs_d[None, :]
        )
        tl.store(out_ptr + out_offset, acc, mask=m_valid[:, None])


@triton.jit
def _kernel_tree_reduce(
    out_ptr,
    segm_out_ptr,
    segm_max_ptr,
    segm_sum_ptr,
    seq_lens_ptr,
    query_start_ptr,
    num_seqs,
    out_stride_0: tl.int64,
    out_stride_1: tl.int64,
    NUM_QUERY_HEADS: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    NUM_SEGMENTS: tl.constexpr,
):
    token_idx = tl.program_id(0)
    head_idx = tl.program_id(1)

    # graph padding
    if token_idx >= tl.load(query_start_ptr + num_seqs):
        return
    seq_idx = find_seq_idx(query_start_ptr, token_idx, num_seqs, BLOCK_Q, False)
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    if seq_len <= 0:
        return
    q_len = tl.load(query_start_ptr + seq_idx + 1) - tl.load(query_start_ptr + seq_idx)
    _, _, num_active = _segment_layout(
        seq_len - q_len, seq_len, NUM_SEGMENTS, SLIDING_WINDOW, TILE_SIZE
    )

    offs_s = tl.arange(0, NUM_SEGMENTS)
    segm_mask = offs_s < num_active
    row = (token_idx.to(tl.int64) * NUM_QUERY_HEADS + head_idx) * NUM_SEGMENTS
    segm_max = tl.load(segm_max_ptr + row + offs_s, mask=segm_mask, other=float("-inf"))
    segm_sum = tl.load(segm_sum_ptr + row + offs_s, mask=segm_mask, other=0.0)
    # segments without any visible key keep M=-inf, L=1: they must not count
    valid = segm_mask & (segm_sum > 0) & (segm_max != float("-inf"))
    segm_max = tl.where(valid, segm_max, float("-inf"))
    overall_max = tl.max(segm_max)
    seg_scale = tl.where(valid, tl.exp(segm_max - overall_max), 0.0)
    overall_sum = tl.sum(segm_sum * seg_scale)

    offs_d = tl.arange(0, HEAD_SIZE)
    segm_out = tl.load(
        segm_out_ptr + (row + offs_s)[:, None] * HEAD_SIZE + offs_d[None, :],
        mask=segm_mask[:, None],
        other=0.0,
    )
    acc_sum = tl.sum(segm_out * seg_scale[:, None], axis=0)
    acc = tl.where(overall_sum == 0.0, 0.0, acc_sum / overall_sum)
    tl.store(out_ptr + token_idx * out_stride_0 + head_idx * out_stride_1 + offs_d, acc)


# --------------------------------------------------------------------------
# Host side
# --------------------------------------------------------------------------
_SCRATCH: dict = {}
_RETIRED: list = []  # replaced scratch buffers stay alive: captured graphs point at them
_ENV_CACHE: dict = {}


def _scratch_rows(tokens: int | None = None) -> int:
    return (tokens if tokens is not None else _SCRATCH_TOKENS) * _SCRATCH_SEGS_MAX


def configure_scratch(max_tokens: int) -> None:
    """Set the capacity (tokens x 32 segments) of the split-form scratch buffers.
    Takes effect for buffers allocated afterwards; existing ones are retired but
    kept alive (a captured CUDA graph may still point at them)."""
    global _SCRATCH_TOKENS
    _SCRATCH_TOKENS = int(max_tokens)
    for v in _SCRATCH.values():
        _RETIRED.append(v)
    _SCRATCH.clear()


def _get_scratch(device, num_heads: int, head_size: int):
    key = (device, num_heads, head_size, _scratch_rows())
    ent = _SCRATCH.get(key)
    if ent is None:
        rows = _scratch_rows() * num_heads
        ent = (
            torch.empty(rows * head_size, dtype=torch.float32, device=device),
            torch.empty(rows, dtype=torch.float32, device=device),
            torch.empty(rows, dtype=torch.float32, device=device),
        )
        _SCRATCH[key] = ent
    return ent


def prepare(device, num_q_heads: int = 32, head_size: int = 128) -> None:
    """Allocate the scratch buffers now (call before CUDA graph capture)."""
    _get_scratch(torch.device(device), num_q_heads, head_size)


def _env_defaults(kind: str):
    ent = _ENV_CACHE.get(kind)
    if ent is not None:
        return ent
    suffix = kind.upper()
    segs = os.environ.get(f"GLIMMER_TREE_SEGS_{suffix}")
    segs = DEFAULT_SEGMENTS[kind] if segs in (None, "") else int(segs)
    launch = list(DEFAULT_LAUNCH[kind])
    spec = os.environ.get(f"GLIMMER_TREE_LAUNCH_{suffix}")
    if spec:
        for i, f in enumerate(spec.split(",")[:5]):
            if f.strip():
                launch[i] = int(f)
    ent = (segs, tuple(launch))
    _ENV_CACHE[kind] = ent
    return ent


def _window(sliding_window) -> int:
    """Window length W (a query sees keys with distance < W), 0 = global.
    Accepts None / int W / vLLM's (left, right) tuple (W = left + 1, left < 0 = off)."""
    if sliding_window is None:
        return 0
    if isinstance(sliding_window, (tuple, list)):
        return sliding_window[0] + 1 if sliding_window[0] >= 0 else 0
    return int(sliding_window) if sliding_window > 0 else 0


def tree_attention(
    q,
    key_cache,
    value_cache,
    out,
    query_start_loc,
    seq_lens,
    block_table,
    max_query_len,
    max_seq_len,
    scale,
    sliding_window,
    row_bits,
    row_depth,
    row_len,
    num_tokens,
    *,
    segments=None,
    block_m=None,
    tile_size=None,
    num_warps=None,
    num_stages=None,
    head_split=None,
):
    """Attention over the paged KV cache with a per-request token-tree mask.

    q, out:            [>= num_tokens, num_q_heads, head_size] bf16
    key/value_cache:   [num_blocks, block_size, num_kv_heads, head_size] bf16 views
    query_start_loc:   [num_reqs + 1] int32;  seq_lens: [num_reqs] int32 (incl. new tokens)
    block_table:       [num_reqs, max_blocks] int32
    sliding_window:    None / 0 / -1 = global layer; int W > 0 = window of W keys
                       (distance < W); (left, right) tuple as in vLLM (W = left + 1)
    row_bits, row_depth: [>= num_reqs, N] int32;  row_len: [>= num_reqs] int32
                       (0 = plain causal request)
    num_tokens:        number of query tokens (static per launch / CUDA graph)
    max_query_len, max_seq_len: accepted for the call signature, unused (the launch
                       depends on static shapes only).
    Keyword-only overrides (default: env / DEFAULT_*): segments (0/1 = 2D form),
    block_m, tile_size, num_warps, num_stages, head_split.
    """
    window = _window(sliding_window)
    kind = "sliding" if window > 0 else "global"
    env_segs, env_launch = _env_defaults(kind)
    d_bm, d_tile, d_warps, d_stages, d_hs = env_launch
    segs = env_segs if segments is None else int(segments)
    BLOCK_M = d_bm if block_m is None else int(block_m)
    TILE = d_tile if tile_size is None else int(tile_size)
    warps = d_warps if num_warps is None else int(num_warps)
    stages = d_stages if num_stages is None else int(num_stages)
    hsplit = d_hs if head_split is None else int(head_split)

    num_q_heads = q.shape[1]
    head_size = q.shape[2]
    num_kv_heads = key_cache.shape[2]
    block_size = key_cache.shape[1]
    nq_per_kv = num_q_heads // num_kv_heads
    assert num_q_heads % num_kv_heads == 0 and nq_per_kv % hsplit == 0
    assert head_size & (head_size - 1) == 0, "head_size must be a power of two"
    assert key_cache.stride(3) == 1 and value_cache.stride(3) == 1
    assert q.stride(2) == 1 and out.stride(2) == 1
    assert TILE & (TILE - 1) == 0 and BLOCK_M & (BLOCK_M - 1) == 0

    heads_per_group = nq_per_kv // hsplit
    assert BLOCK_M >= heads_per_group, "BLOCK_M must hold the heads of one group"
    BLOCK_Q = BLOCK_M // heads_per_group
    num_seqs = seq_lens.shape[0]
    num_q_blocks = num_tokens // BLOCK_Q + num_seqs

    use_3d = segs >= 2
    if use_3d:
        assert segs & (segs - 1) == 0, "segments must be a power of two"
        # the scratch holds a fixed number of (token, segment) rows
        use_3d = num_tokens * segs <= _scratch_rows() and segs <= _SCRATCH_SEGS_MAX
    if use_3d:
        segm_out, segm_max, segm_sum = _get_scratch(q.device, num_q_heads, head_size)
    else:
        segs = 1
        segm_out = segm_max = segm_sum = out

    grid = (num_q_blocks, num_kv_heads * hsplit, segs if use_3d else 1)
    _kernel_tree_attention[grid](
        out,
        q,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        query_start_loc,
        row_bits,
        row_depth,
        row_len,
        segm_out,
        segm_max,
        segm_sum,
        scale,
        num_seqs,
        block_table.stride(0),
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        row_bits.stride(0),
        row_depth.stride(0),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        NUM_QUERY_HEADS=num_q_heads,
        NUM_QUERIES_PER_KV=nq_per_kv,
        HEAD_SPLIT=hsplit,
        BLOCK_SIZE=block_size,
        TILE_SIZE=TILE,
        HEAD_SIZE=head_size,
        SLIDING_WINDOW=window,
        BLOCK_Q=BLOCK_Q,
        BLOCK_M=BLOCK_M,
        NUM_SEGMENTS=segs,
        IS_3D=use_3d,
        num_warps=warps,
        num_stages=stages,
    )
    if use_3d:
        _kernel_tree_reduce[(num_tokens, num_q_heads)](
            out,
            segm_out,
            segm_max,
            segm_sum,
            seq_lens,
            query_start_loc,
            num_seqs,
            out.stride(0),
            out.stride(1),
            NUM_QUERY_HEADS=num_q_heads,
            TILE_SIZE=TILE,
            HEAD_SIZE=head_size,
            SLIDING_WINDOW=window,
            BLOCK_Q=BLOCK_Q,
            NUM_SEGMENTS=segs,
        )
    return out
