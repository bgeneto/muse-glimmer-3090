# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for probability-tree speculative verification (DFlash-2).

Pure functions, no knowledge of the vLLM runner.  Every launch is a raw kernel
launch: no host sync, no allocation except the tensors a function returns, so
all of them may run inside a captured CUDA graph.

A tree has N = K + 1 <= 16 nodes in topological order (parent index < child
index).  Node 0 is the root (the last sampled token).  Per request slot:
  parent[slot, n]  (root: -1)       depth[slot, n]  (root: 0)
  bits[slot, n]    bit i set iff node i is an ancestor of n or n itself.
A chain is parent = n - 1, depth = n, bits = (2 << n) - 1.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.buffer_utils import _load_ptr

_NEG_INF = float("-inf")


# --------------------------------------------------------------------------
# 1. build_tree
# --------------------------------------------------------------------------
@triton.jit
def _child_logp(
    scores_ptr,
    base,
    cc,
    parent_logp,
    inv_t,
    load_mask,
    C: tl.constexpr,
):
    """parent_logp + log_softmax(scores[base : base + C] / T), -inf if masked."""
    s = tl.load(
        scores_ptr + base + cc,
        mask=load_mask & (cc < C),
        other=float("-inf"),
    ).to(tl.float32)
    s = tl.where(s != s, float("-inf"), s)  # NaN -> invalid
    x = s * inv_t
    mx = tl.max(x, axis=0)
    mx = tl.where(mx == float("-inf"), 0.0, mx)
    lse = tl.log(tl.sum(tl.exp(x - mx), axis=0))
    lp = tl.where(x == float("-inf"), float("-inf"), x - mx - lse)
    return parent_logp + lp


@triton.jit
def _build_tree_kernel(
    scores_ptr,  # [R, K, C, C] f32
    candidate_ptr,  # [R, K, C] i64
    sample_idx_mapping_ptr,  # [R * K]
    chain_only_ptr,  # [max_num_reqs]
    temperature_ptr,  # [max_num_reqs]
    draft_tokens_ptr,  # [R, K] i64
    draft_stride,
    parent_ptr,  # [max_num_reqs, N] i32
    parent_stride,
    depth_ptr,
    depth_stride,
    bits_ptr,
    bits_stride,
    tau_greedy,
    tau_sample,
    K: tl.constexpr,
    C: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(sample_idx_mapping_ptr + row * K).to(tl.int64)
    if slot >= 0:
        temperature = tl.load(temperature_ptr + slot)
        tau = tl.where(temperature == 0.0, tau_greedy, tau_sample)
        inv_t = 1.0 / tau
        chain = tl.load(chain_only_ptr + slot) != 0

        rn = tl.arange(0, BLOCK_N)
        cc = tl.arange(0, BLOCK_C)
        rows2 = rn[:, None]
        cols2 = cc[None, :]
        flat_idx = rows2 * BLOCK_C + cols2
        big = BLOCK_N * BLOCK_C

        parent_v = tl.full([BLOCK_N], -1, tl.int32)
        depth_v = tl.zeros([BLOCK_N], tl.int32)
        bits_v = tl.where(rn == 0, 1, 0).to(tl.int32)

        # frontier[n, j]: logp of child j of node n; -inf = used / invalid.
        lp0 = _child_logp(scores_ptr, row * K * C * C, cc, 0.0, inv_t, True, C)
        frontier = tl.where(rows2 == 0, lp0[None, :], float("-inf"))

        for it in range(K):
            m = it + 1  # index of the node created in this iteration
            elig = tl.where(chain & (rows2 != it), float("-inf"), frontier)
            best = tl.max(tl.max(elig, axis=1), axis=0)
            pick = tl.min(
                tl.min(tl.where(elig == best, flat_idx, big), axis=1), axis=0
            )
            has = best > float("-inf")
            # Nothing eligible (all candidates invalid): hang a filler leaf
            # off the newest node so the node list stays a valid tree.
            pick = tl.where(has, pick, it * BLOCK_C).to(tl.int32)
            n = pick // BLOCK_C
            j = pick % BLOCK_C

            dn = tl.sum(tl.where(rn == n, depth_v, 0), axis=0)
            bn = tl.sum(tl.where(rn == n, bits_v, 0), axis=0)
            d = dn + 1
            token = tl.load(candidate_ptr + (row * K + dn) * C + j)
            tl.store(draft_tokens_ptr + row * draft_stride + it, token)

            is_m = rn == m
            parent_v = tl.where(is_m, n, parent_v)
            depth_v = tl.where(is_m, d, depth_v)
            bits_v = tl.where(is_m, bn | (1 << m), bits_v)

            frontier = tl.where((rows2 == n) & (cols2 == j), float("-inf"), frontier)
            node_logp = tl.where(has, best, float("-inf"))
            base = ((row * K + d) * C + j) * C
            child = _child_logp(scores_ptr, base, cc, node_logp, inv_t, d < K, C)
            frontier = tl.where(rows2 == m, child[None, :], frontier)

        out_mask = rn <= K
        tl.store(parent_ptr + slot * parent_stride + rn, parent_v, mask=out_mask)
        tl.store(depth_ptr + slot * depth_stride + rn, depth_v, mask=out_mask)
        tl.store(bits_ptr + slot * bits_stride + rn, bits_v, mask=out_mask)


def build_tree(
    scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    sample_idx_mapping: torch.Tensor,
    chain_only: torch.Tensor,
    temperature: torch.Tensor,
    draft_tokens: torch.Tensor,
    parent: torch.Tensor,
    depth: torch.Tensor,
    bits: torch.Tensor,
    num_steps: int,
    tau_greedy: float,
    tau_sample: float,
    num_reqs: int,
) -> None:
    """Best-first probability tree per row (see SPEC).  Writes in place."""
    K = int(num_steps)
    C = scores.shape[-1]
    assert 1 <= K <= 15 and C <= 16
    assert scores.dtype == torch.float32 and scores.is_contiguous()
    assert candidate_ids.is_contiguous() and candidate_ids.dtype == torch.int64
    assert parent.shape[1] >= K + 1 and depth.shape[1] >= K + 1
    assert bits.shape[1] >= K + 1
    assert parent.stride(1) == 1 and depth.stride(1) == 1 and bits.stride(1) == 1
    assert draft_tokens.stride(1) == 1
    if chain_only.dtype == torch.bool:
        chain_only = chain_only.view(torch.uint8)
    _build_tree_kernel[(num_reqs,)](
        scores,
        candidate_ids,
        sample_idx_mapping,
        chain_only,
        temperature,
        draft_tokens,
        draft_tokens.stride(0),
        parent,
        parent.stride(0),
        depth,
        depth.stride(0),
        bits,
        bits.stride(0),
        float(tau_greedy),
        float(tau_sample),
        K=K,
        C=C,
        BLOCK_N=16,
        BLOCK_C=triton.next_power_of_2(C),
        num_warps=1,
    )


# --------------------------------------------------------------------------
# 2. stage_batch / 3. restore_positions
# --------------------------------------------------------------------------
@triton.jit
def _stage_batch_kernel(
    idx_mapping_ptr,
    query_start_loc_ptr,
    has_drafts_ptr,
    depth_ptr,
    depth_stride,
    bits_ptr,
    bits_stride,
    positions_ptr,
    row_bits_ptr,
    row_bits_stride,
    row_depth_ptr,
    row_depth_stride,
    row_len_ptr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    qs = tl.load(query_start_loc_ptr + row)
    qe = tl.load(query_start_loc_ptr + row + 1)
    q = qe - qs
    if q > N:
        tl.store(row_len_ptr + row, 0)
    else:
        tl.store(row_len_ptr + row, q)
        n = tl.arange(0, BLOCK)
        nmask = n < N
        drafts = tl.load(has_drafts_ptr + row) != 0
        slot = tl.load(idx_mapping_ptr + row).to(tl.int64)
        use_tree = drafts & (slot >= 0)
        d = tl.load(depth_ptr + slot * depth_stride + n, mask=nmask & use_tree, other=0)
        b = tl.load(bits_ptr + slot * bits_stride + n, mask=nmask & use_tree, other=0)
        chain_bits = ((2 << n) - 1).to(tl.int32)
        d = tl.where(use_tree, d, n).to(tl.int32)
        b = tl.where(use_tree, b, chain_bits).to(tl.int32)
        tl.store(row_depth_ptr + row * row_depth_stride + n, d, mask=nmask)
        tl.store(row_bits_ptr + row * row_bits_stride + n, b, mask=nmask)
        if use_tree:
            pos0 = tl.load(positions_ptr + qs)
            tl.store(
                positions_ptr + qs + n,
                (pos0 + d).to(positions_ptr.dtype.element_ty),
                mask=n < q,
            )


def _as_flag(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8) if t.dtype == torch.bool else t


def stage_batch(
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    has_drafts: torch.Tensor,
    depth: torch.Tensor,
    bits: torch.Tensor,
    positions: torch.Tensor,
    row_bits: torch.Tensor,
    row_depth: torch.Tensor,
    row_len: torch.Tensor,
    num_reqs: int,
    N: int,
) -> None:
    """Fill the per-batch-row tree state (row_bits/row_depth/row_len) in place
    and add the tree depth to positions of rows with drafts."""
    assert N <= 16
    assert row_bits.stride(1) == 1 and row_depth.stride(1) == 1
    assert depth.stride(1) == 1 and bits.stride(1) == 1
    _stage_batch_kernel[(num_reqs,)](
        idx_mapping,
        query_start_loc,
        _as_flag(has_drafts),
        depth,
        depth.stride(0),
        bits,
        bits.stride(0),
        positions,
        row_bits,
        row_bits.stride(0),
        row_depth,
        row_depth.stride(0),
        row_len,
        N=N,
        BLOCK=16,
        num_warps=1,
    )


@triton.jit
def _restore_positions_kernel(
    query_start_loc_ptr,
    has_drafts_ptr,
    positions_ptr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if tl.load(has_drafts_ptr + row) != 0:
        qs = tl.load(query_start_loc_ptr + row)
        q = tl.load(query_start_loc_ptr + row + 1) - qs
        n = tl.arange(0, BLOCK)
        pos0 = tl.load(positions_ptr + qs)
        tl.store(
            positions_ptr + qs + n,
            (pos0 + n).to(positions_ptr.dtype.element_ty),
            mask=(n < q) & (n < N),
        )


def restore_positions(
    query_start_loc: torch.Tensor,
    has_drafts: torch.Tensor,
    positions: torch.Tensor,
    num_reqs: int,
    N: int,
) -> None:
    """positions[qs + n] = positions[qs] + n for rows with drafts."""
    assert N <= 16
    _restore_positions_kernel[(num_reqs,)](
        query_start_loc,
        _as_flag(has_drafts),
        positions,
        N=N,
        BLOCK=16,
        num_warps=1,
    )


# --------------------------------------------------------------------------
# 4. tree_positions
# --------------------------------------------------------------------------
@triton.jit
def _tree_positions_kernel(
    out_ptr,
    pos_ptr,
    idx_ptr,
    local_ptr,
    depth_ptr,
    depth_stride,
    num_logits,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < num_logits
    pos = tl.load(pos_ptr + i, mask=mask, other=0)
    local = tl.load(local_ptr + i, mask=mask, other=0).to(tl.int64)
    slot = tl.load(idx_ptr + i, mask=mask, other=0).to(tl.int64)
    use = mask & (local > 0) & (local < N) & (slot >= 0)
    d = tl.load(depth_ptr + slot * depth_stride + local, mask=use, other=0)
    # Outside the tree (local == 0 or >= N) the position is left unchanged.
    delta = tl.where(use, d.to(tl.int64), local)
    tl.store(
        out_ptr + i,
        (pos.to(tl.int64) - local + delta).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def tree_positions(
    pos: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    depth: torch.Tensor,
) -> torch.Tensor:
    """pos - local + depth[slot, local]  (new tensor, dtype of pos)."""
    assert depth.stride(1) == 1
    num_logits = pos.shape[0]
    out = torch.empty_like(pos)
    if num_logits == 0:
        return out
    BLOCK = 128
    _tree_positions_kernel[(triton.cdiv(num_logits, BLOCK),)](
        out,
        pos,
        expanded_idx_mapping,
        expanded_local_pos,
        depth,
        depth.stride(0),
        num_logits,
        N=depth.shape[1],
        BLOCK=BLOCK,
        num_warps=1,
    )
    return out


# --------------------------------------------------------------------------
# 5. tree_walk
# --------------------------------------------------------------------------
@triton.jit
def _tree_walk_kernel(
    node_samples_ptr,
    draft_sampled_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    parent_ptr,
    parent_stride,
    path_ptr,
    path_stride,
    path_len_ptr,
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    limit,  # min(max_sampled, N)
):
    r = tl.program_id(0)
    start = tl.load(cu_num_logits_ptr + r)
    end = tl.load(cu_num_logits_ptr + r + 1)
    L = tl.minimum(end - start, limit)
    slot = tl.load(idx_mapping_ptr + r).to(tl.int64)
    valid = slot >= 0

    t = tl.load(node_samples_ptr + start).to(tl.int64)
    tl.store(sampled_ptr + r * sampled_stride, t, mask=L > 0)
    tl.store(path_ptr + slot * path_stride, 0, mask=valid & (L > 0))
    cur = start * 0
    cnt = start * 0 + 1
    for n in range(1, L):
        p = tl.load(parent_ptr + slot * parent_stride + n, mask=valid, other=-1)
        tok = tl.load(draft_sampled_ptr + start + n).to(tl.int64)
        s = tl.load(node_samples_ptr + start + n).to(tl.int64)
        ok = (p == cur) & (tok == t)
        tl.store(sampled_ptr + r * sampled_stride + cnt, s, mask=ok)
        tl.store(path_ptr + slot * path_stride + cnt, n, mask=ok & valid)
        t = tl.where(ok, s, t)
        cur = tl.where(ok, n, cur)
        cnt = cnt + ok.to(tl.int32)
    cnt = tl.where(L > 0, cnt, 0)
    tl.store(num_sampled_ptr + r, cnt)
    tl.store(path_len_ptr + slot, cnt, mask=valid)


def tree_walk(
    node_samples: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    parent: torch.Tensor,
    path: torch.Tensor,
    path_len: torch.Tensor,
    max_sampled: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Walk the tree from the root along the target's own samples.

    Returns (sampled int64 [num_reqs, max_sampled], num_sampled int32
    [num_reqs]); columns >= num_sampled are uninitialised, as in vLLM's
    rejection_sample.  Also writes path / path_len (by slot).
    """
    num_reqs = cu_num_logits.shape[0] - 1
    assert parent.stride(1) == 1 and path.stride(1) == 1
    sampled = draft_sampled.new_empty(num_reqs, max_sampled, dtype=torch.int64)
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
    _tree_walk_kernel[(num_reqs,)](
        node_samples,
        draft_sampled,
        cu_num_logits,
        idx_mapping,
        parent,
        parent.stride(0),
        path,
        path.stride(0),
        path_len,
        sampled,
        sampled.stride(0),
        num_sampled,
        min(int(max_sampled), path.shape[1], parent.shape[1]),
        num_warps=1,
    )
    return sampled, num_sampled


# --------------------------------------------------------------------------
# 6. compact_kv
# --------------------------------------------------------------------------
@triton.jit
def _compact_kv_kernel(
    kv_ptrs,  # [num_layers] u64 -> KV tensors
    slot_row_ptrs,  # [num_layers] u64 -> i64 slot mapping rows
    idx_mapping_ptr,
    query_start_loc_ptr,
    has_drafts_ptr,
    path_ptr,
    path_stride,
    path_len_ptr,
    stride_block,
    stride_head,
    stride_pos,
    num_kv_heads,
    content,
    block_size,
    BLOCK_H: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    layer = tl.program_id(0)
    req = tl.program_id(1)
    if tl.load(has_drafts_ptr + req) != 0:
        slot = tl.load(idx_mapping_ptr + req).to(tl.int64)
        plen = tl.load(path_len_ptr + slot)
        qs = tl.load(query_start_loc_ptr + req)
        # int16: a bit-exact move for bf16 / fp16 alike.
        kv = _load_ptr(kv_ptrs + layer, tl.int16)
        slot_row = _load_ptr(slot_row_ptrs + layer, tl.int64)
        h = tl.arange(0, BLOCK_H)[:, None]
        e = tl.arange(0, BLOCK_E)[None, :]
        tile = (h < num_kv_heads) & (e < content)
        head_off = h.to(tl.int64) * stride_head + e
        for j in range(1, plen):
            n = tl.load(path_ptr + slot * path_stride + j)
            if n != j:
                src = tl.load(slot_row + qs + n)
                dst = tl.load(slot_row + qs + j)
                ok = (src >= 0) & (dst >= 0)
                src_off = (src // block_size) * stride_block + (
                    src % block_size
                ) * stride_pos
                dst_off = (dst // block_size) * stride_block + (
                    dst % block_size
                ) * stride_pos
                vals = tl.load(kv + src_off + head_off, mask=tile & ok, other=0)
                tl.store(kv + dst_off + head_off, vals, mask=tile & ok)


def compact_kv(
    kv_ptrs: torch.Tensor,
    slot_row_ptrs: torch.Tensor,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    has_drafts: torch.Tensor,
    path: torch.Tensor,
    path_len: torch.Tensor,
    kv_strides,
    num_kv_heads: int,
    content: int,
    block_size: int,
    num_reqs: int,
) -> None:
    """Move the KV rows of each accepted path to consecutive slots, all layers
    in one launch.

    kv_strides: (stride_block, stride_head, stride_pos) in elements of the
    logical [num_blocks, num_kv_heads, block_size, content] view (content =
    2 * head_size, contiguous); a 4-tuple (as from .stride()) is accepted too.
    kv_ptrs / slot_row_ptrs: uint64 pointer tables, one entry per layer.
    """
    num_layers = kv_ptrs.shape[0]
    assert slot_row_ptrs.shape[0] == num_layers
    assert path.stride(1) == 1
    sb, sh, sp = (int(s) for s in tuple(kv_strides)[:3])
    _compact_kv_kernel[(num_layers, num_reqs)](
        kv_ptrs,
        slot_row_ptrs,
        idx_mapping,
        query_start_loc,
        _as_flag(has_drafts),
        path,
        path.stride(0),
        path_len,
        sb,
        sh,
        sp,
        num_kv_heads,
        content,
        block_size,
        BLOCK_H=triton.next_power_of_2(num_kv_heads),
        BLOCK_E=triton.next_power_of_2(content),
        num_warps=1,
    )


# --------------------------------------------------------------------------
# 7. path_permutation
# --------------------------------------------------------------------------
@triton.jit
def _path_permutation_kernel(
    perm_ptr,
    query_start_loc_ptr,
    has_drafts_ptr,
    idx_mapping_ptr,
    path_ptr,
    path_stride,
    path_len_ptr,
    num_tokens,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    if tl.load(has_drafts_ptr + req) != 0:
        slot = tl.load(idx_mapping_ptr + req).to(tl.int64)
        plen = tl.load(path_len_ptr + slot)
        qs = tl.load(query_start_loc_ptr + req).to(tl.int64)
        j = tl.arange(0, BLOCK)
        mask = (j < plen) & (qs + j < num_tokens)
        p = tl.load(path_ptr + slot * path_stride + j, mask=mask, other=0)
        tl.store(perm_ptr + qs + j, qs + p.to(tl.int64), mask=mask)


def path_permutation(
    query_start_loc: torch.Tensor,
    has_drafts: torch.Tensor,
    idx_mapping: torch.Tensor,
    path: torch.Tensor,
    path_len: torch.Tensor,
    num_tokens: int,
    num_reqs: int,
) -> torch.Tensor:
    """int64 [num_tokens]: identity except perm[qs + j] = qs + path[j]."""
    assert path.stride(1) == 1 and path.shape[1] <= 16
    perm = torch.arange(num_tokens, dtype=torch.int64, device=path.device)
    _path_permutation_kernel[(num_reqs,)](
        perm,
        query_start_loc,
        _as_flag(has_drafts),
        idx_mapping,
        path,
        path.stride(0),
        path_len,
        num_tokens,
        BLOCK=16,
        num_warps=1,
    )
    return perm
