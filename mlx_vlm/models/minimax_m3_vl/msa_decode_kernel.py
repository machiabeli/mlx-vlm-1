"""MSA block-skip flash-decode Metal kernel (the long-context fix).

Replaces the gather(full-KV) + SDPA in MiniMaxAttention._sparse_decode_attention's
fast path with a fused kernel that reads ONLY the selected blocks' K/V directly
from the cache by block index — O(topk * block_size) bandwidth instead of O(T).

Decode-only contract (B=1, L=1, single query token at position total_len-1):
  q[1, H, 1, D], keys/values[1, K, T, D], sel[1, index_heads, 1, topk] (int32 block ids).
At decode the only "future" tokens are the selected-block padding rows (row >= T),
so causal masking collapses to the validity check `row < T` — matching the fast path.

v0  (this file, default): one threadgroup per query head; SIMD-reduced dot over D,
    online softmax over the <= topk*block_size selected tokens. Thread-per-dim
    accumulation of P @ V. Correctness + parity first.
v1  (METAL_KERNEL_V1=1): threadgroup-staged K/V tiles + simdgroup_matrix MMA.

Both paths produce identical math; pick via msa_blockskip_flash_decode(..., version=).
"""

import os

import mlx.core as mx

# ---------------------------------------------------------------------------
# v0 kernel: one threadgroup per (query head). D threads (=head_dim, 128).
# Each thread owns one output dim. Online softmax; dot reduced across the
# threadgroup via shared memory.
# ---------------------------------------------------------------------------
_V0_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

# Body of mx.fast.metal_kernel: signature is auto-generated from input/output
# names. Inputs (in order): q, keys, values, sel, shape_params.
#   q       : const device float*  [1, H, 1, D]   (row-contiguous)
#   keys    : const device float*  [1, K, T, D]
#   values  : const device float*  [1, K, T, D]
#   sel     : const device int*    [1, index_heads, 1, topk]
#   iparams : const device int*    [H, K, D, T, topk, index_heads, block_size]
#   fparams : const device float*  [scale]
# Output:
#   out     : device float*        [1, H, 1, D]
#
# Grid = (D, H, 1); threadgroup = (D, 1, 1). One threadgroup per head h=tgid.y.
# thread d = tpitg.x in [0, D).
_V0_SOURCE = """
    const int H           = iparams[0];
    const int K           = iparams[1];
    const int D           = iparams[2];
    const int T           = iparams[3];
    const int topk        = iparams[4];
    const int index_heads = iparams[5];
    const int block_size  = iparams[6];
    const float scale     = fparams[0];

    const uint h = threadgroup_position_in_grid.y;     // query head
    const uint d = thread_position_in_threadgroup.x;   // output dim this thread owns
    if (h >= (uint)H || d >= (uint)D) return;

    const int repeat = H / K;
    const int kv = (int)h / repeat;   // GQA: which kv head feeds this q head
    // index-head selection set shared by this kv head (index_heads==1 -> set 0)
    const int sel_head = (index_heads == 1) ? 0 : kv;

    // base offsets into this head's q row and this kv head's K/V planes. Index the
    // MLX-declared input pointers directly (no re-typed device alias) so the kernel
    // is agnostic to the address space MLX assigns each buffer (small inputs may
    // land in `constant`, large ones in `device`).
    const uint q_off = (uint)h * (uint)D;
    const uint kv_off = (uint)kv * (uint)T * (uint)D;
    const uint sel_off = (uint)sel_head * (uint)topk;

    // shared scratch for the per-token dot reduction
    threadgroup float red[1024];      // D <= 1024

    float m = -INFINITY;              // running max (online softmax)
    float l = 0.0f;                   // running denom
    float acc = 0.0f;                 // running output for dim d (numerator)

    const float qd = q[q_off + d];    // this thread's q component

    for (int bi = 0; bi < topk; ++bi) {
        const int blk = sel[sel_off + bi];
        const int row0 = blk * block_size;
        for (int t = 0; t < block_size; ++t) {
            const int row = row0 + t;
            if (row >= T) continue;   // validity == causal at decode

            // dot(q, k_row) over D, reduced across the D threads
            float partial = qd * keys[kv_off + (uint)row * (uint)D + d];
            // tree reduction in threadgroup memory (handles non-power-of-2 D:
            // start stride at the next pow2 >= D and guard d+off < D).
            red[d] = partial;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint off = 1;
            while (off < (uint)D) off <<= 1;
            for (off >>= 1; off > 0; off >>= 1) {
                if (d < off && d + off < (uint)D) red[d] += red[d + off];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float score = red[0] * scale;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // online softmax update (every thread runs the scalar update)
            const float m_new = max(m, score);
            const float corr = exp(m - m_new);
            const float p = exp(score - m_new);
            l = l * corr + p;
            acc = acc * corr + p * values[kv_off + (uint)row * (uint)D + d];
            m = m_new;
        }
    }

    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    out[q_off + d] = acc * inv;
"""

_v0_kernel = None


def _get_v0_kernel():
    global _v0_kernel
    if _v0_kernel is None:
        _v0_kernel = mx.fast.metal_kernel(
            name="msa_blockskip_flash_decode_v0",
            input_names=["q", "keys", "values", "sel", "iparams", "fparams"],
            output_names=["out"],
            header=_V0_HEADER,
            source=_V0_SOURCE,
            ensure_row_contiguous=True,
        )
    return _v0_kernel


def _run_v0(q, keys, values, sel, total_len, block_size, scale):
    B, H, L, D = q.shape
    _, K, T, _ = keys.shape
    index_heads = sel.shape[1]
    topk = sel.shape[-1]

    iparams = mx.array(
        [H, K, D, total_len, topk, index_heads, block_size], dtype=mx.int32
    )
    fparams = mx.array([scale], dtype=mx.float32)

    in_dtype = q.dtype
    # The kernel computes in fp32 internally; cast inputs to fp32 for the dot/accum
    # to match the SDPA reference (which accumulates in fp32). Output back to in_dtype.
    qf = q.astype(mx.float32)
    kf = keys.astype(mx.float32)
    vf = values.astype(mx.float32)
    sel_i = sel.reshape(1, index_heads, 1, topk).astype(mx.int32)

    kernel = _get_v0_kernel()
    (out,) = kernel(
        inputs=[qf, kf, vf, sel_i, iparams, fparams],
        output_shapes=[(1, H, 1, D)],
        output_dtypes=[mx.float32],
        grid=(D, H, 1),
        threadgroup=(D, 1, 1),
    )
    return out.astype(in_dtype)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def msa_blockskip_flash_decode(
    q,
    keys,
    values,
    sel,
    total_len,
    block_size=128,
    scale=None,
    version=None,
):
    """Fused block-skip flash-decode attention over selected KV blocks.

    q:      [1, H, 1, D]
    keys:   [1, K, T, D]
    values: [1, K, T, D]
    sel:    [1, index_heads, 1, topk] or [1, index_heads, topk]  int block ids
    total_len: int (T at this decode step)
    Returns out[1, H, 1, D] (same dtype as q).
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if version is None:
        version = "v1" if os.environ.get("MSA_KERNEL_V1") == "1" else "v0"

    if sel.ndim == 3:
        sel = sel[:, :, None, :]

    if version == "v1":
        from .msa_decode_kernel_v1 import run_v1

        return run_v1(q, keys, values, sel, total_len, block_size, scale)
    return _run_v0(q, keys, values, sel, total_len, block_size, scale)
