"""Bolt-3.4 Fused Triton Kernels (`bolt3.triton_bolt`).

1. `triton_gdn_step`: Single-pass fused SRAM kernel for `GatedDeltaNet.step_graph`
   (replaces 6 HBM passes over `rec_state` with 1 read + 1 write, CUDA-Graph safe).
2. `triton_bolt3_decode`: Single-pass online-softmax decode kernel (`Flash-Bolt`)
   streaming `[sink | ak_eff | loc_ring | cold]` with optional additive bias and
   boolean validity mask (works on all dense and hybrid Bolt-3 models).
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _gdn_step_kernel(
        S_ptr,
        Q_ptr,
        K_ptr,
        V_ptr,
        G_ptr,
        B_ptr,
        O_ptr,
        stride_sb,
        stride_sh,
        stride_sk,
        stride_sv,
        stride_qb,
        stride_qh,
        stride_vb,
        stride_vh,
        stride_gb,
        stride_gh,
        HK: tl.constexpr,
        HV: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)
        # Grid 0 spans B * NH
        offs_k = tl.arange(0, HK)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_v = offs_v < HV

        # Compute base pointers for this (b, h)
        # Layout: S is (B*NH, HK, HV) contiguous along (HK, HV) when reshaped by caller
        s_base = S_ptr + pid_bh * stride_sh
        q_base = Q_ptr + pid_bh * stride_qh
        k_base = K_ptr + pid_bh * stride_qh
        v_base = V_ptr + pid_bh * stride_vh
        o_base = O_ptr + pid_bh * stride_vh

        g_val = tl.load(G_ptr + pid_bh * stride_gh).to(tl.float32)
        b_val = tl.load(B_ptr + pid_bh * stride_gh).to(tl.float32)
        decay = tl.exp(g_val)

        q = tl.load(q_base + offs_k).to(tl.float32)
        k = tl.load(k_base + offs_k).to(tl.float32)
        v = tl.load(v_base + offs_v, mask=mask_v, other=0.0).to(tl.float32)

        s_ptrs = s_base + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv
        s_tile = tl.load(s_ptrs, mask=mask_v[None, :], other=0.0).to(tl.float32)

        # Single-pass fused update in registers:
        # 1) decay state
        s_tile = s_tile * decay
        # 2) kv_mem = sum_k(S[k, v] * k[k])
        kv_mem = tl.sum(s_tile * k[:, None], axis=0)
        # 3) delta = (v - kv_mem) * beta
        delta = (v - kv_mem) * b_val
        # 4) S += k[:, None] * delta[None, :]
        s_tile = s_tile + k[:, None] * delta[None, :]
        tl.store(s_ptrs, s_tile, mask=mask_v[None, :])
        # 5) out = sum_k(S[k, v] * q[k])
        out = tl.sum(s_tile * q[:, None], axis=0)
        tl.store(o_base + offs_v, out, mask=mask_v)

    @triton.jit
    def _bolt3_decode_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        M_ptr,
        B_ptr,
        O_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_vd,
        stride_mb,
        stride_ms,
        stride_bb,
        stride_bh,
        stride_bs,
        stride_ob,
        stride_oh,
        stride_od,
        H,
        HKV,
        G_REP: tl.constexpr,
        SEQ_LEN,
        SCALE,
        HAS_MASK: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HD: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_kv = pid_h // G_REP

        offs_d = tl.arange(0, HD)
        q = tl.load(Q_ptr + pid_b * stride_qb + pid_h * stride_qh + offs_d * stride_qd).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HD], dtype=tl.float32)

        k_head_ptr = K_ptr + pid_b * stride_kb + pid_kv * stride_kh
        v_head_ptr = V_ptr + pid_b * stride_vb + pid_kv * stride_vh
        m_row_ptr = M_ptr + pid_b * stride_mb
        b_head_ptr = B_ptr + pid_b * stride_bb + pid_kv * stride_bh

        for start_n in range(0, SEQ_LEN, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            in_bounds = offs_n < SEQ_LEN

            k_tile = tl.load(
                k_head_ptr + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd,
                mask=in_bounds[:, None],
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(k_tile * q[None, :], axis=1) * SCALE

            if HAS_BIAS:
                b_val = tl.load(b_head_ptr + offs_n * stride_bs, mask=in_bounds, other=0.0).to(tl.float32)
                qk = qk + b_val

            if HAS_MASK:
                m_val = tl.load(m_row_ptr + offs_n * stride_ms, mask=in_bounds, other=False)
                valid = in_bounds & (m_val != 0)
            else:
                valid = in_bounds
            qk = tl.where(valid, qk, -float("inf"))

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid, tl.exp(qk - m_new), 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            v_tile = tl.load(
                v_head_ptr + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd,
                mask=in_bounds[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new
            l_i = l_new

        out = acc / tl.maximum(l_i, 1e-12)
        tl.store(O_ptr + pid_b * stride_ob + pid_h * stride_oh + offs_d * stride_od, out.to(O_ptr.dtype.element_ty))


def triton_gdn_step(
    rec_state: torch.Tensor,
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    g_t: torch.Tensor,
    beta_t: torch.Tensor,
) -> torch.Tensor:
    """In-place fused Triton `GatedDeltaNet` single-token update (CUDA-Graph safe)."""
    b, nh, hk, hv = rec_state.shape
    if (
        not HAS_TRITON
        or rec_state.device.type != "cuda"
        or hk not in (64, 128, 256)
        or not rec_state.is_contiguous()
    ):
        rec_state.mul_(g_t.exp()[..., None, None])
        kv_mem = (rec_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t.unsqueeze(-1)
        rec_state.add_(k_t.unsqueeze(-1) * delta.unsqueeze(-2))
        return (rec_state * q_t.unsqueeze(-1)).sum(dim=-2)

    q_c = q_t.contiguous()
    k_c = k_t.contiguous()
    v_c = v_t.contiguous()
    g_c = g_t.contiguous()
    b_c = beta_t.contiguous()
    out = torch.empty((b, nh, hv), device=rec_state.device, dtype=torch.float32)

    s_flat = rec_state.view(b * nh, hk, hv)
    q_flat = q_c.view(b * nh, hk)
    k_flat = k_c.view(b * nh, hk)
    v_flat = v_c.view(b * nh, hv)
    g_flat = g_c.view(b * nh)
    b_flat = b_c.view(b * nh)
    o_flat = out.view(b * nh, hv)

    block_v = 32 if hv >= 32 else 16
    grid = (b * nh, triton.cdiv(hv, block_v))
    _gdn_step_kernel[grid](
        s_flat,
        q_flat,
        k_flat,
        v_flat,
        g_flat,
        b_flat,
        o_flat,
        0,
        s_flat.stride(0),
        s_flat.stride(1),
        s_flat.stride(2),
        0,
        q_flat.stride(0),
        0,
        v_flat.stride(0),
        0,
        g_flat.stride(0),
        HK=hk,
        HV=hv,
        BLOCK_V=block_v,
        num_warps=4,
    )
    return out


def triton_bolt3_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    mask: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-token (`T_q == 1`) Flash-Bolt online-softmax decode over `[B, HKV, S, HD]` buffers.

    Args:
        q: `(B, H, 1, HD)`
        k: `(B, HKV, S, HD)`
        v: `(B, HKV, S, HD)`
        mask: optional `(B, S)` boolean tensor
        bias: optional `(B, HKV, S)` float32 additive logit bias (e.g. `kappa * log(mass)`)
    Returns:
        `(B, H, 1, HD)` tensor in `v.dtype`.
    """
    b, h, t_q, hd = q.shape
    hkv, seq_len = k.shape[1], k.shape[2]
    g_rep = h // hkv
    if (
        not HAS_TRITON
        or q.device.type != "cuda"
        or t_q != 1
        or hd not in (64, 128, 256)
    ):
        # Reference fallback
        qg = q.view(b, hkv, g_rep, 1, hd).float()
        s = torch.matmul(qg, k.float().unsqueeze(2).transpose(-1, -2)) * scale
        if bias is not None:
            s = s + bias.view(b, hkv, 1, 1, seq_len).float()
        if mask is not None:
            s = s.masked_fill(~mask.view(b, 1, 1, 1, seq_len), float("-inf"))
        p = torch.softmax(s, dim=-1)
        y = torch.matmul(p.to(v.dtype), v.unsqueeze(2))
        return y.view(b, h, 1, hd)

    q2 = q.squeeze(2).contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    out = torch.empty((b, h, hd), device=q.device, dtype=v.dtype)

    has_mask = mask is not None
    m_c = mask.contiguous() if has_mask else torch.empty(1, device=q.device, dtype=torch.bool)
    has_bias = bias is not None
    b_c = bias.contiguous() if has_bias else torch.empty(1, device=q.device, dtype=torch.float32)

    grid = (b, h)
    _bolt3_decode_kernel[grid](
        q2,
        k_c,
        v_c,
        m_c,
        b_c,
        out,
        q2.stride(0),
        q2.stride(1),
        q2.stride(2),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        k_c.stride(3),
        v_c.stride(0),
        v_c.stride(1),
        v_c.stride(2),
        v_c.stride(3),
        m_c.stride(0) if has_mask else 0,
        m_c.stride(1) if has_mask else 0,
        b_c.stride(0) if has_bias else 0,
        b_c.stride(1) if has_bias else 0,
        b_c.stride(2) if has_bias else 0,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        h,
        hkv,
        G_REP=g_rep,
        SEQ_LEN=seq_len,
        SCALE=scale,
        HAS_MASK=has_mask,
        HAS_BIAS=has_bias,
        HD=hd,
        BLOCK_N=64,
        num_warps=4,
    )
    return out.unsqueeze(2)
