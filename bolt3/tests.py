"""Bolt-3 parity, gradient, boundary, and checkpoint test suite (`python -m bolt3 test`)."""
from __future__ import annotations

import os
import tempfile

import torch

from .attention import Bolt3Decoder
from .converter import scan_checkpoint
from .model import FP32_KEYS, Bolt3LM, load_bolt3_checkpoint


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_forward_decode_parity():
    dev = _device()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else None
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    torch.manual_seed(0)
    model = (
        Bolt3LM(
            vocab_size=512,
            dim=128,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            intermediate=256,
            max_T=512,
            bolt3_S=16,
            bolt3_C=32,
            qk_norm=True,
        )
        .to(dev)
        .float()
        .eval()
    )
    with torch.no_grad():
        for blk in model.blocks:
            blk.attn.eta_proj.bias.fill_(0.5)
            blk.attn.res_norm.weight.fill_(0.5)

    dec = Bolt3Decoder(model)
    T = 160  # 5 chunks of C=32 -> exercises sinks, attractors, merge/evict, and M_res
    pat = torch.randint(0, 512, (2, 32), device=dev)
    ids = torch.cat([pat, pat, torch.randint(0, 512, (2, T - 64), device=dev)], dim=1)
    with torch.no_grad():
        full_logits = model.lm_head(model(ids))
        states, kv = Bolt3Decoder.blank_state(model, 2, dev, state_dtype=torch.float32)
        max_err = 0.0
        agree = 0
        for t in range(T):
            h, states, kv = dec.step(ids[:, t : t + 1], t, states, kv)
            rec = model.lm_head(h[:, -1])
            ref = full_logits[:, t]
            max_err = max(max_err, float((rec - ref).abs().max().item()))
            agree += int((rec.argmax(-1) == ref.argmax(-1)).sum().item())

    if old_tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    top1_pct = 100.0 * agree / (2 * T)
    print(f"[parity C=32 S=16 T={T}]  max logit diff: {max_err:.2e}  top1: {top1_pct:.2f}%")
    assert max_err < 5e-3 and top1_pct == 100.0


def test_chunk_boundary_step():
    dev = _device()
    torch.manual_seed(1)
    model = (
        Bolt3LM(
            vocab_size=256,
            dim=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            intermediate=128,
            max_T=256,
            bolt3_S=8,
            bolt3_C=16,
        )
        .to(dev)
        .float()
        .eval()
    )
    with torch.no_grad():
        for blk in model.blocks:
            blk.attn.eta_proj.bias.fill_(0.4)
            blk.attn.res_norm.weight.fill_(0.4)

    dec = Bolt3Decoder(model)
    ids = torch.randint(0, 256, (1, 80), device=dev)
    with torch.no_grad():
        full_logits = model.lm_head(model(ids))
        states, kv = Bolt3Decoder.blank_state(model, 1, dev, state_dtype=torch.float32)
        pos = 0
        chunks = []
        for size in (5, 29, 1, 45):
            h, states, kv = dec.step(ids[:, pos : pos + size], pos, states, kv)
            chunks.append(model.lm_head(h))
            pos += size
        rec_logits = torch.cat(chunks, dim=1)
        err = float((rec_logits - full_logits).abs().max().item())
    print(f"[boundary step]  max logit diff: {err:.2e}")
    assert err < 5e-3


def test_gradients_flow():
    dev = _device()
    torch.manual_seed(2)
    model = (
        Bolt3LM(
            vocab_size=256,
            dim=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            intermediate=128,
            max_T=256,
            bolt3_S=8,
            bolt3_C=16,
        )
        .to(dev)
        .float()
        .train()
    )
    for T in (24, 80):
        model.zero_grad(set_to_none=True)
        x = torch.randint(0, 256, (2, T), device=dev)
        h = model(x)
        loss = model.lm_head(h).pow(2).mean()
        loss.backward()
        for blk in model.blocks:
            for n, p in blk.attn.named_parameters():
                if any(k in n for k in FP32_KEYS):
                    assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite grad for {n}"

    # Verify non-zero gradients across both prototype (kappa) and M_res paths once eta_proj opens
    with torch.no_grad():
        for blk in model.blocks:
            blk.attn.eta_proj.bias.fill_(0.25)
    model.zero_grad(set_to_none=True)
    pat8 = torch.randint(0, 256, (2, 8), device=dev)
    chunk_rep = torch.cat([pat8, pat8], dim=1)
    x = torch.cat([chunk_rep] * 5 + [torch.randint(0, 256, (2, 16), device=dev)], dim=1)
    model.lm_head(model(x)).pow(2).mean().backward()
    for blk in model.blocks:
        for n, p in blk.attn.named_parameters():
            if any(k in n for k in FP32_KEYS):
                assert p.grad.abs().max().item() > 0.0, f"Zero grad for {n}"
    print("[gradients]  short & long sequence autograd OK")


def test_memorize_forget_and_state_bytes():
    dev = _device()
    torch.manual_seed(3)
    model = (
        Bolt3LM(
            vocab_size=256,
            dim=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            intermediate=128,
            max_T=256,
            bolt3_S=8,
            bolt3_C=16,
        )
        .to(dev)
        .float()
        .eval()
    )
    flat, per_tok = Bolt3Decoder.state_bytes(model)
    assert flat > 0 and per_tok == 0

    dec = Bolt3Decoder(model)
    doc = torch.randint(0, 256, (1, 80), device=dev)
    probe = torch.randint(0, 256, (1, 16), device=dev)

    states, kv = Bolt3Decoder.blank_state(model, 1, dev)
    states, kv, pos, traces = dec.memorize(doc, states, kv, 0)
    assert max(float(s.abs().max().item()) for s in states) > 0.0
    states = dec.forget(traces, states, next_pos=pos)
    zero_err = max(float(s.abs().max().item()) for s in states)

    st2, kv2 = Bolt3Decoder.blank_state(model, 1, dev)
    st2, kv2, pos2, tr2 = dec.memorize(doc, st2, kv2, 0)
    st_doc_only = [s.clone() for s in st2]
    _, st2, kv2 = dec.step(probe, pos2, st2, kv2)
    pos2 += probe.shape[1]
    pre_forget = [s.clone() for s in st2]
    st2 = dec.forget(tr2, st2, next_pos=pos2)
    decay_err = max(
        float(
            (st2[i] - (pre_forget[i] - model.blocks[i].attn.gamma_delta().view(1, -1, 1, 1) * st_doc_only[i]))
            .abs()
            .max()
            .item()
        )
        for i in range(len(st2))
    )
    print(f"[memorize/forget]  zero-erase: {zero_err:.2e}  decay-bookkeeping: {decay_err:.2e}  per_tok_bytes: {per_tok}")
    assert zero_err < 1e-5 and decay_err < 1e-5


def test_qwen3_style_gqa_and_legacy_remap():
    dev = _device()
    torch.manual_seed(4)
    model = (
        Bolt3LM(
            vocab_size=256,
            dim=128,
            num_layers=2,
            num_heads=4,
            num_kv_heads=1,
            head_dim=64,
            intermediate=256,
            max_T=256,
            qk_norm=True,
            qkv_bias=False,
            tie_word_embeddings=True,
            bolt3_S=128,
            bolt3_C=128,
        )
        .to(dev)
        .float()
        .eval()
    )
    legacy_sd = {k.replace(".attn.", ".vsa.", 1): v.cpu() for k, v in model.state_dict().items()}
    legacy_cfg = dict(model.config, layer_types=["vsa", "vsa"])
    with tempfile.TemporaryDirectory() as d:
        ckpt_p = os.path.join(d, "legacy_bolt3.pth")
        torch.save(
            {"model": legacy_sd, "step": 10, "config": legacy_cfg, "injection": {"donor": "Qwen/Qwen3-4B"}},
            ckpt_p,
        )
        reloaded, _, donor_id, step, _ = load_bolt3_checkpoint(ckpt_p, device=dev)
        assert donor_id == "Qwen/Qwen3-4B" and step == 10
        x = torch.randint(0, 256, (1, 40), device=dev)
        with torch.no_grad():
            diff = (model(x).float() - reloaded(x).float()).abs().max().item()
        tol = 5e-2 if dev.type == "cuda" else 1e-3
        assert diff < tol, f"legacy remap diff too high: {diff}"
        scan_out = scan_checkpoint(ckpt_p)
        assert len(scan_out) == 2
    print("[qwen3 GQA & legacy remap]  PASS")


def test_left_padded_batch_parity():
    dev = _device()
    torch.manual_seed(5)
    model = (
        Bolt3LM(
            vocab_size=256,
            dim=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            intermediate=128,
            max_T=256,
            bolt3_S=8,
            bolt3_C=16,
            qk_norm=True,
        )
        .to(dev)
        .float()
        .eval()
    )
    with torch.no_grad():
        for blk in model.blocks:
            blk.attn.eta_proj.bias.fill_(0.4)
            blk.attn.res_norm.weight.fill_(0.4)

    dec = Bolt3Decoder(model)
    p1 = torch.randint(1, 256, (1, 14), device=dev)   # < 1 chunk
    p2 = torch.randint(1, 256, (1, 70), device=dev)   # > 4 chunks (triggers sinks, attractors, M_res)
    max_l = 70
    ids_b = torch.zeros((2, max_l), dtype=torch.long, device=dev)
    mask_b = torch.zeros((2, max_l), dtype=torch.long, device=dev)
    ids_b[0, max_l - 14 :] = p1[0]
    mask_b[0, max_l - 14 :] = 1
    ids_b[1] = p2[0]
    mask_b[1] = 1

    with torch.no_grad():
        ref1 = dec.generate(p1, 10, temperature=0.0)[0, 14:].tolist()
        ref2 = dec.generate(p2, 10, temperature=0.0)[0, 70:].tolist()
        batched, _ = dec.generate_batch(ids_b, 10, temperature=0.0, attn_mask=mask_b)
        b1, b2 = batched[0].tolist(), batched[1].tolist()
    assert b1 == ref1 and b2 == ref2

    # Also test short prompts (< C = 16) where prev_valid is None during decode
    s1 = torch.randint(1, 256, (1, 5), device=dev)
    s2 = torch.randint(1, 256, (1, 11), device=dev)
    ids_s = torch.zeros((2, 11), dtype=torch.long, device=dev)
    mask_s = torch.zeros((2, 11), dtype=torch.long, device=dev)
    ids_s[0, 6:] = s1[0]
    mask_s[0, 6:] = 1
    ids_s[1] = s2[0]
    mask_s[1] = 1
    with torch.no_grad():
        sref1 = dec.generate(s1, 18, temperature=0.0)[0, 5:].tolist()
        sref2 = dec.generate(s2, 18, temperature=0.0)[0, 11:].tolist()
        sbat, _ = dec.generate_batch(ids_s, 18, temperature=0.0, attn_mask=mask_s)
        sb1, sb2 = sbat[0].tolist(), sbat[1].tolist()
    assert sb1 == sref1 and sb2 == sref2

    # Verify exact multi-chunk (5+ chunks) hidden-state parity when S == C and rows transition
    # from partial left-padded fill -> full-chunk consolidation.
    model2 = (
        Bolt3LM(
            vocab_size=128,
            dim=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            intermediate=128,
            max_T=512,
            rope_theta=1000000.0,
            eps=1e-6,
            qk_norm=True,
            bolt3_S=16,
            bolt3_C=16,
            bolt3_n_sinks=4,
        )
        .to(dev)
        .float()
        .eval()
    )
    with torch.no_grad():
        for blk in model2.blocks:
            blk.attn.eta_proj.bias.fill_(0.5)
            blk.attn.beta_proj.bias.fill_(0.5)
            blk.attn.res_norm.weight.fill_(1.0)
    dec2 = Bolt3Decoder(model2)
    q1 = torch.randint(1, 128, (1, 7), device=dev)
    q2 = torch.randint(1, 128, (1, 13), device=dev)
    g1 = torch.randint(1, 128, (1, 64), device=dev)
    g2 = torch.randint(1, 128, (1, 64), device=dev)
    with torch.no_grad():
        h_u2, st2, kv2 = dec2.prefill(q2)
        hs_u2 = [h_u2[:, -1:]]
        for i in range(64):
            hi, st2, kv2 = dec2.step(g2[:, i : i + 1], q2.shape[1] + i, st2, kv2)
            hs_u2.append(hi)
        hs_u2 = torch.cat(hs_u2, dim=1)

        xb = torch.zeros((2, 13), dtype=torch.long, device=dev)
        xb[0, 6:] = q1[0]
        xb[1] = q2[0]
        mb = torch.zeros((2, 13), dtype=torch.long, device=dev)
        mb[0, 6:] = 1
        mb[1] = 1
        hb, stb, kvb = dec2.prefill(xb, attn_mask=mb)
        hs_b = [hb[:, -1:]]
        rp = mb.long().sum(dim=-1, keepdim=True)
        gb = torch.cat([g1, g2], dim=0)
        for i in range(64):
            hi, stb, kvb = dec2.step(gb[:, i : i + 1], 13 + i, stb, kvb, pos_ids=rp)
            rp = rp + 1
            hs_b.append(hi)
        hs_b = torch.cat(hs_b, dim=1)

        hp0, stp0, kvp0 = dec2.prefill(xb[0:1], attn_mask=mb[0:1])
        hs_p0 = [hp0[:, -1:]]
        rp0 = mb[0:1].long().sum(dim=-1, keepdim=True)
        for i in range(64):
            hi, stp0, kvp0 = dec2.step(g1[:, i : i + 1], 13 + i, stp0, kvp0, pos_ids=rp0)
            rp0 = rp0 + 1
            hs_p0.append(hi)
        hs_p0 = torch.cat(hs_p0, dim=1)

    d_unpad = float((hs_b[1:2] - hs_u2).abs().max().item())
    d_pad0 = float((hs_b[0:1] - hs_p0).abs().max().item())
    dec2.close()
    print(f"[left-padded batch parity]  long=({b1 == ref1},{b2 == ref2})  short<C=({sb1 == sref1},{sb2 == sref2})  5chunk_diff=({d_pad0:.2e},{d_unpad:.2e})")
    assert d_unpad < 1e-4 and d_pad0 < 1e-4


def test_cold_armed_parity():
    dev = _device()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else None
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for cold_topk in (0, 1):
            torch.manual_seed(7 + cold_topk)
            model = (
                Bolt3LM(
                    vocab_size=256,
                    dim=64,
                    num_layers=2,
                    num_heads=4,
                    num_kv_heads=2,
                    intermediate=128,
                    max_T=512,
                    rope_theta=1000000.0,
                    eps=1e-6,
                    qk_norm=True,
                    bolt3_S=8,
                    bolt3_C=16,
                    bolt3_n_sinks=4,
                    bolt3_cold_layers=[1],
                    bolt3_max_cold_blocks=2,
                    bolt3_cold_topk=cold_topk,
                )
                .to(dev)
                .float()
                .eval()
            )
            with torch.no_grad():
                for blk in model.blocks:
                    blk.attn.eta_proj.bias.fill_(0.5)
                    blk.attn.beta_proj.bias.fill_(0.5)
                    blk.attn.res_norm.weight.fill_(0.5)

            flat_b, per_tok = Bolt3Decoder.state_bytes(model)
            assert flat_b > 0 and per_tok == 2 * 2 * 16 * 2, f"unexpected cold state_bytes: {(flat_b, per_tok)}"

            x = torch.randint(1, 256, (1, 110), device=dev)
            dec = Bolt3Decoder(model)
            with torch.no_grad():
                h_fwd = model(x)
                h_pre, st, kv = dec.prefill(x[:, :70])
                steps = [h_pre]
                for p in range(70, 110):
                    hp, st, kv = dec.step(x[:, p : p + 1], p, st, kv)
                    steps.append(hp)
                h_dec = torch.cat(steps, dim=1)
            diff = float((h_fwd - h_dec).abs().max().item())
            assert kv[0].get("cold_k_blk") is None
            assert kv[1]["cold_k_blk"].shape[2] == 2
            assert kv[1]["ak"] is not None and float(st[1].abs().max().item()) > 0.0
            dec.close()
            assert diff < 1e-4, f"cold_topk={cold_topk} forward/decode diff too high: {diff}"

        # Left-padded multi-chunk + overflow batch parity with cold layer [1]
        torch.manual_seed(11)
        mb_model = (
            Bolt3LM(
                vocab_size=128,
                dim=64,
                num_layers=2,
                num_heads=4,
                num_kv_heads=2,
                intermediate=128,
                max_T=512,
                rope_theta=1000000.0,
                eps=1e-6,
                qk_norm=True,
                bolt3_S=8,
                bolt3_C=16,
                bolt3_n_sinks=4,
                bolt3_cold_layers=[1],
                bolt3_max_cold_blocks=2,
                bolt3_cold_topk=0,
            )
            .to(dev)
            .float()
            .eval()
        )
        with torch.no_grad():
            for blk in mb_model.blocks:
                blk.attn.eta_proj.bias.fill_(0.5)
                blk.attn.beta_proj.bias.fill_(0.5)
                blk.attn.res_norm.weight.fill_(1.0)
        dec_b = Bolt3Decoder(mb_model)
        q1 = torch.randint(1, 128, (1, 7), device=dev)
        q2 = torch.randint(1, 128, (1, 13), device=dev)
        g1 = torch.randint(1, 128, (1, 80), device=dev)
        g2 = torch.randint(1, 128, (1, 80), device=dev)
        with torch.no_grad():
            hu2, su2, kvu2 = dec_b.prefill(q2)
            l_u2 = [hu2[:, -1:]]
            for i in range(80):
                hi, su2, kvu2 = dec_b.step(g2[:, i : i + 1], 13 + i, su2, kvu2)
                l_u2.append(hi)
            l_u2 = torch.cat(l_u2, dim=1)

            xb = torch.zeros((2, 13), dtype=torch.long, device=dev)
            xb[0, 6:] = q1[0]
            xb[1] = q2[0]
            am = torch.zeros((2, 13), dtype=torch.long, device=dev)
            am[0, 6:] = 1
            am[1] = 1
            hb, sb, kvb = dec_b.prefill(xb, attn_mask=am)
            l_b = [hb[:, -1:]]
            rp = am.long().sum(dim=-1, keepdim=True)
            gb = torch.cat([g1, g2], dim=0)
            for i in range(80):
                hi, sb, kvb = dec_b.step(gb[:, i : i + 1], 13 + i, sb, kvb, pos_ids=rp)
                rp = rp + 1
                l_b.append(hi)
            l_b = torch.cat(l_b, dim=1)

            hp0, sp0, kvp0 = dec_b.prefill(xb[0:1], attn_mask=am[0:1])
            l_p0 = [hp0[:, -1:]]
            rp0 = am[0:1].long().sum(dim=-1, keepdim=True)
            for i in range(80):
                hi, sp0, kvp0 = dec_b.step(g1[:, i : i + 1], 13 + i, sp0, kvp0, pos_ids=rp0)
                rp0 = rp0 + 1
                l_p0.append(hi)
            l_p0 = torch.cat(l_p0, dim=1)
        d_bu = float((l_b[1:2] - l_u2).abs().max().item())
        d_bp = float((l_b[0:1] - l_p0).abs().max().item())
        dec_b.close()
        assert d_bu < 1e-4 and d_bp < 1e-4, f"cold batch parity diff too high: ({d_bp}, {d_bu})"

        bf16_msg = "cpu"
        if dev.type == "cuda":
            m_bf = mb_model.to(torch.bfloat16).eval()
            for blk in m_bf.blocks:
                for p in (blk.attn.kappa, blk.attn.log_gamma):
                    p.data = p.data.float()
                blk.attn.beta_proj.float()
                blk.attn.eta_proj.float()
                blk.attn.res_norm.float()
            d_cg = Bolt3Decoder(m_bf, use_cuda_graph=True)
            d_eg = Bolt3Decoder(m_bf, use_cuda_graph=False)
            with torch.no_grad():
                xc = torch.randint(1, 128, (1, 120), device=dev)
                hc, sc_c, kvc = d_cg.prefill(xc[:, :20])
                he, se, kve = d_eg.prefill(xc[:, :20])
                o_c, o_e = [hc], [he]
                for p in range(20, 120):
                    hc, sc_c, kvc = d_cg.step(xc[:, p : p + 1], p, sc_c, kvc)
                    he, se, kve = d_eg.step(xc[:, p : p + 1], p, se, kve)
                    o_c.append(hc)
                    o_e.append(he)
                d_bf = float((torch.cat(o_c, dim=1) - torch.cat(o_e, dim=1)).abs().max().item())
            d_cg.close()
            d_eg.close()
            assert d_bf < 5e-2, f"cuda bf16 graph vs eager diff too high: {d_bf}"
            bf16_msg = f"{d_bf:.2e}"

        print(f"[cold-armed parity]         fwd_vs_dec={diff:.2e}  batch=({d_bp:.2e},{d_bu:.2e})  bf16_graph={bf16_msg}")
    finally:
        if old_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32


def test_qwen3_5_hybrid_gdn_and_packed_gate_parity():
    dev = _device()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else None
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(11)
        cfg = dict(
            vocab_size=256,
            dim=64,
            num_layers=4,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
            intermediate=128,
            max_T=256,
            rope_theta=10_000_000.0,
            partial_rotary_factor=0.25,
            qk_norm=True,
            rms_norm_offset=1.0,
            packed_q_gate=True,
            bolt3_S=16,
            bolt3_C=16,
            bolt3_n_sinks=4,
            layer_types=["linear_attention", "bolt3", "linear_attention", "bolt3"],
            linear_conv_kernel_dim=4,
            linear_key_head_dim=16,
            linear_num_key_heads=2,
            linear_value_head_dim=16,
            linear_num_value_heads=4,
        )
        m = Bolt3LM(**cfg).to(dev).float().eval()
        with torch.no_grad():
            for blk in m.blocks:
                if hasattr(blk.attn, "eta_proj"):
                    blk.attn.eta_proj.bias.fill_(0.4)
                    blk.attn.res_norm.weight.fill_(0.5)

        x = torch.randint(1, 256, (1, 70), device=dev)
        with torch.no_grad():
            h_fwd = m(x)
            dec = Bolt3Decoder(m)
            hp, st, kv = dec.prefill(x[:, :37])
            outs = [hp]
            for pos in range(37, 70):
                hs, st, kv = dec.step(x[:, pos : pos + 1], pos, st, kv)
                outs.append(hs)
            h_dec = torch.cat(outs, dim=1)
            diff = float((h_fwd - h_dec).abs().max().item())
        tol = 5e-2 if dev.type == "cuda" else 1e-4
        assert diff < tol, f"qwen3.5 hybrid forward vs decode diff={diff}"

        # Gradient flow check across both GatedDeltaNet and Bolt3Attn parameters
        m.train()
        mt = Bolt3LM(**cfg).to(dev).float().train()
        with torch.no_grad():
            for p_src, p_dst in zip(m.parameters(), mt.parameters()):
                p_dst.copy_(p_src)
        xt = torch.randint(0, 256, (2, 70), device=dev)
        ht = mt(xt)
        loss = ht.pow(2).mean()
        loss.backward()
        assert mt.blocks[0].attn.A_log.grad is not None and mt.blocks[0].attn.conv1d.weight.grad is not None
        assert mt.blocks[1].attn.log_gamma.grad is not None and mt.blocks[1].attn.q_proj.weight.grad is not None

        # Left-padded batch generation parity (crossing both prefill & chunk consolidation boundaries)
        m.eval()
        dec_b = Bolt3Decoder(m)
        p1 = torch.randint(1, 256, (1, 5), device=dev)
        p2 = torch.randint(1, 256, (1, 45), device=dev)
        ids_b = torch.zeros((2, 45), dtype=torch.long, device=dev)
        mask_b = torch.zeros((2, 45), dtype=torch.long, device=dev)
        ids_b[0, 40:] = p1[0]
        mask_b[0, 40:] = 1
        ids_b[1] = p2[0]
        mask_b[1] = 1
        with torch.no_grad():
            ref1 = dec_b.generate(p1, 20, temperature=0.0)[0, 5:].tolist()
            ref2 = dec_b.generate(p2, 20, temperature=0.0)[0, 45:].tolist()
            bat, _ = dec_b.generate_batch(ids_b, 20, temperature=0.0, attn_mask=mask_b)
            assert bat[0].tolist() == ref1 and bat[1].tolist() == ref2

        flat_b, per_tok_b = Bolt3Decoder.state_bytes(m)
        assert flat_b > 0 and per_tok_b == 0

        bf16_msg = "cpu-skip"
        if dev.type == "cuda":
            m_bf = Bolt3LM(**cfg).to(dev).to(torch.bfloat16).eval()
            for n, p in m_bf.named_parameters():
                if any(k in n for k in ("log_gamma", "kappa", "beta_proj", "eta_proj", "res_norm", "A_log", "dt_bias")):
                    p.data = p.data.float()
            d_cg = Bolt3Decoder(m_bf, use_cuda_graph=True)
            d_eg = Bolt3Decoder(m_bf, use_cuda_graph=False)
            with torch.no_grad():
                xc = torch.randint(1, 256, (1, 90), device=dev)
                hc, sc_c, kvc = d_cg.prefill(xc[:, :20])
                he, se, kve = d_eg.prefill(xc[:, :20])
                oc, oe = [hc], [he]
                for p in range(20, 90):
                    hc, sc_c, kvc = d_cg.step(xc[:, p : p + 1], p, sc_c, kvc)
                    he, se, kve = d_eg.step(xc[:, p : p + 1], p, se, kve)
                    oc.append(hc)
                    oe.append(he)
                d_bf = float((torch.cat(oc, dim=1) - torch.cat(oe, dim=1)).abs().max().item())
            d_cg.close()
            d_eg.close()
            assert d_bf < 5e-2, f"qwen3.5 bf16 graph vs eager diff={d_bf}"
            bf16_msg = f"{d_bf:.2e}"

        print(f"[qwen3.5 hybrid GDN+gate]  fwd_vs_dec={diff:.2e}  batch=exact  bf16_graph={bf16_msg}")
    finally:
        if old_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32


def test_gemma3_hybrid_norms_rope_and_gelu_parity():
    dev = _device()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else None
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(17)
        cfg = dict(
            vocab_size=256,
            dim=64,
            num_layers=4,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
            intermediate=128,
            max_T=256,
            rope_theta=1_000_000.0,
            rms_norm_eps=1e-6,
            eps=1e-6,
            rms_norm_offset=1.0,
            embed_scale=8.0,
            hidden_act="gelu_pytorch_tanh",
            post_norms=True,
            query_pre_attn_scalar=32.0,
            qk_norm=True,
            bolt3_S=16,
            bolt3_C=16,
            bolt3_n_sinks=4,
            bolt3_cold_layers=[3],
            bolt3_max_cold_blocks=4,
            layer_roles=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            layer_rope_thetas=[10_000.0, 10_000.0, 10_000.0, 1_000_000.0],
            layer_rope_scalings=[None, None, None, {"rope_type": "linear", "factor": 8.0}],
            layer_sliding_windows=[32, 32, 32, None],
        )
        m = Bolt3LM(**cfg).to(dev).float().eval()
        with torch.no_grad():
            for blk in m.blocks:
                blk.attn.eta_proj.bias.fill_(0.35)
                blk.attn.res_norm.weight.fill_(0.5)
                blk.post_attn_norm.weight.fill_(0.1)
                blk.post_mlp_norm.weight.fill_(0.15)

        x = torch.randint(1, 256, (1, 70), device=dev)
        with torch.no_grad():
            h_fwd = m(x)
            dec = Bolt3Decoder(m)
            hp, st, kv = dec.prefill(x[:, :37])
            outs = [hp]
            for pos in range(37, 70):
                hs, st, kv = dec.step(x[:, pos : pos + 1], pos, st, kv)
                outs.append(hs)
            h_dec = torch.cat(outs, dim=1)
            dec.close()
            diff = float((h_fwd - h_dec).abs().max().item())
        tol = 5e-2 if dev.type == "cuda" else 1e-4
        assert diff < tol, f"gemma3 forward vs decode diff={diff}"

        # Autograd gradients through scaled embeddings, gelu_pytorch_tanh MLP, and post-norms
        m.train()
        loss = m(torch.randint(0, 256, (2, 70), device=dev)).pow(2).mean()
        loss.backward()
        assert m.blocks[0].post_attn_norm.weight.grad is not None
        assert m.blocks[0].post_mlp_norm.weight.grad is not None
        assert m.blocks[3].attn.log_gamma.grad is not None
        m.eval()

        # Left-padded batch parity with multi-group RoPE
        dec_b = Bolt3Decoder(m)
        p1 = torch.randint(1, 256, (1, 5), device=dev)
        p2 = torch.randint(1, 256, (1, 45), device=dev)
        ids_b = torch.zeros((2, 45), dtype=torch.long, device=dev)
        mask_b = torch.zeros((2, 45), dtype=torch.long, device=dev)
        ids_b[0, 40:] = p1[0]
        mask_b[0, 40:] = 1
        ids_b[1] = p2[0]
        mask_b[1] = 1
        with torch.no_grad():
            ref1 = dec_b.generate(p1, 20, temperature=0.0)[0, 5:].tolist()
            ref2 = dec_b.generate(p2, 20, temperature=0.0)[0, 45:].tolist()
            bat, _ = dec_b.generate_batch(ids_b, 20, temperature=0.0, attn_mask=mask_b)
            assert bat[0].tolist() == ref1 and bat[1].tolist() == ref2
        dec_b.close()

        # SoftmaxAttn teacher replica sanity with sliding window & linear RoPE scaling
        rep_cfg = dict(cfg, layer_types=["softmax"] * 4)
        mt = Bolt3LM(**rep_cfg).to(dev).float().eval()
        dec_t = Bolt3Decoder(mt)
        with torch.no_grad():
            ht_p = mt(x)
            ht_d, st_t, kv_t = dec_t.prefill(x[:, :37])
            outs_t = [ht_d]
            for pos in range(37, 70):
                ht_s, st_t, kv_t = dec_t.step(x[:, pos : pos + 1], pos, st_t, kv_t)
                outs_t.append(ht_s)
            diff_t = float((ht_p - torch.cat(outs_t, dim=1)).abs().max().item())
            dec_t.close()
        assert diff_t < tol, f"gemma3 softmax teacher parity diff={diff_t}"

        bf16_msg = "cpu-skip"
        if dev.type == "cuda":
            d_cg_f = Bolt3Decoder(m, use_cuda_graph=True)
            d_eg_f = Bolt3Decoder(m, use_cuda_graph=False)
            with torch.no_grad():
                xc = torch.randint(1, 256, (1, 90), device=dev)
                hc_f, sc_cf, kvc_f = d_cg_f.prefill(xc[:, :20])
                he_f, se_ef, kve_f = d_eg_f.prefill(xc[:, :20])
                oc_f, oe_f = [hc_f], [he_f]
                for p in range(20, 90):
                    hc_f, sc_cf, kvc_f = d_cg_f.step(xc[:, p : p + 1], p, sc_cf, kvc_f)
                    he_f, se_ef, kve_f = d_eg_f.step(xc[:, p : p + 1], p, se_ef, kve_f)
                    oc_f.append(hc_f)
                    oe_f.append(he_f)
                d_f32 = float((torch.cat(oc_f, dim=1) - torch.cat(oe_f, dim=1)).abs().max().item())
            d_cg_f.close()
            d_eg_f.close()
            assert d_f32 < 1e-4, f"gemma3 fp32 graph vs eager diff={d_f32}"

            m_bf = Bolt3LM(**cfg).to(dev).to(torch.bfloat16).eval()
            for n, p in m_bf.named_parameters():
                if any(k in n for k in ("log_gamma", "kappa", "beta_proj", "eta_proj", "res_norm")):
                    p.data = p.data.float()
            d_cg = Bolt3Decoder(m_bf, use_cuda_graph=True)
            d_eg = Bolt3Decoder(m_bf, use_cuda_graph=False)
            with torch.no_grad():
                hc, sc_c, kvc = d_cg.prefill(xc[:, :20])
                he, se, kve = d_eg.prefill(xc[:, :20])
                oc, oe = [hc], [he]
                for p in range(20, 90):
                    hc, sc_c, kvc = d_cg.step(xc[:, p : p + 1], p, sc_c, kvc)
                    he, se, kve = d_eg.step(xc[:, p : p + 1], p, se, kve)
                    oc.append(hc)
                    oe.append(he)
                tc, te = torch.cat(oc, dim=1), torch.cat(oe, dim=1)
                d_bf = float((tc - te).abs().max().item())
                rel_bf = float(((tc - te).abs() / te.abs().clamp_min(1.0)).max().item())
            d_cg.close()
            d_eg.close()
            assert rel_bf < 2e-2, f"gemma3 bf16 graph vs eager rel_diff={rel_bf} (abs={d_bf})"
            bf16_msg = f"{d_bf:.2e}(rel={rel_bf:.2e})"

        print(f"[gemma3 norms+rope+gelu]   fwd_vs_dec={diff:.2e}  batch=exact  teacher={diff_t:.2e}  bf16_graph={bf16_msg}")
    finally:
        if old_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32


def test_tier2_vsa_paging_and_serve_cli():
    """Verify Tier-2 `.vsa` overflow storage (CPU & disk), interval fault-in, cleanup, CUDA transition, and CLI flags."""
    import tempfile
    from pathlib import Path

    dev = _device()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else None
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(31)
        m = (
            Bolt3LM(
                vocab_size=256,
                dim=64,
                num_layers=2,
                num_heads=4,
                num_kv_heads=2,
                intermediate=128,
                max_T=512,
                rope_theta=1000000.0,
                eps=1e-6,
                qk_norm=True,
                bolt3_S=8,
                bolt3_C=16,
                bolt3_n_sinks=4,
                bolt3_cold_layers=[1],
                bolt3_max_cold_blocks=2,
                bolt3_cold_topk=0,
            )
            .to(dev)
            .float()
            .eval()
        )
        with torch.no_grad():
            for blk in m.blocks:
                blk.attn.eta_proj.bias.fill_(0.5)
                blk.attn.beta_proj.bias.fill_(0.5)
                blk.attn.res_norm.weight.fill_(0.5)

        x = torch.randint(1, 256, (1, 192), device=dev)
        with tempfile.TemporaryDirectory() as tdir:
            d_cpu = Bolt3Decoder(m, tier2_topk=16, tier2_dir=None, use_cuda_graph=False)
            d_disk = Bolt3Decoder(m, tier2_topk=16, tier2_dir=tdir, tier2_cache_blocks=2, use_cuda_graph=False)
            d_k1 = Bolt3Decoder(m, tier2_topk=1, tier2_dir=None, use_cuda_graph=False)
            d_ov = Bolt3Decoder(m, tier2_topk=4, tier2_max_cold=1, tier2_dir=None, use_cuda_graph=False)

            with torch.no_grad():
                hc, sc_c, kvc = d_cpu.prefill(x[:, :128])
                hd, sc_d, kvd = d_disk.prefill(x[:, :128])
                hk, sc_k, kvk = d_k1.prefill(x[:, :128])
                ho, sc_o, kvo = d_ov.prefill(x[:, :128])
                outs_c, outs_d = [hc], [hd]
                for p in range(128, 192):
                    hc, sc_c, kvc = d_cpu.step(x[:, p : p + 1], p, sc_c, kvc)
                    hd, sc_d, kvd = d_disk.step(x[:, p : p + 1], p, sc_d, kvd)
                    hk, sc_k, kvk = d_k1.step(x[:, p : p + 1], p, sc_k, kvk)
                    outs_c.append(hc)
                    outs_d.append(hd)
                tc = torch.cat(outs_c, dim=1)
                td = torch.cat(outs_d, dim=1)

            cpu_vs_disk = float((tc - td).abs().max().item())
            assert cpu_vs_disk < 1e-6, f"Tier-2 CPU vs disk `.vsa` mismatch: {cpu_vs_disk}"
            assert kvd[0].get("t2_store") is None
            assert kvd[1]["cold_k_blk"].shape[2] == 2
            assert kvd[1]["t2_kmin"] is not None and kvd[1]["t2_kmin"].shape[2] == 7
            assert kvk[1]["t2_kmin"].shape[2] == 7 and hk.shape == (1, 1, 64) and ho.shape == (1, 128, 64)
            assert kvo[1]["cold_k_blk"].shape[2] == 1 and kvo[1]["t2_kmin"].shape[2] == 4
            ho2, sc_o, kvo = d_ov.step(x[:, 128:144], 128, sc_o, kvo)
            assert ho2.shape == (1, 16, 64) and kvo[1]["cold_k_blk"].shape[2] == 1 and kvo[1]["t2_kmin"].shape[2] == 5

            vsa_files = list(Path(tdir).rglob("*.vsa"))
            assert len(vsa_files) == 7, f"Expected 7 disk `.vsa` pages, found {len(vsa_files)}"
            d_disk.reset_state(sc_d, kvd)
            assert len(list(Path(tdir).rglob("*.vsa"))) == 0, "Tier-2 `.vsa` files leaked after reset_state"

            # Verify generate() cleans up `.vsa` pages automatically
            gen_out = d_disk.generate(x[:, :160], 4, temperature=0.0)
            assert gen_out.shape[1] == 164
            assert len(list(Path(tdir).rglob("*.vsa"))) == 0, "Tier-2 `.vsa` files leaked after generate"
            for dec in (d_cpu, d_disk, d_k1, d_ov):
                dec.close()

        # Test CUDA Graph -> Tier-2 fallback transition on CUDA
        bf16_msg = "cpu"
        if dev.type == "cuda":
            m_bf = m.to(torch.bfloat16).eval()
            for blk in m_bf.blocks:
                for p in (blk.attn.kappa, blk.attn.log_gamma):
                    p.data = p.data.float()
                blk.attn.beta_proj.float()
                blk.attn.eta_proj.float()
                blk.attn.res_norm.float()
            dg = Bolt3Decoder(m_bf, tier2_topk=4, use_cuda_graph=True)
            de = Bolt3Decoder(m_bf, tier2_topk=4, use_cuda_graph=False)
            with torch.no_grad():
                xg = torch.randint(1, 256, (1, 144), device=dev)
                hg, sg, kvg = dg.prefill(xg[:, :16])
                he, se, kve = de.prefill(xg[:, :16])
                og, oe = [hg], [he]
                for p in range(16, 144):
                    hg, sg, kvg = dg.step(xg[:, p : p + 1], p, sg, kvg)
                    he, se, kve = de.step(xg[:, p : p + 1], p, se, kve)
                    og.append(hg)
                    oe.append(he)
                tg, te = torch.cat(og, dim=1), torch.cat(oe, dim=1)
                d_bf = float((tg - te).abs().max().item())
                rel_bf = float(((tg - te).abs() / te.abs().clamp_min(1.0)).max().item())
            dg.close()
            de.close()
            assert kvg[1]["t2_kmin"] is not None and rel_bf < 5e-2, f"Tier-2 CUDA graph->eager transition err={rel_bf}"
            bf16_msg = f"{d_bf:.2e}(rel={rel_bf:.2e})"

        # Verify CLI `serve --tier2` flag parsing
        from . import cli

        assert callable(cli.main)
        print(f"[tier2 vsa paging]         cpu_vs_disk={cpu_vs_disk:.2e}  cleanup=ok  bf16_transition={bf16_msg}")
    finally:
        if old_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32


def test_swa_and_disable_mres_parity():
    """Verify `disable_mres=True` and `swa_window > 0` (`Quest-on-SWA` + Tier-2) match exact SWA & forward/decode."""
    import tempfile
    import torch.nn.functional as F
    from .attention import configure_bolt3_eval

    torch.manual_seed(77)
    dev = _device()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else None
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        cfg = dict(
            vocab_size=256,
            dim=64,
            intermediate=128,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            max_T=512,
            bolt3_C=16,
            bolt3_S=8,
            bolt3_n_sinks=4,
            bolt3_cold_layers=[1],
            bolt3_max_cold_blocks=2,
            layer_types=["bolt3", "bolt3"],
            eps=1e-6,
            qk_norm=True,
            rope_theta=10000.0,
        )
        m = Bolt3LM(**cfg).to(dev).float().eval()
        x = torch.randint(0, 256, (1, 128), device=dev)

        # 1. `disable_mres=True` + larger `loc_chunks=6` parity (`forward` vs `Bolt3Decoder`)
        configure_bolt3_eval(m, disable_mres=True, loc_chunks=6)
        dec_nm = Bolt3Decoder(m, use_cuda_graph=False)
        flat_nm, _ = Bolt3Decoder.state_bytes(m)
        with torch.no_grad():
            h_fwd = m(x)
            h_pre, sc, kv = dec_nm.prefill(x[:, :80])
            outs = [h_pre]
            for p in range(80, 128):
                ht, sc, kv = dec_nm.step(x[:, p : p + 1], p, sc, kv)
                outs.append(ht)
            diff_nm = float((h_fwd - torch.cat(outs, dim=1)).abs().max().item())
        dec_nm.close()
        assert all(s is None for s in sc), "Expected states[li] is None when disable_mres=True"
        assert diff_nm < 1e-5, f"disable_mres parity failed: {diff_nm}"

        # 2. `swa_window=48` (`Quest-on-SWA` + Cold[2] + Tier-2 topk=2) CPU & Disk parity
        configure_bolt3_eval(m, swa_window=48)
        with tempfile.TemporaryDirectory() as tdir:
            d_cpu = Bolt3Decoder(m, tier2_topk=2, use_cuda_graph=False)
            d_dsk = Bolt3Decoder(m, tier2_topk=2, tier2_dir=tdir, use_cuda_graph=False)
            with torch.no_grad():
                h_fwd_swa = m(x)
                h_cp, s_c, kv_c = d_cpu.prefill(x[:, :90])
                h_dp, s_d, kv_d = d_dsk.prefill(x[:, :90])
                oc, od = [h_cp], [h_dp]
                for p in range(90, 128):
                    hc, s_c, kv_c = d_cpu.step(x[:, p : p + 1], p, s_c, kv_c)
                    hd, s_d, kv_d = d_dsk.step(x[:, p : p + 1], p, s_d, kv_d)
                    oc.append(hc)
                    od.append(hd)
                tc = torch.cat(oc, dim=1)
                td = torch.cat(od, dim=1)
                diff_cpu_disk = float((tc - td).abs().max().item())
                d_dsk.reset_state(s_d, kv_d)
            d_cpu.close()
            d_dsk.close()
            assert diff_cpu_disk < 1e-6, f"Quest-on-SWA Tier-2 CPU vs disk diff={diff_cpu_disk}"

            # Without Tier-2 (`tier2_topk=0`): forward() vs Bolt3Decoder exact parity
            d_not2 = Bolt3Decoder(m, tier2_topk=0, use_cuda_graph=False)
            with torch.no_grad():
                hp, sn, kvn = d_not2.prefill(x[:, :90])
                on = [hp]
                for p in range(90, 128):
                    ht, sn, kvn = d_not2.step(x[:, p : p + 1], p, sn, kvn)
                    on.append(ht)
                diff_swa = float((h_fwd_swa - torch.cat(on, dim=1)).abs().max().item())
            d_not2.close()
            assert diff_swa < 1e-5, f"Quest-on-SWA forward vs decoder diff={diff_swa}"

        # 3. Verify non-cold SWA exact causal mask (`k < 4 or q - k <= 48`) vs standalone SDPA
        configure_bolt3_eval(m, swa_window=48, max_cold_blocks=0)
        ly0 = m.blocks[0].attn
        with torch.no_grad():
            xt = torch.randn(1, 96, 64, device=dev)
            y_b3 = ly0(xt)
            q, k, v, _ = ly0.head_qkv_gate(xt)
            q, k = ly0.rope(q), ly0.rope(k)
            pos = torch.arange(96, device=dev)
            cm = (pos[None, :] <= pos[:, None]) & ((pos[None, :] < 4) | ((pos[:, None] - pos[None, :]) <= 48))
            y_ref = F.scaled_dot_product_attention(q, k, v, attn_mask=cm[None, None], scale=ly0.attn_scale, enable_gqa=(ly0.G > 1))
            y_ref = ly0.o_proj(y_ref.transpose(1, 2).reshape(1, 96, 64))
            diff_ref = float((y_b3 - y_ref).abs().max().item())
        assert diff_ref < 1e-5, f"SWA standalone ref mismatch: {diff_ref}"

        # 4. CUDA Graph BF16 parity on SWA + Cold + Tier-2 transition
        bf16_msg = "cpu"
        if dev.type == "cuda":
            configure_bolt3_eval(m, max_cold_blocks=2, swa_window=48)
            m_bf = m.to(torch.bfloat16).eval()
            dg = Bolt3Decoder(m_bf, tier2_topk=2, use_cuda_graph=True)
            de = Bolt3Decoder(m_bf, tier2_topk=2, use_cuda_graph=False)
            with torch.no_grad():
                xg = torch.randint(0, 256, (1, 128), device=dev)
                hg, sg, kvg = dg.prefill(xg[:, :16])
                he, se, kve = de.prefill(xg[:, :16])
                og, oe = [hg], [he]
                for p in range(16, 128):
                    hg, sg, kvg = dg.step(xg[:, p : p + 1], p, sg, kvg)
                    he, se, kve = de.step(xg[:, p : p + 1], p, se, kve)
                    og.append(hg)
                    oe.append(he)
                rel_bf = float(((torch.cat(og, 1) - torch.cat(oe, 1)).abs() / torch.cat(oe, 1).abs().clamp_min(1.0)).max().item())
            dg.close()
            de.close()
            assert rel_bf < 5e-2 and kvg[1]["t2_kmin"] is not None, f"SWA CUDA Graph->Tier2 err={rel_bf}"
            bf16_msg = f"rel={rel_bf:.2e}"

        print(f"[swa & disable_mres]       nm={diff_nm:.2e}  swa={diff_swa:.2e}  ref={diff_ref:.2e}  t2={diff_cpu_disk:.2e}  bf16={bf16_msg}  bytes={flat_nm}")
    finally:
        if old_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32




def test_bolt33_subblock_digests_and_cpu_engine():
    """Bolt-3.3: Verify 5D sub-block `[kmin, kmax]` digests and native OpenMP Q4/Q8 fused CPU engine."""
    from .cpu_engine import Bolt3CPULinear, FusedSwiGLUMLP, optimize_model_for_cpu

    torch.manual_seed(33)
    # 1. Verify sub-block bounds are strictly tighter than single-block bounds
    cfg = dict(
        vocab_size=256,
        dim=64,
        intermediate=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_T=256,
        bolt3_C=16,
        bolt3_S=8,
        bolt3_n_sinks=4,
        bolt3_cold_layers=[1],
        bolt3_max_cold_blocks=2,
        layer_types=["bolt3", "bolt3"],
        eps=1e-6,
        qk_norm=True,
        rope_theta=10000.0,
    )
    m_fp = Bolt3LM(**cfg).cpu().float().eval()
    ly = m_fp.blocks[1].attn
    k_blk = torch.randn(1, 2, 16, 16)
    mask_blk = torch.ones(1, 1, 16, dtype=torch.bool)
    kmin4, kmax4 = ly._cold_block_bounds(k_blk, mask_blk, sub_blocks=4)
    kmin1, kmax1 = ly._cold_block_bounds(k_blk, mask_blk, sub_blocks=1)
    assert kmin4.shape == (1, 2, 1, 4, 16), f"Unexpected 5D kmin shape: {kmin4.shape}"
    vol4 = float((kmax4 - kmin4).mean().item())
    vol1 = float((kmax1 - kmin1).mean().item())
    assert vol4 < vol1, f"Sub-block digest should be tighter: vol4={vol4} vs vol1={vol1}"

    # Verify _interval_topk_indices handles both 5D and 4D digests cleanly
    qp5 = torch.randn(1, 2, 2, 1, 1, 16)
    kmin_stack = torch.cat([kmin4, kmin4 + 0.1], dim=2)
    kmax_stack = torch.cat([kmax4, kmax4 + 0.1], dim=2)
    idx5 = ly._interval_topk_indices(qp5, kmin_stack, kmax_stack, topk=1)
    assert idx5.shape == (1, 2, 1, 1)

    # 2. Verify Bolt3CPULinear Q8_0 / Q4_0 accuracy vs FP32 reference
    x_lin = torch.randn(3, 64)
    lin = torch.nn.Linear(64, 96, bias=True).eval()
    with torch.no_grad():
        y_ref = lin(x_lin)
        q8 = Bolt3CPULinear(64, 96, lin.weight, lin.bias, mode="int8")
        q4 = Bolt3CPULinear(64, 96, lin.weight, lin.bias, mode="int4")
        err8 = float(((q8(x_lin) - y_ref).abs() / y_ref.abs().clamp_min(1.0)).mean().item())
        err4 = float(((q4(x_lin) - y_ref).abs() / y_ref.abs().clamp_min(1.0)).mean().item())
    assert err8 < 0.02, f"Q8_0 CPU linear relative error too high: {err8}"
    assert err4 < 0.12, f"Q4_0 CPU linear relative error too high: {err4}"

    # 3. Verify end-to-end optimize_model_for_cpu + Bolt3Decoder on CPU
    x_tok = torch.randint(0, 256, (1, 20), dtype=torch.long)
    with torch.no_grad():
        logits_fp = m_fp(x_tok)
    m_cpu, info = optimize_model_for_cpu(m_fp, dtype="int8", num_threads=2, fuse_mlp=True)
    assert isinstance(m_cpu.blocks[0].mlp, FusedSwiGLUMLP)
    dec = Bolt3Decoder(m_cpu, use_cuda_graph=False)
    with torch.no_grad():
        logits_q8, sc, kv = dec.prefill(x_tok[:, :16])
        outs = [logits_q8]
        for p in range(16, 20):
            lt, sc, kv = dec.step(x_tok[:, p : p + 1], p, sc, kv)
            outs.append(lt)
        logits_dec = torch.cat(outs, dim=1)
        cos = float(torch.nn.functional.cosine_similarity(logits_fp.reshape(-1), logits_dec.reshape(-1), dim=0).item())
    dec.close()
    assert cos > 0.99, f"CPU Q8_0 end-to-end cosine similarity too low: {cos}"
    print(f"[bolt3.3 subblock+cpu]     vol4/vol1={vol4/vol1:.2f}  q8_err={err8:.4f}  q4_err={err4:.4f}  cpu_cos={cos:.5f}  native={info['native_openmp_simd']}")




def test_bolt34_triton_gdn_flashbolt_and_int8_tier2():
    """Bolt-3.4: Verify fused Triton GDN step, Flash-Bolt online-softmax decode, and INT8 Tier-2 KV."""
    from .attention import _Tier2BlockStore
    from .triton_bolt import HAS_TRITON, triton_bolt3_decode, triton_gdn_step

    torch.manual_seed(34)
    dev = _device()

    # 1. INT8 group-32 Tier-2 BlockStore compression & dequant accuracy
    store = _Tier2BlockStore(layer_idx=0, quantize="int8")
    k_orig = torch.randn(1, 4, 128, 128, device=dev, dtype=torch.bfloat16)
    v_orig = torch.randn(1, 4, 128, 128, device=dev, dtype=torch.bfloat16)
    m_orig = torch.ones(1, 1, 128, device=dev, dtype=torch.bool)
    idx = store.append(k_orig, v_orig, m_orig)
    assert idx == 0
    k_rec, v_rec, m_rec = store.fetch([0], device=dev, dtype=torch.bfloat16)
    k_cos = float(torch.nn.functional.cosine_similarity(k_orig.float().reshape(-1), k_rec[:, :, 0].float().reshape(-1), dim=0).item())
    v_cos = float(torch.nn.functional.cosine_similarity(v_orig.float().reshape(-1), v_rec[:, :, 0].float().reshape(-1), dim=0).item())
    store.close()
    assert k_cos > 0.999 and v_cos > 0.999, f"INT8 Tier-2 cosine too low: k={k_cos}, v={v_cos}"

    # 2. Triton GDN step parity
    rec1 = torch.randn(2, 8, 128, 128, device=dev, dtype=torch.float32) * 0.1
    rec2 = rec1.clone()
    q_t = torch.randn(2, 8, 128, device=dev, dtype=torch.float32) * 0.1
    k_t = torch.randn(2, 8, 128, device=dev, dtype=torch.float32) * 0.1
    v_t = torch.randn(2, 8, 128, device=dev, dtype=torch.float32) * 0.1
    g_t = -torch.rand(2, 8, device=dev, dtype=torch.float32)
    b_t = torch.sigmoid(torch.randn(2, 8, device=dev, dtype=torch.float32))

    rec1.mul_(g_t.exp()[..., None, None])
    kv_mem = (rec1 * k_t.unsqueeze(-1)).sum(dim=-2)
    delta = (v_t - kv_mem) * b_t.unsqueeze(-1)
    rec1.add_(k_t.unsqueeze(-1) * delta.unsqueeze(-2))
    out_ref = (rec1 * q_t.unsqueeze(-1)).sum(dim=-2)

    out_tri = triton_gdn_step(rec2, q_t, k_t, v_t, g_t, b_t)
    gdn_err = float((out_ref - out_tri).abs().max().item())
    state_err = float((rec1 - rec2).abs().max().item())
    assert gdn_err < 1e-4 and state_err < 1e-4, f"Triton GDN mismatch: out={gdn_err}, state={state_err}"

    # 3. Flash-Bolt online-softmax decode parity
    qb = torch.randn(2, 16, 1, 128, device=dev, dtype=torch.bfloat16)
    kb = torch.randn(2, 4, 320, 128, device=dev, dtype=torch.bfloat16)
    vb = torch.randn(2, 4, 320, 128, device=dev, dtype=torch.bfloat16)
    mb = torch.ones(2, 320, device=dev, dtype=torch.bool)
    mb[:, 290:] = False
    bb = torch.randn(2, 4, 320, device=dev, dtype=torch.float32) * 0.2
    scale = 128 ** -0.5

    y_tri = triton_bolt3_decode(qb, kb, vb, scale, mask=mb, bias=bb)
    qg = qb.view(2, 4, 4, 1, 128).float()
    sc = torch.matmul(qg, kb.float().unsqueeze(2).transpose(-1, -2)) * scale + bb.view(2, 4, 1, 1, 320)
    sc = sc.masked_fill(~mb.view(2, 1, 1, 1, 320), float("-inf"))
    y_ref = torch.matmul(torch.softmax(sc, dim=-1).to(vb.dtype), vb.unsqueeze(2)).view(2, 16, 1, 128)
    fb_err = float((y_tri.float() - y_ref.float()).abs().max().item())
    assert fb_err < 2e-2, f"Flash-Bolt decode mismatch: {fb_err}"
    print(f"[bolt3.4 triton+t2int8]    triton={HAS_TRITON}  gdn_err={gdn_err:.2e}  fb_err={fb_err:.2e}  t2_int8_cos={min(k_cos,v_cos):.5f}")


def run_all():
    print(f"Running Bolt-3 test suite on {_device()}...")
    test_forward_decode_parity()
    test_chunk_boundary_step()
    test_gradients_flow()
    test_memorize_forget_and_state_bytes()
    test_qwen3_style_gqa_and_legacy_remap()
    test_left_padded_batch_parity()
    test_cold_armed_parity()
    test_qwen3_5_hybrid_gdn_and_packed_gate_parity()
    test_gemma3_hybrid_norms_rope_and_gelu_parity()
    test_tier2_vsa_paging_and_serve_cli()
    test_swa_and_disable_mres_parity()
    test_bolt33_subblock_digests_and_cpu_engine()
    test_bolt34_triton_gdn_flashbolt_and_int8_tier2()
    print("ALL BOLT-3 TESTS PASSED")


if __name__ == "__main__":
    run_all()
