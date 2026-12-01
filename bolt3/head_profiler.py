"""Bolt-3.4 Zero-Training Offline Per-KV-Head Retrieval Profiler (`bolt3.head_profiler`).

Profiles every `(layer, kv_head)`'s long-range attention mass on calibration text
(with zero training) to recommend optimal `--cold-layers` and per-head cold
allocations for any dense or hybrid HuggingFace Transformer donor.
"""
from __future__ import annotations

import json
import math

import torch
import torch.nn.functional as F

from .inspector import fetch_any_donor, inspect_donor_config, load_all_safetensors, map_hf_to_bolt3
from .model import Bolt3LM
from .nn import SoftmaxAttn


@torch.no_grad()
def profile_retrieval_heads(
    donor_id: str,
    seq_len: int = 2048,
    local_window: int = 512,
    n_sinks: int = 4,
    top_layers: int = 4,
    out_json: str | None = None,
    hf_token: str | None = None,
) -> dict:
    """Measure per-(layer, kv_head) far-context attention mass (outside sinks + local_window)."""
    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    donor_dir = fetch_any_donor(donor_id, hf_token=hf_token)
    tok = AutoTokenizer.from_pretrained(donor_dir)
    hf_sd = load_all_safetensors(donor_dir)
    cfg = inspect_donor_config(donor_dir, hf_sd, max_T=seq_len)

    # Build a Softmax replica of all attention layers (preserving GatedDeltaNet on hybrid models)
    lt_soft = ["linear_attention" if lt == "linear_attention" else "softmax" for lt in cfg["layer_types"]]
    cfg_soft = dict(cfg, layer_types=lt_soft)
    model = Bolt3LM(**cfg_soft)
    sd = map_hf_to_bolt3(hf_sd, cfg_soft, target_attn="softmax")
    model.load_state_dict(sd, strict=False)
    del hf_sd, sd
    model = model.to(device=device, dtype=(torch.bfloat16 if device.type == "cuda" else torch.float32)).eval()

    # Build a synthetic multi-fact calibration sequence with long-range references
    facts = [
        f"Record #{i:03d}: Project {chr(65 + (i % 26))}{i} uses access code {100000 + i * 7919} in sector {i % 17}."
        for i in range(96)
    ]
    filler = " The quick brown fox observes structural coherence across long technical documents and software repositories." * 40
    query = " Recall Record #003, Record #017, Record #042, and Record #088 access codes and sectors in order."
    text = "\n".join(facts) + filler + query
    ids = tok.encode(text, add_special_tokens=False)[:seq_len]
    x_ids = torch.tensor([ids], dtype=torch.long, device=device)
    T = x_ids.shape[1]

    # Forward pass layer-by-layer, measuring far-context attention mass per (layer, kv_head)
    h = model.embed_tokens(x_ids)
    pos = torch.arange(T, device=device)
    causal = pos[None, :] <= pos[:, None]
    far_mask = causal & (pos[None, :] >= n_sinks) & ((pos[:, None] - pos[None, :]) > local_window)
    q_slice = slice(max(0, T - 256), T)  # focus on last 256 queries attending backward

    layer_scores: dict[int, list[float]] = {}
    layer_means: list[tuple[int, float]] = []

    for li, blk in enumerate(model.blocks):
        xn = blk.norm1(h)
        if isinstance(blk.attn, SoftmaxAttn):
            ly = blk.attn
            q, k, v, _ = ly.head_qkv_gate(xn) if hasattr(ly, "head_qkv_gate") else (
                ly.q_proj(xn).view(1, T, ly.H, ly.HD).transpose(1, 2),
                ly.k_proj(xn).view(1, T, ly.HKV, ly.HD).transpose(1, 2),
                ly.v_proj(xn).view(1, T, ly.HKV, ly.HD).transpose(1, 2),
                None,
            )
            if ly.q_norm is not None:
                q, k = ly.q_norm(q), ly.k_norm(k)
            q, k = ly.rope(q), ly.rope(k)

            qg = q[:, :, q_slice, :].view(1, ly.HKV, ly.G, -1, ly.HD).float()
            kf = k.float().unsqueeze(2)
            scores = torch.matmul(qg, kf.transpose(-1, -2)) * ly.attn_scale
            c_sub = causal[q_slice, :].view(1, 1, 1, -1, T)
            f_sub = far_mask[q_slice, :].view(1, 1, 1, -1, T)
            scores = scores.masked_fill(~c_sub, float("-inf"))
            probs = F.softmax(scores, dim=-1)
            far_mass = (probs * f_sub.float()).sum(dim=-1).mean(dim=(0, 2, 3))  # (HKV,)
            h_list = [round(float(v), 4) for v in far_mass.tolist()]
            layer_scores[li] = h_list
            layer_means.append((li, round(float(far_mass.mean().item()), 4)))
        h = blk(h)

    layer_means.sort(key=lambda pair: pair[1], reverse=True)
    recommended_cold = sorted(li for li, _ in layer_means[:top_layers])

    # Rank individual (layer, kv_head) pairs for fine-grained per-head budgeting
    head_rank = []
    for li, hs in layer_scores.items():
        for hi, sc in enumerate(hs):
            head_rank.append({"layer": li, "kv_head": hi, "far_mass": sc})
    head_rank.sort(key=lambda r: r["far_mass"], reverse=True)

    result = {
        "donor": donor_id,
        "seq_len": T,
        "local_window": local_window,
        "n_sinks": n_sinks,
        "recommended_cold_layers": recommended_cold,
        "layer_far_mass_ranked": [{"layer": li, "mean_far_mass": sc} for li, sc in layer_means],
        "top_retrieval_heads": head_rank[:16],
        "per_layer_kv_heads": layer_scores,
    }
    print(f"[bolt3-profile] Donor={donor_id} (T={T}, local_window={local_window})")
    print(f"[bolt3-profile] Recommended --cold-layers ({top_layers}): {recommended_cold}")
    print("[bolt3-profile] Top 8 layers by far-context attention mass:", layer_means[:8])
    print("[bolt3-profile] Top 8 retrieval (layer, kv_head):", [(r["layer"], r["kv_head"], r["far_mass"]) for r in head_rank[:8]])

    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"[bolt3-profile] Saved profile to {out_json}")
    return result
