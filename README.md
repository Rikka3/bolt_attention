<div align="center">

<img src="docs/hero.svg" alt="Bolt-3 Attention — Dual-Field O(1) Inference-State Retrofit for Pretrained and Hybrid LLMs" width="100%" />

<p>
  <a href="https://huggingface.co/rikkathree/bolt-qwen3.5-4b"><img src="https://img.shields.io/badge/HF_Checkpoint-Qwen3.5--4B_Hybrid-ff8200?style=flat-square&labelColor=141418" alt="Qwen3.5-4B Checkpoint" /></a>
  <a href="https://huggingface.co/rikkathree/bolt-qwen3-4b"><img src="https://img.shields.io/badge/HF_Checkpoint-Qwen3--4B_Full-fa500f?style=flat-square&labelColor=141418" alt="Qwen3-4B Checkpoint" /></a>
  <a href="https://rikka3.github.io/bolt_attention/"><img src="https://img.shields.io/badge/Walkthrough-Architecture_Docs-ffd93d?style=flat-square&labelColor=141418" alt="Interactive Architecture Walkthrough" /></a>
</p>

<p>
  <strong>Dual-Field Linear/Recurrent Attention</strong> for converting pretrained HuggingFace Transformer LLMs (both dense Softmax models like <code>Qwen/Qwen3-4B</code> and hybrid models like <code>Qwen/Qwen3.5-4B</code>) into <strong><code>O(1)</code> inference-state</strong> models with <strong>zero unbounded pure Softmax layers</strong>, plus optional sparse <strong>Cold-Armed</strong> mid-deep layers (<code>Option-B</code>, capped <code>O(1)</code> state past 32k) and optional <code>--tier2</code> CPU/disk overflow paging (<strong>bounded GPU state</strong> with host/disk growing with context) for verbatim long-context retrieval without sacrificing multi-step reasoning.
</p>

</div>

---

## Architecture: Bolt-3.1 Dual-Field Attention (+ Hybrid Donor Preservation)

Converted attention layers use **`Bolt3Attn`** (`bolt3/attention.py`), processing sequences in chunks of size `C` (default `128`) over **three fixed-size memory fields** per KV head so pure Bolt-3 state remains strictly `O(1)` at any context length:

1. **Attention Sinks + Unified Local Ring (`loc_chunks = 4` default, `6` recommended with `NoMres_R6`)**
   - Keeps the first `n_sinks = 4` tokens plus a circular local token ring (`4C = 512` default; `6C = 768` in the recommended `NoMres_R6` inference layout) with exact causal Softmax attention.
2. **Tri-Partitioned Diversity Softmax Attractors (`S = 128` slots)**
   - Older chunks leaving the local ring consolidate into `S = S_hh(64) + S_land(48) + S_proto(16)` un-smeared attractor slots storing pre-RoPE keys (`ak`), values (`av`), running `mass` (adds `kappa * log(mass)` attention logit bias), RoPE position (`pm`), and `util`.
   - **Partitioned Top-k Consolidation:** Repeated tokens (`cos >= proto_cos = 0.90`, `intra_cnt >= 2`) populate prototype slots (`S_proto`) and increment their `mass`; non-prototype tokens with high anti-redundant novelty `(1 - best_p) / sqrt(intra_cnt)` populate landmark slots (`S_land`, decayed by `1 / (1 + hits)^2`); remaining high-attention tokens populate heavy-hitter slots (`S_hh`, decayed by `hh_decay = 0.92`). At equal GPU bytes (`NoMres_R6`), this cuts `16k`/`64k` WikiText-103 KL by `10.4–13.5%` vs `SWA+Cold` (`10.8–14.7%` in Pure `O(1)` vs pure SWA).
3. **Gershgorin `M_res` + Evicted-Mass Supervision (`L_mem`) *(Cartridge Memory; Optional at Inference)***
   - Evicted chunks can write into a fixed `[HKV, HD, HD]` `float32` associative state `M_res` via Gershgorin-normalized delta updates (`beta_proj`, `gamma_delta`) and soft-clipped readout (`eta_proj`, `res_norm`).
   - Step-2 healing supports `--evict-loss` (`L_mem` on post-local tokens whose teacher attention mass falls outside the local window) with frozen `Q/K/V/O` projections (`--freeze-proj`).
   - **Inference Recommendation (`NoMres_R6`):** Equal-byte ablations show `M_res` readout does not improve LM quality over spending its FP32 bytes on two extra local ring chunks (`OptB_NoMres_R6`). `M_res` is retained for `memorize`/`forget` and disk-backed `.vsa` cartridges (`Bolt3MemoryBank`), while `disable_mres=True, loc_chunks=6` is recommended for standard inference.
4. **Optional Option-B Sparse Cold-Armed Layers (`--cold-layers`, `--max-cold-blocks`) & Tier-2 Paging (`--tier2`)**
   - Sparse mid-deep layers (`auto3` `[11, 19, 27]` on 32-layer Qwen3.5 or `auto4` `[14, 19, 24, 29]` on 36-layer Qwen3 with `max_cold_blocks = 256`) retain FIFO exact KV blocks up to `32,768` tokens before overflowing oldest blocks via RoPE inversion into attractors (and `M_res` if enabled), locking `O(1)` live state flat past `32k` when `--tier2` is off.
   - Optional `--tier2` pages overflowed cold blocks to CPU RAM or disk `.vsa` files and retrieves top-`k` blocks via per-block `[kmin, kmax]` interval bounds with exact global LogSumExp merge—keeping **bounded GPU state** (`~576–749 MB` live GPU delta) while host/disk storage scales with context (`~377–380 MB` @ 64k, `~1,145–1,148 MB` @ 128k; `~22–23 tok/s` decode).
   - Single-token steady decode (without Tier-2) packs `[sink | ak_eff | loc_ring | cold]` into unified CUDA-Graph buffers (`_Bolt3GraphRunner`), updating both `Bolt3Attn` and native `GatedDeltaNet` (`conv_state`, `recurrent_state`) in-place across chunk boundaries and power-of-2 cold buckets.
5. **Hybrid Donor Preservation (`Qwen/Qwen3.5-4B`)**
   - Preserves native `GatedDeltaNet` (`linear_attention`) layers, zero-centered `RMSNorm` (`weight_offset=1.0`), `RMSNormGated`, partial RoPE (`partial_rotary_factor=0.25`), and `packed_q_gate` (`sigmoid(gate)` output gating) while replacing every remaining quadratic Softmax layer with `Bolt3Attn`.

---

## `Qwen/Qwen3.5-4B` Results (`bolt3.1-qwen3.5-4b.pth`, `24 GDN + 5 Pure O(1) + 3 Cold [11,19,27]`)

Measured on RTX PRO 6000 under paired prompts, seeds, `eval_bs=64`, `top_k=0`, `repetition_penalty=1.0` *(HF Donor ran eager PyTorch GDN fallback without `causal_conv1d`/`flash-linear-attention`; Bolt-3.1 runs pure-PyTorch with CUDA Graphs)*:

| Metric | HF Donor (`Qwen/Qwen3.5-4B`) | **Bolt-3.1 (Option-B `auto3`)** | Notes |
|---|---:|---:|---|
| **MMLU** (`n=200`) | `67.50%` (`135/200`) | **`67.00%`** (`134/200`) | McNemar `p=1.000` (`0/1`) |
| **ARC-Challenge** (`n=200`) | `51.50%` (`103/200`) | **`51.50%`** (`103/200`) | McNemar `p=1.000` (`0/0` exact tie) |
| **HellaSwag** (`n=200`) | `62.00%` (`124/200`) | **`61.50%`** (`123/200`) | McNemar `p=1.000` (`0/1`) |
| **GSM8K** (`n=200`, `max_new=8192`) | `80.50%` (`161/200`, `trunc=36`) | **`83.50%`** (`167/200`, `trunc=32`) | **`+3.00%`** (`24/18`, `p=0.441`, `med_len=2179`) |
| **HumanEval** (`n=164`) | `80.49%` (`132/164`) | **`80.49%`** (`132/164`) | McNemar `p=1.000` (`2/2` exact tie) |
| **MBPP** (`n=200`) | `57.00%` (`114/200`) | **`55.00%`** (`110/200`) | McNemar `p=0.125` (`0/4`) |
| **IFEval** (`n=200`) | `87.50%` (`175/200`) | **`88.00%`** (`176/200`) | McNemar `p=1.000` (`3/2`) |
| **7-Task Mean** | `69.50%` | **`69.57%`** | **`+0.07%`** overall (all `p >= 0.125`) |
| **TruthfulQA `mc1 / mc2`** (`n=817`) | `72.22% / 34.39%` | **`71.73% / 34.15%`** | UK AISI Inspect (`p=0.125 / 0.791`, `0` fmt err) |
| **Paired 4-Needle NIAH (`4k/16k/32k/64k`)** | `4/4 / 4/4 / 4/4 / 4/4` | **`4/4 / 4/4 / 4/4 / 2/4`** | `100%` through `32k`; multi-seed `64k_32k`: **`75.0%` (`18/24`)**, `128k_32k`: **`62.5%` (`15/24`)** |
| **Tier-2 `.vsa` NIAH (`--tier2`, `topk=8`)** | `—` | **`100%` (`24/24`) @ `64k` & `128k`** | Both `OptB_Full` & `OptB_NoMres_R6` hit `24/24` (vs `Quest_SWA_W896`: `8/24` @ 64k, `9/24` @ 128k); `~22–23 tok/s`, host `~380 MB` @ 64k / `~1,148 MB` @ 128k |
| **1-Needle Passkey (`4k / 16k / 32k`)** | `100% / 100% / 100%` | **`83.3% / 100% / 100%`** | `5.4x` lower peak batch VRAM (`+9,510` vs `+51,768 MB` @32k) |
| **Decode Speed @64k** | `38.9 tok/s` | **`49.3 tok/s`** | **`1.27x` faster** (`1.92x` @ 2k: `73.2 vs 38.2 tok/s`) |
| **Live State RAM @64k** | `2,097.12 MB` | **`873.38 MB`** | **`-58.4%` RAM** (flat ceiling past `32k`) |
| **Cartridge Recall (`.vsa`)** | — | **`100.0% (4/4)`** | Avg route `33.64 ms`, erase residual `0.0` (`hubcheck`: `3/3`) |

> **Equal-Byte SWA & Tier-2 Controls (WikiText-103 KL, `900` KV-equiv/layer = `3.516 MB/layer`):** Re-spending `M_res`'s FP32 bytes on two extra local ring chunks (**`OptB_NoMres_R6`**, recommended inference layout) scores **`0.0539`** (`16k`) / **`0.1006`** (`64k`), beating equal-byte `SWA_W896+Cold` (`0.0623` / `0.1138`, **`-13.5%` / `-11.6%`**) across all 5 tested budgets (`R3`–`R7`, `-10.4%` to `-13.5%`), while `PureO1_NoMres_R6` (`0.0913` / `0.1445`, strictly `O(1)` at `77.3 MB`) beats equal-byte `SWA_W896` (`0.1070` / `0.1620`, **`-14.7%` / `-10.8%`**). By contrast, `OptB_Full` with `M_res` active (`0.0660` / `0.1276`) trails `SWA_W896+Cold`, confirming `M_res` should be reserved for `.vsa` cartridges rather than LM quality. With optional `--tier2` (`topk=8`, bounded GPU state + linear host/disk overflow), **`OptB_NoMres_R6`** matches `OptB_Full` at **`24/24` (`100%`)** on `64k` and `128k` NIAH and reaches **`86.0%`** on `GSM8K@8192`—outperforming equal-byte `Quest_SWA_W896 + Tier-2` (`8/24` @ 64k, `9/24` @ 128k, `4/12` on `16k_wt_4k`, `81.5%` GSM8K) at matching GPU memory and decode speed (`~22–23 tok/s` @ 64k–128k).
>
> **GSM8K Thinking Cap (`2048` vs `8192`):** Under `gsm_max_new=2048`, both `Qwen/Qwen3.5-4B` Donor (`49.50%`, `100/200` truncated) and Bolt-3.1 (`46.50%`, `107/200` truncated, `p=0.461`) were bottlenecked by the `2048`-token reasoning cap (`med_len=2048`). Re-evaluated at `gsm_max_new=8192` on `bolt3.1-qwen3.5-4b.pth`, `OptB_Full` achieves **`83.50% ± 5.14%` (`167/200`, `trunc=32/200`, `med_len=2179`)** and the recommended **`OptB_NoMres_R6`** layout achieves **`86.0%`** vs paired HF Donor **`80.50% ± 5.49%` (`161/200`, `trunc=36/200`, `med_len=2058`)** (`p=0.4408` for `OptB_Full`), lifting the 7-task mean to **`69.57%`** (`OptB_Full`) vs Donor `69.50%`.

---

## `Qwen/Qwen3-4B` Results (`bolt3_b_qwen3_4b_latest.pth`, `32 Pure O(1) + 4 Cold [14,19,24,29]`)

Measured on RTX PRO 6000 under identical paired prompts, seeds, and sampling settings (`36/36` Softmax layers replaced):

| Metric | HF Donor (`Qwen/Qwen3-4B`) | **Bolt-3 (Option-B `auto4`)** | Notes |
|---|---:|---:|---|
| **MMLU** (`n=200`) | `69.50%` | **`68.50%`** | McNemar `p=0.790` |
| **ARC-Challenge** (`n=200`) | `54.00%` | **`56.00%`** | McNemar `p=0.455` |
| **HellaSwag** (`n=200`) | `52.00%` | **`55.50%`** | McNemar `p=0.118` |
| **GSM8K** (`n=200`, `cap=2048`) | `88.00%` | **`90.00%`** | McNemar `p=0.523` |
| **HumanEval** (`n=164`) | `80.49%` | **`76.22%`** | McNemar `p=0.230` |
| **MBPP** (`n=200`) | `55.50%` | **`53.50%`** | McNemar `p=0.481` |
| **IFEval** (`n=200`) | `86.50%` | **`87.50%`** | McNemar `p=0.774` |
| **Decode Speed @64k** | `29.6 tok/s` | **`44.0 tok/s`** | **`1.49x` faster** (`128`-tok chunks incl. consolidation) |
| **Live State RAM @64k** | `9,216.00 MB` | **`1,186.11 MB`** | **`-87.1%` RAM** (incl. CUDA-Graph buffers) |
| **1-Needle NIAH (`2k–16k`)** | — | **`100.0%`** | Non-repeating WikiText-103 (`4/4` per context) |
| **Cartridge Recall (`.vsa`)** | — | **`100.0% (4/4)`** | Avg route `37.44 ms`, erase residual `0.0` |

---

## CLI Quick Reference

```bash
# 1. Run Bolt-3 parity, hybrid GatedDeltaNet, cold-armed, gradient, and erasure tests (CPU or CUDA)
python -m bolt3 test

# 2. Convert Qwen/Qwen3.5-4B (hybrid 24 GDN + 8 Bolt3Attn; --cold-layers auto3 picks [11,19,27])
python -m bolt3 convert --donor Qwen/Qwen3.5-4B --out checkpoints/bolt3.1-qwen3.5-4b-init.pth --cold-layers auto3

# 3. Stage-1 + Stage-2 Knowledge Distillation with Evicted-Mass Supervision (L_mem)
python -m bolt3 heal \
  --ckpt checkpoints/bolt3.1-qwen3.5-4b-init.pth \
  --donor Qwen/Qwen3.5-4B \
  --work checkpoints \
  --out-prefix bolt3.1-qwen3.5-4b \
  --tokens 8200000 --bs 8 --lr 6e-5 --warmup 100 --kd 1.0 \
  --freeze-mlp --freeze-proj --highspeed --evict-loss 0.5 --mres-tbptt 0 --resume

# 4. Scan / Diagnose / HubCheck / Benchmark / Serve
python -m bolt3 scan --ckpt checkpoints/bolt3.1-qwen3.5-4b.pth
python -m bolt3 diagnose --ckpt checkpoints/bolt3.1-qwen3.5-4b.pth --donor Qwen/Qwen3.5-4B --parity-only
python -m bolt3 hubcheck --ckpt checkpoints/bolt3.1-qwen3.5-4b.pth --donor Qwen/Qwen3.5-4B
python -m bolt3 benchmark --ckpt checkpoints/bolt3.1-qwen3.5-4b.pth --donor Qwen/Qwen3.5-4B --limit 200 --gsm8k-limit 200
python -m bolt3 serve --ckpt checkpoints/bolt3.1-qwen3.5-4b.pth --donor Qwen/Qwen3.5-4B --port 8000
# Optional Tier-2 `.vsa` cold-block overflow paging past GPU cold blocks (`--tier2-dir` for disk `.vsa` pages):
python -m bolt3 serve --ckpt checkpoints/bolt3.1-qwen3.5-4b.pth --donor Qwen/Qwen3.5-4B --port 8000 --tier2 [--tier2-topk 8] [--tier2-dir ./vsa_pages] [--tier2-max-cold 32]
```

---

## Builds On

Bolt-3 / Bolt-3.1 composes established streaming, KV-merging, delta-rule, and pretrained attention-retrofit mechanisms:
- **Streaming & Attention Sinks:** StreamingLLM
- **KV Merging, Eviction & Interval-Bounded Paging:** H2O, ToMe, ZSMerge / SELKV, Quest
- **Linear / Delta-Rule Recurrent Memory:** DeltaNet, GatedDeltaNet, Infini-attention, LoLA, Based
- **Evicted-Mass Supervision & Overflow Hierarchy:** Tensor Cache, IndexMem
- **Attention-to-Recurrent Retrofits:** LoLCATs, Jet-Nemotron, Opal

---

## Repository Layout

- `bolt3/attention.py` — `Bolt3Attn`, `Bolt3Decoder`, `_Bolt3GraphRunner` (unified CUDA-Graph steady decode across `Bolt3Attn` + `GatedDeltaNet` + cold-armed buckets), and `memorize`/`forget`.
- `bolt3/nn.py` — Shared `RMSNorm` (`weight_offset`), `RMSNormGated`, `GatedDeltaNet`, `RoPE` (`partial_rotary_factor`), `SwiGLUMLP`, `SoftmaxAttn` (teacher replica), and `repeat_kv`.
- `bolt3/model.py` — `Bolt3Block`, `Bolt3LM`, `FP32_KEYS`, and `load_bolt3_checkpoint` (with legacy `.vsa.` key remap).
- `bolt3/inspector.py` — HuggingFace snapshot download, safetensor inspection (incl. `linear_attn.*`, `mtp.*` skip, `packed_q_gate`), and weight mapping.
- `bolt3/profiles.py` — Donor sampling & data-mix profile detection (`reasoning`, `chat`, `base`).
- `bolt3/converter.py` — `convert_donor_model`, Stage-1 attention transfer, Stage-2 KD healing, Stage-3 `onpolicy_distill`, and `scan_checkpoint`.
- `bolt3/memory_bank.py` — Disk-backed `.vsa` neural state cartridges (`Bolt3MemoryBank`).
- `bolt3/diagnose.py`, `hubcheck.py`, `benchmark.py`, `server.py`, `tests.py`, `cli.py` — Diagnostics, 7-task + scaling evaluation, OpenAI-compatible serving, and 8-test CPU/CUDA unit suite.
