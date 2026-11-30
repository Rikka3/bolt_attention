<div align="center">

<img src="docs/hero.svg" alt="Bolt-3 Attention — Dual-Field O(1) Inference-State Retrofit for Pretrained and Hybrid LLMs" width="100%" />

<p>
  <a href="https://huggingface.co/rikkathree/bolt-qwen3.5-4b"><img src="https://img.shields.io/badge/HF_Checkpoint-Qwen3.5--4B_Hybrid-ff8200?style=flat-square&labelColor=141418" alt="Qwen3.5-4B Checkpoint" /></a>
  <a href="https://huggingface.co/rikkathree/bolt-qwen3-4b"><img src="https://img.shields.io/badge/HF_Checkpoint-Qwen3--4B_Full-fa500f?style=flat-square&labelColor=141418" alt="Qwen3-4B Checkpoint" /></a>
  <a href="https://huggingface.co/rikkathree/bolt3.3-llama3.2-3b"><img src="https://img.shields.io/badge/HF_Checkpoint-Llama3.2--3B_Bolt3.3-00b894?style=flat-square&labelColor=141418" alt="Llama-3.2-3B Bolt-3.3 Checkpoint" /></a>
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
6. **Bolt-3.3 Upgrades (Fine-Grained Sub-Block Tier-2 Digests, Pinned Async DMA, & Fast Native CPU Engine)**
   - **4×32-Token Sub-Block `[kmin, kmax]` Digests:** Splits each 128-token cold/Tier-2 block into `4` tight 32-token sub-boxes (`42%` tighter interval volume `vol4/vol1 = 0.58`, backward-compatible with 4D digests) for sharper query-aware `topk` retrieval with zero retraining.
   - **Pinned Async Tier-2 DMA:** `_Tier2BlockStore` pins host-RAM cold blocks and issues `non_blocking=True` GPU transfers in `fetch()`.
   - **High-Speed CPU Inference Engine (`bolt3/cpu_engine.py`):** Auto-compiled native C++/OpenMP SIMD (`-O3 -march=native -fopenmp`) group-32 `Q8_0` (`int8`) and split-half `Q4_0` (`int4`) weight-only GEMV/GEMM kernels + **`FusedSwiGLUMLP`** (`gate_proj + up_proj` fused into 1 GEMV) + `bf16` oneDNN path + `malloc_trim(0)` low-RAM cleanup.
   - **Verified CPU Throughput (`meta-llama/Llama-3.2-3B-Instruct` Bolt-3.3 `auto4`, explicit AVX-512F / AVX2+FMA OpenMP SIMD, 12–16 threads):**
     - `int4` (`Q4_0`, default, lowest RAM): **`18.96 tok/s` decode**, **`60.25 tok/s` prefill** (`6,170 MB` RSS, `3.81e-6` vs. exact PyTorch dequant, `cos = 0.9945`)
     - `int8` (`Q8_0`): **`14.74 tok/s` decode**, **`53.83 tok/s` prefill** (`7,511 MB` RSS, `cos = 0.99999`)
     - `bf16` (oneDNN): **`11.62 tok/s` decode**, **`64.25 tok/s` prefill** (`9,525 MB` RSS, unquantized)
   - **Semantic Attractor-Key Cartridge Signatures (`bolt3/memory_bank.py`):** Persists normalized `S_land`/`S_hh` attractor-key signatures alongside `router_key` inside `.vsa` cartridges.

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
| **Tier-2 `.vsa` NIAH (`--tier2`, `topk=8`)** | `—` | **`100%` (`24/24 [86.2–100%]`) @ `64k` & `128k`** | Both `OptB_Full` & `OptB_NoMres_R6` hit `24/24` (vs plain-HF `Donor_SWA_W896+Cold`: `8/24`, `p=3e-5` @ 64k; `9/24`, `p=6e-5` @ 128k); `16k_wt_4k` (`n=24`): `11/24` vs Donor `11/24` (`n=12`: `9/12` vs `4/12`); `~22–23 tok/s`, host `~380 MB` @ 64k / `~1,148 MB` @ 128k |
| **1-Needle Passkey (`4k / 16k / 32k`)** | `100% / 100% / 100%` | **`83.3% / 100% / 100%`** | `5.4x` lower peak batch VRAM (`+9,510` vs `+51,768 MB` @32k) |
| **Decode Speed @64k** | `38.9 tok/s` | **`49.3 tok/s`** | **`1.27x` faster** pure neural (`1.92x` @ 2k: `73.2 vs 38.2`); `--tier2` CPU/Disk: `21.9 / 21.6 tok/s` (`20.9 / 18.9` @ 128k) |
| **Live State RAM @64k** | `2,097.12 MB` | **`873.38 MB`** | **`-58.4%` GPU RAM** (`O(1)` neural flat >`32k`; `--tier2` keeps `576–749 MB` GPU + `O(N)` `380–1,148 MB` host/disk) |
| **Cartridge Recall (`.vsa`)** | — | **`100.0% (4/4)`** | Avg route `33.64 ms`, erase residual `0.0` (`hubcheck`: `3/3`) |

> **Component Ablation & Plain-HF Donor Baseline (`16` WikiText-103 `16k` docs + `4` `64k` docs, Wilson 95% CIs):**
>
> | Configuration | `16k` KL `[95% boot]` (`n=16`) | `64k` KL (`n=4`) | `16k_wt_4k` NIAH | `64k` NIAH (`n=24`) | `128k` NIAH (`n=24`) | Notes |
> |---|---:|---:|---:|---:|---:|---|
> | `Window only` (`NoSinks W=512`) | `1.3859 [1.341, 1.433]` | `1.9691` | `0/12` (`0.0%`) | — | — | Sink collapse without first-4 pins |
> | `+Sinks` (`SWA W=512+4`) | `0.1705 [0.156, 0.186]` | `0.2280` | `0/12` (`0.0%`) | — | — | Local window only (`-87.7%` KL vs no sinks) |
> | `+Attractors` (`PureO1 NoMres R6`) | `0.1033 [0.093, 0.115]` | `0.1445` | `0/24` (`0.0%`) | `5/24` (`20.8% [9.2–40.5%]`) | — | Strictly `O(1)` (`169 MiB` @64k), beats `SWA_W896` `0.1192` (`-0.0159`) |
> | `+M_res` (`PureO1 Full`) | `0.1279 [0.116, 0.141]` | `0.1843` | `0/24` (`0.0%`) | `11/24` (`45.8% [27.9–64.9%]`) | — | Cartridge trace `0.0` erase; trades `+2C` ring budget for `M_res` |
> | `+Cold no Tier-2` (`OptB Full` / `NoMres R6`) | `0.0750` / **`0.0622`** | `0.1276` / **`0.1006`** | `4/12` / `2/12` | `18/24` (`75.0% [55.1–88.0%]`) | `15/24` / — | Pure neural cap flat past `32k` (`873 MB`, `49–53 tok/s`) |
> | `+Tier-2` (`OptB Full` / `NoMres R6`) | `0.0750` / **`0.0622`** | `0.1276` / **`0.1006`** | `11/24` / `10/24` (`n=12`: `9/12` / `5/12`) | **`24/24`** (`100% [86.2–100%]`) | **`24/24`** (`100% [86.2–100%]`) | `GSM8K@8192`: `83.5%` (`Full`) / **`86.0%`** (`NoMres R6`) |
> | **Plain HF Donor** (`SWA W=896+Cold+T2`) | `0.0705 [0.063, 0.079]` | `0.1136` | `11/24` (`45.8%`, `n=12`: `4/12`) | `8/24` (`33.3%`, `p=3e-5`) | `9/24` (`37.5%`, `p=6e-5`) | Identical to student-weight `Quest-SWA` on both KL and NIAH |
>
> **Equal-Byte SWA & Tier-2 Controls:** Across 16 independent `16k` docs (`900` KV-equiv/layer = `3.516 MB/layer`), **`OptB_NoMres_R6`** (recommended inference layout) scores **`0.0622`** (`64k`: **`0.1006`**) vs equal-byte plain HF `Donor_SWA_W896+Cold` **`0.0705`** (`64k`: `0.1136`, paired 16-doc diff `-0.0083 [-0.0100, -0.0066]`; `4-doc` `R3–R7` sweep `-10.4%` to `-13.5%`). With optional `--tier2` (`topk=8`), both `OptB_Full` and `OptB_NoMres_R6` reach **`24/24` (`100%`)** on `64k`/`128k` NIAH vs plain HF Donor `8/24` & `9/24` (`p <= 6.1e-5`), while on `16k_wt_4k` (`4k` cold) expanding from `n=12` to `n=24` puts all four Tier-2 systems at `41.7–45.8%` parity (`p=1.0`). Reproduce all CIs and tables via [`build_tables.py`](https://huggingface.co/rikkathree/bolt-qwen3.5-4b/blob/main/build_tables.py) over [`plan_v2_results.json`](https://huggingface.co/rikkathree/bolt-qwen3.5-4b/blob/main/plan_v2_results.json).
>
> **GSM8K Thinking Cap (`2048` vs `8192`):** Under `gsm_max_new=2048`, both `Qwen/Qwen3.5-4B` Donor (`49.50%`, `100/200` truncated) and Bolt-3.1 (`46.50%`, `107/200` truncated, `p=0.461`) were bottlenecked by the `2048`-token reasoning cap (`med_len=2048`). Re-evaluated at `gsm_max_new=8192` on `bolt3.1-qwen3.5-4b.pth`, `OptB_Full` achieves **`83.50% ± 5.14%` (`167/200`, `trunc=32/200`, `med_len=2179`)** and **`OptB_NoMres_R6`** achieves **`86.00% ± 4.81%` (`172/200`, `trunc=25/200`, `med_len=1827`)** vs paired HF Donor **`80.50% ± 5.49%` (`161/200`, `trunc=36/200`, `med_len=2058`)** (`p=0.4408` / `p=0.0895`).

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
# Bolt-3.3 Fast CPU inference server & CPU throughput benchmark:
python -m bolt3 serve --ckpt checkpoints/bolt33_llama32_3b_latest.pth --donor meta-llama/Llama-3.2-3B-Instruct --cpu --cpu-dtype int4 --port 8000
python -m bolt3 cpubench --ckpt checkpoints/bolt33_llama32_3b_latest.pth --donor meta-llama/Llama-3.2-3B-Instruct --dtypes int8,bf16,int4
```

---

## Builds On

Bolt-3 / Bolt-3.1 composes established streaming, KV-merging, delta-rule, min/max block-digest paging, and pretrained attention-retrofit mechanisms (primary-source comparison against 14 papers in [`RELATED_WORK.md`](https://huggingface.co/rikkathree/bolt-qwen3.5-4b/blob/main/RELATED_WORK.md)):
- **Streaming & Attention Sinks:** StreamingLLM
- **KV Merging & Log-Count Compensation:** H2O, ToMe, ZSMerge, SelKV (`2607.16213`), Folding Attention Biases (`2610.36520`)
- **Interval-Bounded Offload & Paging:** ArkVale (NeurIPS 2024), Quest (`2406.10774`), ShadowKV (`2410.21465`), InfiniGen (`2406.19707`)
- **Linear / Delta-Rule & Hybrid Retrofits:** DeltaNet / GatedDeltaNet, Infini-attention, LoLA (`2505.23666`), Zebra-Llama (`2505.17272`), Retrieval-Aware Distillation (`2602.11374`), TPTT (`2506.17671`), LoLCATs, Based, Titans (`2501.00663`)
- **Evicted-Mass Supervision & Overflow Hierarchy:** Tensor Cache (`2605.22884`), IndexMem (`2605.25475`)

> **Verified Novelty Scope:** Individual sub-components have direct prior precedent (`ArkVale` bounded GPU pages + `[min_k, max_k]` bounding-cuboid digests + CPU/disk overflow on unmodified Softmax; `SelKV`/`FoldingBias` log-count logit compensation; `IndexMem++` (`2611.07605`) clustered centroid KV tokens with `log n_r` bias on frozen dense Qwen3 retrofits; `Tensor Cache`/`IndexMem` outer-product write-on-evict + evicted-mass supervision; `LoLA` hybrid/sparse caching). **To our knowledge**, no single prior retrofit combines native `GatedDeltaNet` preservation + online tri-partitioned cosine-merge attractors (`kappa*log(mass)`) + Gershgorin `M_res` (`L_mem` & `0.0`-residual `forget()` cartridges) + sparse Option-B cold-armed layers with `(kmin, kmax)` Tier-2 CPU/disk `.vsa` paging.

---

## Repository Layout

- `bolt3/attention.py` — `Bolt3Attn`, `Bolt3Decoder`, `_Bolt3GraphRunner` (unified CUDA-Graph steady decode across `Bolt3Attn` + `GatedDeltaNet` + cold-armed buckets), and `memorize`/`forget`.
- `bolt3/nn.py` — Shared `RMSNorm` (`weight_offset`), `RMSNormGated`, `GatedDeltaNet`, `RoPE` (`partial_rotary_factor`), `SwiGLUMLP`, `SoftmaxAttn` (teacher replica), and `repeat_kv`.
- `bolt3/model.py` — `Bolt3Block`, `Bolt3LM`, `FP32_KEYS`, and `load_bolt3_checkpoint` (with legacy `.vsa.` key remap).
- `bolt3/inspector.py` — HuggingFace snapshot download, safetensor inspection (incl. `linear_attn.*`, `mtp.*` skip, `packed_q_gate`), and weight mapping.
- `bolt3/profiles.py` — Donor sampling & data-mix profile detection (`reasoning`, `chat`, `base`).
- `bolt3/converter.py` — `convert_donor_model`, Stage-1 attention transfer, Stage-2 KD healing, Stage-3 `onpolicy_distill`, and `scan_checkpoint`.
- `bolt3/cpu_engine.py` — Bolt-3.3 native OpenMP SIMD `Q8_0`/`Q4_0`/`BF16` CPU inference engine, `FusedSwiGLUMLP`, and `benchmark_cpu_model`.
- `bolt3/memory_bank.py` — Disk-backed `.vsa` neural state cartridges (`Bolt3MemoryBank`).
- `bolt3/diagnose.py`, `hubcheck.py`, `benchmark.py`, `server.py`, `tests.py`, `cli.py` — Diagnostics, 7-task + scaling evaluation, OpenAI-compatible serving, and 8-test CPU/CUDA unit suite.
