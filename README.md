<div align="center">

<img src="docs/hero.svg" alt="Bolt-3.3 Attention — Bounded-State GPU + Native AVX-512F CPU Retrofit for Pretrained LLMs" width="100%" />

<p>
  <a href="https://huggingface.co/rikkathree/bolt-qwen3.5-4b"><img src="https://img.shields.io/badge/HF-Qwen3.5--4B_Hybrid-ff8200?style=flat-square&labelColor=141418" alt="Qwen3.5-4B Checkpoint" /></a>
  <a href="https://huggingface.co/rikkathree/bolt3.3-llama3.2-3b"><img src="https://img.shields.io/badge/HF-Llama3.2--3B_Bolt3.3-00b894?style=flat-square&labelColor=141418" alt="Llama-3.2-3B Checkpoint" /></a>
  <a href="https://huggingface.co/rikkathree/bolt-qwen3-4b"><img src="https://img.shields.io/badge/HF-Qwen3--4B_Full-fa500f?style=flat-square&labelColor=141418" alt="Qwen3-4B Checkpoint" /></a>
  <a href="https://rikka3.github.io/bolt_attention/"><img src="https://img.shields.io/badge/Interactive-Architecture_Walkthrough-ffd93d?style=flat-square&labelColor=141418" alt="Interactive Architecture Walkthrough" /></a>
</p>

<p>
  <strong>Bolt-3.3</strong> retrofits pretrained HuggingFace LLMs (hybrid <code>GatedDeltaNet</code> models like <code>Qwen3.5-4B</code> and dense Transformers like <code>Llama-3.2-3B-Instruct</code> &amp; <code>Qwen3-4B</code>) into <strong>bounded-state</strong> models with <strong>zero unbounded Softmax layers</strong>, <strong>4&times;32-token sub-block Tier-2 paging</strong>, and a <strong>native AVX-512F / AVX2+FMA CPU inference engine</strong>.
</p>

</div>

---

## Headline Results

![Bolt-3.3 Cross-Architecture Retrofit Summary](docs/assets/bolt33_overview_scaling.png)

| Retrofitted Model | 7-Task Mean vs. Donor | 64k State RAM Saved | 64k Decode Speedup | Highlight |
|---|---:|---:|---:|---|
| **[`Qwen3.5-4B`](https://huggingface.co/rikkathree/bolt-qwen3.5-4b)** *(Hybrid GDN + `auto3`)* | **`69.57%`** vs `69.50%` (`+0.07%`) | **`-58.4%`** (`873` vs `2,097 MB`) | **`1.27×`** (`49.3 tok/s`) | **`100%` (`24/24`)** Tier-2 NIAH @ 64k & 128k vs Donor `33–37%` |
| **[`Llama-3.2-3B`](https://huggingface.co/rikkathree/bolt3.3-llama3.2-3b)** *(Non-Qwen `auto4`)* | **`61.07%`** vs `61.16%` (`-0.09%`) | **`-83.2%`** (`1,202` vs `7,168 MB`) | **`1.40×`** (`55.5 tok/s`) | **`18.96 tok/s`** CPU `Q4_0` decode (`60.25` prefill, all `p >= 0.25`) |
| **[`Qwen3-4B`](https://huggingface.co/rikkathree/bolt-qwen3-4b)** *(Dense 36L `auto4`)* | **`69.60%`** vs `69.43%` (`+0.17%`) | **`-87.1%`** (`1,186` vs `9,216 MB`) | **`1.49×`** (`44.0 tok/s`) | **`90.0%`** GSM8K + **`100%`** 1-Needle NIAH (`2k–16k`) |

![Bolt-3.3 Llama-3.2-3B Results](docs/assets/bolt33_llama32_3b_results.png)

> Full per-task tables, McNemar tests, equal-byte component ablations (`NoMres_R6` vs `Donor_SWA`), and Wilson 95% CIs are in **[`docs/RESULTS.md`](docs/RESULTS.md)** and the **[interactive walkthrough](https://rikka3.github.io/bolt_attention/)**.

---

## How Bolt-3.3 Works

1. **Attention Sinks + Local Ring (`n_sinks=4`, `loc_chunks=4..6`):** Exact causal Softmax over the first 4 sink tokens and a circular local ring (`512–768` tokens), executed in-place inside `_Bolt3GraphRunner` CUDA Graphs.
2. **Tri-Partitioned Diversity Attractors (`S = 128`):** Evicted chunks consolidate into `S_hh(64)` heavy-hitters, `S_land(48)` anti-redundant landmarks, and `S_proto(16)` cosine prototypes with `kappa * log(mass)` logit bias—cutting 16k/64k KL by `10.4–13.5%` vs equal-byte sliding-window baselines.
3. **Sparse Option-B Cold Layers + 4×32-Token Sub-Block Tier-2 Paging:** Mid-deep cold layers (`auto3`/`auto4`) cap exact KV at `32,768` tokens (flat `O(1)` past 32k). Optional `--tier2` pages overflow blocks to pinned host RAM or disk `.vsa` files using **4×32-token sub-block `[kmin, kmax]` digests** (`42%` tighter interval volume, `non_blocking=True` H2D DMA) and exact global LogSumExp merge.
4. **Native AVX-512F / AVX2+FMA CPU Engine (`bolt3/cpu_engine.py`):** Auto-compiled OpenMP SIMD split-half `Q4_0` (`18.96 tok/s`) and `Q8_0` (`14.74 tok/s`) kernels + `FusedSwiGLUMLP` (`gate_proj + up_proj` fused into 1 GEMV) + oneDNN `bf16` (`11.62 tok/s`).
5. **`.vsa` Neural State Cartridges (`bolt3/memory_bank.py`):** Gershgorin `M_res` traces + semantic attractor-key signatures enable disk-backed document recall with `0.0` algebraic `forget()` residual.

---

## Quickstart

```bash
# 1. Run full CUDA/CPU unit & parity suite (all 10 tests)
python -m bolt3 test

# 2. Convert & heal any HuggingFace Transformer (hybrid or dense)
python -m bolt3 convert --donor meta-llama/Llama-3.2-3B-Instruct --out checkpoints/bolt33_init.pth --cold-layers auto4
python -m bolt3 heal --ckpt checkpoints/bolt33_init.pth --donor meta-llama/Llama-3.2-3B-Instruct \
  --work checkpoints --out-prefix bolt33_llama32_3b --tokens 8000000 --bs 8 --lr 6e-5 --kd 1.0 \
  --freeze-mlp --highspeed --evict-loss 0.5 --mres-tbptt 0

# 3. Benchmark (GPU 7-task + 64k scaling, or native CPU tok/s)
python -m bolt3 benchmark --ckpt checkpoints/bolt33_llama32_3b_latest.pth --donor meta-llama/Llama-3.2-3B-Instruct
python -m bolt3 cpubench  --ckpt checkpoints/bolt33_llama32_3b_latest.pth --dtypes int4,int8,bf16

# 4. Serve OpenAI-compatible API (GPU with Tier-2 paging, or fast CPU mode)
python -m bolt3 serve --ckpt checkpoints/bolt3.1-qwen3.5-4b.pth --donor Qwen/Qwen3.5-4B --tier2 --port 8000
python -m bolt3 serve --ckpt checkpoints/bolt33_llama32_3b_latest.pth --donor meta-llama/Llama-3.2-3B-Instruct --cpu --cpu-dtype int4 --port 8000
```

---

## Builds On & Repository Layout

Bolt-3.3 composes established streaming, KV-merging, delta-rule, min/max block-digest paging, and attention-retrofit methods (StreamingLLM, H2O, ToMe/SelKV, ArkVale, Quest, ShadowKV, InfiniGen, GatedDeltaNet, Infini-attention, LoLA, LoLCATs, Tensor Cache, IndexMem/IndexMem++ — full 14-paper audit in [`RELATED_WORK.md`](https://huggingface.co/rikkathree/bolt-qwen3.5-4b/blob/main/RELATED_WORK.md)).

- `bolt3/attention.py` — `Bolt3Attn`, `Bolt3Decoder`, `_Bolt3GraphRunner`, 4×32 sub-block digests, pinned `_Tier2BlockStore`.
- `bolt3/cpu_engine.py` — Native OpenMP AVX-512F / AVX2+FMA `Q4_0`/`Q8_0`/`BF16` CPU engine + `FusedSwiGLUMLP`.
- `bolt3/converter.py`, `inspector.py`, `model.py`, `nn.py`, `profiles.py` — Donor conversion, hybrid `GatedDeltaNet` preservation, Stage-1/2/3 KD healing.
- `bolt3/memory_bank.py`, `benchmark.py`, `diagnose.py`, `hubcheck.py`, `server.py`, `tests.py`, `cli.py` — `.vsa` cartridges, evals, API server, and CLI.
- `docs/` — Interactive GitHub Pages walkthrough, [`docs/RESULTS.md`](docs/RESULTS.md), and benchmark figures in `docs/assets/`.
