# Bolt-3.3 Full Benchmark & Ablation Results

All evaluations below were measured under paired prompts, seeds, and sampling settings on an **NVIDIA RTX PRO 6000 Blackwell** (GPU) and **12–16 CPU threads** (native OpenMP AVX-512F / AVX2+FMA).

---

## 1. `meta-llama/Llama-3.2-3B-Instruct` (`bolt33_llama32_3b_latest.pth`, `24 Pure O(1) + 4 Cold auto4`)

Checkpoint & JSON: [`rikkathree/bolt3.3-llama3.2-3b`](https://huggingface.co/rikkathree/bolt3.3-llama3.2-3b)

![Bolt-3.3 Llama-3.2-3B Results](assets/bolt33_llama32_3b_results.png)

| Metric | HF Donor (`Llama-3.2-3B-Instruct`) | **Bolt-3.3 (`auto4`)** | Notes (`McNemar`) |
|---|---:|---:|---|
| **MMLU** (`n=200`) | `56.00%` | **`54.50%`** | `0/3`, `p=0.250` |
| **ARC-Challenge** (`n=200`) | `43.00%` | **`42.00%`** | `0/2`, `p=0.500` |
| **HellaSwag** (`n=200`) | `60.00%` | **`60.50%`** | `1/0`, `p=1.000` |
| **GSM8K** (`n=200`, `cap=512`) | `83.50%` | **`83.00%`** | `9/10`, `p=1.000` |
| **HumanEval** (`n=164`) | `56.10%` | **`55.49%`** | `1/2`, `p=1.000` |
| **MBPP** (`n=200`) | `43.50%` | **`44.50%`** | `3/1`, `p=0.625` |
| **IFEval** (`n=200`) | `86.00%` | **`87.50%`** | `5/2`, `p=0.453` |
| **7-Task Mean** | `61.16%` | **`61.07%`** | **`-0.09%`** overall (all `p >= 0.250`) |
| **Decode Speed @ 64k** | `39.6 tok/s` | **`55.5 tok/s`** | **`1.40x` faster** |
| **Live State RAM @ 64k** | `7,168.0 MB` | **`1,202.36 MB`** | **`-83.2%` RAM** |
| **Held-Out Val PPL** | `3.74` | **`3.80`** | `1.017x` donor (`KL 0.0259`, `Top1 95.05%`) |

### Native OpenMP AVX-512F / AVX2+FMA CPU Inference (`Llama-3.2-3B-Instruct`, 12–16 Threads)

| CPU Mode | Decode `tok/s` | Prefill `tok/s` | RSS RAM | Parity |
|---|---:|---:|---:|---|
| **`int4` (`Q4_0`, default)** | **`18.96 tok/s`** | **`60.25 tok/s`** | `6,170 MB` | `3.81e-6` vs PyTorch dequant (`cos 0.9945`) |
| **`int8` (`Q8_0`)** | **`14.74 tok/s`** | **`53.83 tok/s`** | `7,511 MB` | `cos 0.99999` vs FP32 |
| **`bf16` (oneDNN)** | **`11.62 tok/s`** | **`64.25 tok/s`** | `9,525 MB` | Unquantized BF16 + `FusedSwiGLUMLP` |

---

## 2. `Qwen/Qwen3.5-4B` (`bolt3.1-qwen3.5-4b.pth`, `24 GDN + 5 Pure O(1) + 3 Cold [11,19,27]`)

Checkpoint & ablation scripts: [`rikkathree/bolt-qwen3.5-4b`](https://huggingface.co/rikkathree/bolt-qwen3.5-4b)

| Metric | HF Donor (`Qwen/Qwen3.5-4B`) | **Bolt-3.1 (`auto3`)** | Notes |
|---|---:|---:|---|
| **MMLU** (`n=200`) | `67.50%` | **`67.00%`** | `p=1.000` |
| **ARC-Challenge** (`n=200`) | `51.50%` | **`51.50%`** | `p=1.000` (exact tie) |
| **HellaSwag** (`n=200`) | `62.00%` | **`61.50%`** | `p=1.000` |
| **GSM8K** (`n=200`, `max_new=8192`) | `80.50%` | **`83.50%`** (`86.00%` `NoMres_R6`) | `+3.00%` / `+5.50%` (`p=0.441` / `0.090`) |
| **HumanEval** (`n=164`) | `80.49%` | **`80.49%`** | `p=1.000` (exact tie) |
| **MBPP** (`n=200`) | `57.00%` | **`55.00%`** | `p=0.125` |
| **IFEval** (`n=200`) | `87.50%` | **`88.00%`** | `p=1.000` |
| **7-Task Mean** | `69.50%` | **`69.57%`** | **`+0.07%`** overall (all `p >= 0.125`) |
| **TruthfulQA `mc1 / mc2`** (`n=817`) | `72.22% / 34.39%` | **`71.73% / 34.15%`** | UK AISI Inspect (`p=0.125 / 0.791`) |
| **Tier-2 `.vsa` NIAH (`64k` / `128k`)** | `8/24 (33.3%)` / `9/24 (37.5%)` *(Donor SWA+Cold+T2)* | **`24/24 (100%)` / `24/24 (100%)`** | `p <= 6.1e-5`; `~22–23 tok/s`, bounded GPU |
| **Decode Speed @ 64k** | `38.9 tok/s` | **`49.3 tok/s`** | **`1.27x` faster** (`1.92x` @ 2k) |
| **Live State RAM @ 64k** | `2,097.12 MB` | **`873.38 MB`** | **`-58.4%` GPU RAM** (`O(1)` neural > 32k) |

### Component Ablations & Equal-Byte Controls (`Qwen/Qwen3.5-4B`, 16 WikiText-103 `16k` + 4 `64k` Docs)

| Configuration | `16k` KL `[95% boot]` | `64k` KL | `64k` NIAH (`n=24`) | `128k` NIAH (`n=24`) |
|---|---:|---:|---:|---:|
| `Window only` (`NoSinks W=512`) | `1.3859 [1.341, 1.433]` | `1.9691` | — | — |
| `+Sinks` (`SWA W=512+4`) | `0.1705 [0.156, 0.186]` | `0.2280` | — | — |
| `+Attractors` (`PureO1 NoMres R6`) | `0.1033 [0.093, 0.115]` | `0.1445` | `5/24 (20.8%)` | — |
| `+M_res` (`PureO1 Full`) | `0.1279 [0.116, 0.141]` | `0.1843` | `11/24 (45.8%)` | — |
| `+Cold no Tier-2` (`OptB Full` / `NoMres R6`) | `0.0750` / **`0.0622`** | `0.1276` / **`0.1006`** | `18/24 (75.0%)` | `15/24 (62.5%)` |
| `+Tier-2` (`OptB Full` / `NoMres R6`) | `0.0750` / **`0.0622`** | `0.1276` / **`0.1006`** | **`24/24 (100%)`** | **`24/24 (100%)`** |
| **Plain HF Donor** (`SWA W=896+Cold+T2`) | `0.0705 [0.063, 0.079]` | `0.1136` | `8/24 (33.3%)` | `9/24 (37.5%)` |

---

## 3. `Qwen/Qwen3-4B` (`bolt3_b_qwen3_4b_latest.pth`, `32 Pure O(1) + 4 Cold [14,19,24,29]`)

Checkpoint: [`rikkathree/bolt-qwen3-4b`](https://huggingface.co/rikkathree/bolt-qwen3-4b)

| Metric | HF Donor (`Qwen/Qwen3-4B`) | **Bolt-3 (`auto4`)** | Notes |
|---|---:|---:|---|
| **MMLU / ARC-C / HellaSwag** (`n=200`) | `69.5% / 54.0% / 52.0%` | **`68.5% / 56.0% / 55.5%`** | all `p >= 0.118` |
| **GSM8K / IFEval** (`n=200`) | `88.0% / 86.5%` | **`90.0% / 87.5%`** | `p = 0.523 / 0.774` |
| **HumanEval / MBPP** | `80.49% / 55.50%` | **`76.22% / 53.50%`** | `p = 0.230 / 0.481` |
| **Decode Speed @ 64k** | `29.6 tok/s` | **`44.0 tok/s`** | **`1.49x` faster** |
| **Live State RAM @ 64k** | `9,216.0 MB` | **`1,186.11 MB`** | **`-87.1%` RAM** |
| **1-Needle NIAH (`2k–16k`)** | — | **`100.0%`** | `4/4` per context |
