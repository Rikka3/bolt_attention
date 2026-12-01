"""Bolt-3.3 High-Speed CPU Inference Engine (`bolt3.cpu_engine`).

Provides:
- Auto-compiled C++/OpenMP SIMD (`-O3 -march=native -fopenmp`) weight-only Q4_0
  (group-32 INT4) and Q8_0 (group-32 INT8) GEMV/GEMM kernels with zero-copy
  `ctypes` dispatch and automatic pure-PyTorch fallback.
- Fused `gate_proj + up_proj` SwiGLU MLP execution (`FusedSwiGLUMLP`) to halve
  input bandwidth and dispatch overhead during single-token CPU decode.
- Layerwise low-RAM conversion (`optimize_model_for_cpu`) and CPU throughput
  benchmarking (`benchmark_cpu_model`).
"""
from __future__ import annotations

import ctypes
import gc
import hashlib
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .nn import SwiGLUMLP

_CPP_SOURCE = r"""
#include <cstdint>
#include <cmath>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

extern "C" {

void bolt3_set_omp_threads(int n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
#endif
}

static inline float dot_q8_row(
    const int8_t* __restrict__ w_row,
    const float* __restrict__ s_row,
    const float* __restrict__ x,
    int n_groups, int G
) {
#if defined(__AVX512F__)
    if (G == 32) {
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        for (int g = 0; g < n_groups; ++g) {
            const int8_t* wg = w_row + (int64_t)g * 32;
            const float* xg = x + (int64_t)g * 32;
            __m512 sc = _mm512_set1_ps(s_row[g]);
            __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)wg)));
            __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(wg + 16))));
            __m512 x0 = _mm512_loadu_ps(xg);
            __m512 x1 = _mm512_loadu_ps(xg + 16);
            acc0 = _mm512_fmadd_ps(_mm512_mul_ps(w0, x0), sc, acc0);
            acc1 = _mm512_fmadd_ps(_mm512_mul_ps(w1, x1), sc, acc1);
        }
        return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    if (G == 32) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (int g = 0; g < n_groups; ++g) {
            const int8_t* wg = w_row + (int64_t)g * 32;
            const float* xg = x + (int64_t)g * 32;
            __m256 sc = _mm256_set1_ps(s_row[g]);
            __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(wg + 0))));
            __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(wg + 8))));
            __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(wg + 16))));
            __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(wg + 24))));
            __m256 s0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xg + 0), _mm256_mul_ps(w1, _mm256_loadu_ps(xg + 8)));
            __m256 s1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xg + 16), _mm256_mul_ps(w3, _mm256_loadu_ps(xg + 24)));
            acc0 = _mm256_fmadd_ps(s0, sc, acc0);
            acc1 = _mm256_fmadd_ps(s1, sc, acc1);
        }
        __m256 sum = _mm256_add_ps(acc0, acc1);
        __m128 lo = _mm256_castps256_ps128(sum);
        __m128 hi = _mm256_extractf128_ps(sum, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        return _mm_cvtss_f32(s4);
    }
#endif
    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const int8_t* __restrict__ wg = w_row + (int64_t)g * G;
        const float* __restrict__ xg = x + (int64_t)g * G;
        float gsum = 0.0f;
        #pragma omp simd reduction(+:gsum)
        for (int i = 0; i < G; ++i) {
            gsum += (float)wg[i] * xg[i];
        }
        acc += gsum * s_row[g];
    }
    return acc;
}

static inline float dot_q4_row(
    const uint8_t* __restrict__ w_row,
    const float* __restrict__ s_row,
    const float* __restrict__ x,
    int n_groups, int G
) {
#if defined(__AVX512F__)
    if (G == 32) {
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m128i bias8 = _mm_set1_epi8(8);
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t* wg = w_row + (int64_t)g * 16;
            const float* xg = x + (int64_t)g * 32;
            __m128i packed = _mm_loadu_si128((const __m128i*)wg);
            __m128i lo8 = _mm_sub_epi8(_mm_and_si128(packed, mask0f), bias8);
            __m128i hi8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask0f), bias8);
            __m512 sc = _mm512_set1_ps(s_row[g]);
            __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo8));
            __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi8));
            acc0 = _mm512_fmadd_ps(_mm512_mul_ps(w0, _mm512_loadu_ps(xg)), sc, acc0);
            acc1 = _mm512_fmadd_ps(_mm512_mul_ps(w1, _mm512_loadu_ps(xg + 16)), sc, acc1);
        }
        return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    if (G == 32) {
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m128i bias8 = _mm_set1_epi8(8);
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t* wg = w_row + (int64_t)g * 16;
            const float* xg = x + (int64_t)g * 32;
            __m128i packed = _mm_loadu_si128((const __m128i*)wg);
            __m128i lo8 = _mm_sub_epi8(_mm_and_si128(packed, mask0f), bias8);
            __m128i hi8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask0f), bias8);
            __m256 sc = _mm256_set1_ps(s_row[g]);
            __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo8));
            __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo8, 8)));
            __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi8));
            __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi8, 8)));
            __m256 s0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xg + 0), _mm256_mul_ps(w1, _mm256_loadu_ps(xg + 8)));
            __m256 s1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xg + 16), _mm256_mul_ps(w3, _mm256_loadu_ps(xg + 24)));
            acc0 = _mm256_fmadd_ps(s0, sc, acc0);
            acc1 = _mm256_fmadd_ps(s1, sc, acc1);
        }
        __m256 sum = _mm256_add_ps(acc0, acc1);
        __m128 lo = _mm256_castps256_ps128(sum);
        __m128 hi = _mm256_extractf128_ps(sum, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        return _mm_cvtss_f32(s4);
    }
#endif
    const int half_G = G >> 1;
    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const uint8_t* __restrict__ wg = w_row + (int64_t)g * half_G;
        const float* __restrict__ xg = x + (int64_t)g * G;
        const float* __restrict__ xg_hi = xg + half_G;
        float gsum = 0.0f;
        #pragma omp simd reduction(+:gsum)
        for (int j = 0; j < half_G; ++j) {
            uint8_t byte = wg[j];
            float w0 = (float)((int)(byte & 0x0Fu) - 8);
            float w1 = (float)((int)(byte >> 4) - 8);
            gsum += w0 * xg[j] + w1 * xg_hi[j];
        }
        acc += gsum * s_row[g];
    }
    return acc;
}

void bolt3_gemm_q8_0(
    const int8_t* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ X,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int N, int M, int K, int G
) {
    const int n_groups = K / G;
    if (N == 1) {
        #pragma omp parallel for schedule(static)
        for (int m = 0; m < M; ++m) {
            float acc = dot_q8_row(W + (int64_t)m * K, scales + (int64_t)m * n_groups, X, n_groups, G);
            Y[m] = bias ? (acc + bias[m]) : acc;
        }
    } else {
        const int M4 = M & ~3;
        #pragma omp parallel for schedule(static)
        for (int mb = 0; mb < M4; mb += 4) {
            for (int n = 0; n < N; ++n) {
                const float* xn = X + (int64_t)n * K;
                float* yn = Y + (int64_t)n * M + mb;
                for (int r = 0; r < 4; ++r) {
                    int m = mb + r;
                    float acc = dot_q8_row(W + (int64_t)m * K, scales + (int64_t)m * n_groups, xn, n_groups, G);
                    yn[r] = bias ? (acc + bias[m]) : acc;
                }
            }
        }
        for (int m = M4; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = dot_q8_row(W + (int64_t)m * K, scales + (int64_t)m * n_groups, X + (int64_t)n * K, n_groups, G);
                Y[(int64_t)n * M + m] = bias ? (acc + bias[m]) : acc;
            }
        }
    }
}

void bolt3_gemm_q4_0(
    const uint8_t* __restrict__ Wp,
    const float* __restrict__ scales,
    const float* __restrict__ X,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int N, int M, int K, int G
) {
    const int n_groups = K / G;
    const int half_K = K >> 1;
    if (N == 1) {
        #pragma omp parallel for schedule(static)
        for (int m = 0; m < M; ++m) {
            float acc = dot_q4_row(Wp + (int64_t)m * half_K, scales + (int64_t)m * n_groups, X, n_groups, G);
            Y[m] = bias ? (acc + bias[m]) : acc;
        }
    } else {
        // 4xM cache-blocked prefill tiling: share X[n] in L1 across 4 output rows
        const int M4 = M & ~3;
        #pragma omp parallel for schedule(static)
        for (int mb = 0; mb < M4; mb += 4) {
            for (int n = 0; n < N; ++n) {
                const float* xn = X + (int64_t)n * K;
                float* yn = Y + (int64_t)n * M + mb;
                for (int r = 0; r < 4; ++r) {
                    int m = mb + r;
                    float acc = dot_q4_row(Wp + (int64_t)m * half_K, scales + (int64_t)m * n_groups, xn, n_groups, G);
                    yn[r] = bias ? (acc + bias[m]) : acc;
                }
            }
        }
        for (int m = M4; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = dot_q4_row(Wp + (int64_t)m * half_K, scales + (int64_t)m * n_groups, X + (int64_t)n * K, n_groups, G);
                Y[(int64_t)n * M + m] = bias ? (acc + bias[m]) : acc;
            }
        }
    }
}

} // extern "C"
"""

_NATIVE_LIB = None
_NATIVE_TRIED = False


def _load_native_cpu_lib():
    """Compile (once, cached) and load the native OpenMP SIMD CPU GEMV library."""
    global _NATIVE_LIB, _NATIVE_TRIED
    if _NATIVE_TRIED:
        return _NATIVE_LIB
    _NATIVE_TRIED = True

    if platform.system() == "Windows":
        return None

    sig = hashlib.sha256((_CPP_SOURCE + platform.machine()).encode("utf-8")).hexdigest()[:12]
    cache_dir = Path(os.environ.get("BOLT3_CACHE_DIR", Path.home() / ".cache" / "bolt3"))
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        cache_dir = Path(tempfile.gettempdir()) / "bolt3_cpu_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

    so_path = cache_dir / f"libbolt3_cpu_{sig}.so"
    if not so_path.exists():
        cpp_path = cache_dir / f"bolt3_cpu_{sig}.cpp"
        tmp_so = cache_dir / f"libbolt3_cpu_{sig}.{os.getpid()}.tmp.so"
        cpp_path.write_text(_CPP_SOURCE, encoding="utf-8")
        cmd = [
            "g++",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-ffast-math",
            "-funroll-loops",
            "-shared",
            "-fPIC",
            str(cpp_path),
            "-o",
            str(tmp_so),
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if r.returncode != 0:
                return None
            os.replace(tmp_so, so_path)
        except Exception:
            if tmp_so.exists():
                tmp_so.unlink(missing_ok=True)
            return None

    try:
        lib = ctypes.CDLL(str(so_path))
        lib.bolt3_set_omp_threads.argtypes = [ctypes.c_int]
        lib.bolt3_set_omp_threads.restype = None

        lib.bolt3_gemm_q8_0.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.bolt3_gemm_q8_0.restype = None

        lib.bolt3_gemm_q4_0.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.bolt3_gemm_q4_0.restype = None
        _NATIVE_LIB = lib
    except Exception:
        _NATIVE_LIB = None
    return _NATIVE_LIB


def configure_cpu_threads(num_threads: int | None = None) -> int:
    """Configure optimal OpenMP and PyTorch thread counts for CPU decode."""
    avail = os.cpu_count() or 4
    if num_threads is None or num_threads <= 0:
        # Leave 1-2 cores for OS on large servers; use all cores on <= 8-core machines
        n = avail if avail <= 8 else max(4, min(avail, 16))
    else:
        n = max(1, int(num_threads))
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    lib = _load_native_cpu_lib()
    if lib is not None:
        lib.bolt3_set_omp_threads(n)
    return n


def _pack_q8_0(weight: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Quantize `[M, K]` weight into groupwise symmetric INT8 `(qweight, scales, pad_k)`."""
    w = weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
    M, K = w.shape
    rem = K % group_size
    pad_k = (group_size - rem) if rem else 0
    if pad_k:
        w = F.pad(w, (0, pad_k))
    Kp = K + pad_k
    wg = w.view(M, Kp // group_size, group_size)
    amax = wg.abs().amax(dim=-1)
    scales = (amax / 127.0).clamp_min(1e-8).contiguous()
    qw = torch.round(wg / scales.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).reshape(M, Kp).contiguous()
    return qw, scales, pad_k


def _pack_q4_0(weight: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Quantize `[M, K]` weight into groupwise packed signed INT4 `(qweight_u8, scales, pad_k)`."""
    assert group_size % 2 == 0
    w = weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
    M, K = w.shape
    rem = K % group_size
    pad_k = (group_size - rem) if rem else 0
    if pad_k:
        w = F.pad(w, (0, pad_k))
    Kp = K + pad_k
    wg = w.view(M, Kp // group_size, group_size)
    amax = wg.abs().amax(dim=-1)
    scales = (amax / 7.0).clamp_min(1e-8).contiguous()
    q = (torch.round(wg / scales.unsqueeze(-1)).clamp(-8, 7).to(torch.int16) + 8).to(torch.uint8)
    half_g = group_size // 2
    packed = (q[..., :half_g] | (q[..., half_g:] << 4)).reshape(M, Kp // 2).contiguous()
    return packed, scales, pad_k


class Bolt3CPULinear(nn.Module):
    """Fast CPU linear layer supporting native OpenMP Q4_0, Q8_0, BF16, and FP32."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        mode: str = "int4",
        group_size: int = 32,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.mode = mode.lower()
        self.group_size = int(group_size)
        self.pad_k = 0
        self._bias_f32: torch.Tensor | None = None

        if bias is not None:
            b_cpu = bias.detach().to(device="cpu", dtype=torch.float32).contiguous()
            self.register_buffer("bias", b_cpu)
        else:
            self.register_buffer("bias", None)

        if self.mode == "int4":
            qw, sc, pad_k = _pack_q4_0(weight, group_size=self.group_size)
            self.pad_k = pad_k
            self.register_buffer("qweight", qw)
            self.register_buffer("scales", sc)
        elif self.mode == "int8":
            qw, sc, pad_k = _pack_q8_0(weight, group_size=self.group_size)
            self.pad_k = pad_k
            self.register_buffer("qweight", qw)
            self.register_buffer("scales", sc)
        elif self.mode == "bf16":
            self.register_buffer("weight", weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous())
        else:
            self.register_buffer("weight", weight.detach().to(device="cpu", dtype=torch.float32).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        orig_dtype = x.dtype

        if self.mode == "bf16":
            xb = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
            b = self.bias.to(torch.bfloat16) if self.bias is not None else None
            out = F.linear(xb, self.weight, b)
            return out if out.dtype == orig_dtype else out.to(orig_dtype)

        if self.mode == "fp32":
            xf = x if x.dtype == torch.float32 else x.float()
            out = F.linear(xf, self.weight, self.bias)
            return out if out.dtype == orig_dtype else out.to(orig_dtype)

        x2 = x.reshape(-1, self.in_features)
        xf = x2.float().contiguous() if (x2.dtype != torch.float32 or not x2.is_contiguous()) else x2
        if self.pad_k:
            xf = F.pad(xf, (0, self.pad_k)).contiguous()
        N = xf.shape[0]
        Kp = xf.shape[1]

        lib = _load_native_cpu_lib()
        if lib is not None:
            y = torch.empty(N, self.out_features, dtype=torch.float32)
            b_ptr = self.bias.data_ptr() if self.bias is not None else 0
            if self.mode == "int4":
                lib.bolt3_gemm_q4_0(
                    self.qweight.data_ptr(),
                    self.scales.data_ptr(),
                    xf.data_ptr(),
                    b_ptr,
                    y.data_ptr(),
                    N,
                    self.out_features,
                    Kp,
                    self.group_size,
                )
            else:
                lib.bolt3_gemm_q8_0(
                    self.qweight.data_ptr(),
                    self.scales.data_ptr(),
                    xf.data_ptr(),
                    b_ptr,
                    y.data_ptr(),
                    N,
                    self.out_features,
                    Kp,
                    self.group_size,
                )
            out = y.reshape(*orig_shape, self.out_features)
            return out if out.dtype == orig_dtype else out.to(orig_dtype)

        # Pure-PyTorch fallback if g++ is unavailable
        M = self.out_features
        n_groups = Kp // self.group_size
        if self.mode == "int4":
            half_g = self.group_size // 2
            qw_g = self.qweight.view(M, n_groups, half_g)
            lo = (qw_g & 0x0F).to(torch.int16) - 8
            hi = (qw_g >> 4).to(torch.int16) - 8
            w_int = torch.cat((lo, hi), dim=-1).float()
        else:
            w_int = self.qweight.view(M, n_groups, self.group_size).float()
        w_deq = (w_int * self.scales.unsqueeze(-1)).reshape(M, Kp)
        out = F.linear(xf, w_deq, self.bias).reshape(*orig_shape, M)
        return out if out.dtype == orig_dtype else out.to(orig_dtype)


class FusedSwiGLUMLP(nn.Module):
    """Fuses `gate_proj` and `up_proj` into one CPU GEMV to halve input reads & dispatch."""

    def __init__(self, mlp: SwiGLUMLP, mode: str = "int4", group_size: int = 32):
        super().__init__()
        self.hidden_act = mlp.hidden_act
        self.inter = mlp.gate_proj.out_features
        w_gu = torch.cat([mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach()], dim=0)
        self.gate_up_proj = Bolt3CPULinear(
            mlp.gate_proj.in_features,
            2 * self.inter,
            w_gu,
            bias=None,
            mode=mode,
            group_size=group_size,
        )
        del w_gu
        self.down_proj = Bolt3CPULinear(
            mlp.down_proj.in_features,
            mlp.down_proj.out_features,
            mlp.down_proj.weight.detach(),
            bias=None,
            mode=mode,
            group_size=group_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = self.gate_up_proj(x)
        g, u = gu[..., : self.inter], gu[..., self.inter :]
        if self.hidden_act in ("gelu_pytorch_tanh", "gelu_new"):
            act = F.gelu(g, approximate="tanh")
        elif self.hidden_act == "gelu":
            act = F.gelu(g)
        else:
            act = F.silu(g)
        return self.down_proj(act * u)


def _replace_linears_recursive(module: nn.Module, mode: str, group_size: int):
    for name, child in list(module.named_children()):
        if isinstance(child, Bolt3CPULinear):
            continue
        if isinstance(child, nn.Linear):
            rep = Bolt3CPULinear(
                child.in_features,
                child.out_features,
                child.weight.detach(),
                bias=(child.bias.detach() if child.bias is not None else None),
                mode=mode,
                group_size=group_size,
            )
            setattr(module, name, rep)
        else:
            _replace_linears_recursive(child, mode, group_size)


def optimize_model_for_cpu(
    model: nn.Module,
    dtype: str = "int4",
    num_threads: int | None = None,
    fuse_mlp: bool = True,
    group_size: int = 32,
) -> tuple[nn.Module, dict]:
    """Convert a Bolt3LM in-place into a fast, low-RAM CPU inference model."""
    mode = dtype.lower()
    if mode not in ("int4", "int8", "bf16", "fp32"):
        raise ValueError(f"Unsupported CPU dtype '{dtype}'. Choose from int4, int8, bf16, fp32.")

    t0 = time.perf_counter()
    n_threads = configure_cpu_threads(num_threads)
    native_ok = _load_native_cpu_lib() is not None

    # Keep embed_tokens compact in BF16 (cast lookup output to FP32)
    if hasattr(model, "embed_tokens"):
        model.embed_tokens.weight.data = model.embed_tokens.weight.data.to(device="cpu", dtype=torch.bfloat16).contiguous()
        model.embed_tokens.register_forward_hook(lambda _m, _in, out: out.float())
    if hasattr(model, "norm"):
        model.norm.float()

    # Keep lm_head at >= int8 when model is int4 to protect logit accuracy
    head_mode = "int8" if mode == "int4" else mode
    if hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Linear):
        w_h = model.lm_head.weight.detach()
        b_h = model.lm_head.bias.detach() if model.lm_head.bias is not None else None
        model.lm_head = Bolt3CPULinear(
            model.lm_head.in_features,
            model.lm_head.out_features,
            w_h,
            bias=b_h,
            mode=head_mode,
            group_size=group_size,
        )
        del w_h, b_h
        gc.collect()

    n_fused_mlp = 0
    if hasattr(model, "blocks"):
        for li in range(len(model.blocks)):
            blk = model.blocks[li].to(device="cpu")
            # Keep norms & small Bolt-3 scalar gates in float32 for CPU speed/precision
            for sub_name in ("norm1", "norm2", "post_attn_norm", "post_mlp_norm"):
                sub_m = getattr(blk, sub_name, None)
                if sub_m is not None:
                    sub_m.float()
            if fuse_mlp and isinstance(getattr(blk, "mlp", None), SwiGLUMLP):
                blk.mlp = FusedSwiGLUMLP(blk.mlp, mode=mode, group_size=group_size)
                n_fused_mlp += 1
            if hasattr(blk, "attn"):
                blk.attn.float()
                _replace_linears_recursive(blk.attn, mode=mode, group_size=group_size)
            if not fuse_mlp and hasattr(blk, "mlp"):
                _replace_linears_recursive(blk.mlp, mode=mode, group_size=group_size)
            model.blocks[li] = blk
            if li % 4 == 3:
                gc.collect()

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    model.eval()
    elapsed = time.perf_counter() - t0
    info = {
        "mode": mode,
        "lm_head_mode": head_mode,
        "threads": n_threads,
        "native_openmp_simd": native_ok,
        "fused_mlps": n_fused_mlp,
        "convert_sec": round(elapsed, 2),
    }
    return model, info


def _rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


@torch.no_grad()
def benchmark_cpu_model(
    ckpt_path: str,
    donor_id: str | None = None,
    dtypes: tuple[str, ...] = ("int4", "int8"),
    prompt_len: int = 128,
    gen_tokens: int = 32,
    num_threads: int | None = None,
    disable_mres: bool = True,
    loc_chunks: int = 6,
) -> list[dict]:
    """Benchmark Bolt-3.3 CPU inference speed (prefill & decode tok/s) and RSS RAM."""
    from .attention import Bolt3Decoder, configure_bolt3_eval
    from .model import load_bolt3_checkpoint

    results: list[dict] = []
    for dt in dtypes:
        gc.collect()
        model, cfg, _, _, _ = load_bolt3_checkpoint(
            ckpt_path, device=torch.device("cpu"), donor_override=donor_id, eval_mode=True
        )
        configure_bolt3_eval(model, disable_mres=disable_mres, loc_chunks=loc_chunks)
        model, info = optimize_model_for_cpu(model, dtype=dt, num_threads=num_threads, fuse_mlp=True)
        rss_after_load = _rss_mb()

        dec = Bolt3Decoder(model)
        vocab = int(cfg["vocab_size"])
        ids = torch.randint(10, min(vocab, 32000), (1, prompt_len), dtype=torch.long)

        # Warmup 2 tokens
        states, kv = dec.blank_state(model, 1, torch.device("cpu"), max_kv_len=prompt_len + gen_tokens + 16)
        logits, states, kv = dec.step(ids[:, :8], 0, states, kv)
        _ = dec.step(logits[:, -1:].argmax(dim=-1), 8, states, kv)
        dec.reset_state(states, kv)

        # Timed prefill
        t_p0 = time.perf_counter()
        logits, states, kv = dec.step(ids, 0, states, kv)
        t_prefill = time.perf_counter() - t_p0
        nxt = logits[:, -1:].argmax(dim=-1)

        # Timed steady single-token decode
        t_d0 = time.perf_counter()
        pos = prompt_len
        for _ in range(gen_tokens):
            logits, states, kv = dec.step(nxt, pos, states, kv)
            nxt = logits[:, -1:].argmax(dim=-1)
            pos += 1
        t_decode = time.perf_counter() - t_d0
        rss_peak = _rss_mb()

        row = {
            "dtype": dt,
            "threads": info["threads"],
            "native_simd": info["native_openmp_simd"],
            "fused_mlps": info["fused_mlps"],
            "rss_mb": round(max(rss_after_load, rss_peak), 1),
            "prefill_tok_s": round(prompt_len / max(t_prefill, 1e-6), 2),
            "decode_tok_s": round(gen_tokens / max(t_decode, 1e-6), 2),
        }
        print(
            f"[bolt3-cpubench] dtype={dt:<4s} threads={row['threads']} native={row['native_simd']} "
            f"RSS={row['rss_mb']:.1f} MB | prefill={row['prefill_tok_s']:.2f} tok/s | decode={row['decode_tok_s']:.2f} tok/s"
        )
        results.append(row)
        dec.close()
        del dec, states, kv, model
        gc.collect()
    return results
