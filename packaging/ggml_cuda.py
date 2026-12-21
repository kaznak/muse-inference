# SPDX-License-Identifier: Apache-2.0

"""Pins and choices of the ggml-cuda build, kept in one place.

The ggml-cuda build compiles ExecuTorch's native engine with ggml's CUDA backend and serves
.ptn exports, like the ROCm build does with HIP. Unlike the AOTInductor .pte exports, a .ptn
carries no host code for one CPU architecture, so the same export runs on linux-aarch64
hosts such as NVIDIA DGX Spark (GB10, sm_121) as well as on x86-64.
"""

BACKEND = "ggml-cuda"
LOCAL_VERSION = "ggmlcuda"
# CMAKE_CUDA_ARCHITECTURES for ggml's CUDA backend (MUSE_INFERENCE_CUDA_ARCHITECTURES
# overrides). "native" compiles for the GPUs of the build host.
CUDA_ARCHITECTURES = "native"
# ggml loads its backends at run time from the worker's directory.
MODULE_PATTERNS = ("libggml-cpu*.so", "libggml-cuda.so")
CUDA_MODULE = "libggml-cuda.so"
# The CUDA runtime libraries ggml-cuda links come from the host's CUDA toolkit, like the
# driver, and are not bundled (cuBLAS alone is several hundred megabytes).
CUDA_RUNTIME_LIBRARIES = frozenset(
    {"libcuda.so.1", "libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13"}
)
