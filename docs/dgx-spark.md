# Linux aarch64 and NVIDIA DGX Spark (ggml-cuda)

The released CUDA wheel is x86-64 only: its `.pte` checkpoints are AOTInductor exports whose
host code targets x86-64, and the NVFP4 variants carry SM120 kernels only. On Linux aarch64
hosts such as NVIDIA DGX Spark (GB10, compute capability 12.1), build the worker from source
with ExecuTorch's native engine and ggml's CUDA backend instead. It serves the same `.ptn`
export as the ROCm build (`native-int4`, with DFlash2 and Q4_1 KV), which carries no host
code for one CPU architecture.

## Prerequisites

- Linux aarch64 (or x86-64) with an NVIDIA driver and a CUDA 12.8+ or 13.x toolkit that
  knows your GPU (CUDA 13.0 on DGX OS works for GB10). The worker loads the CUDA runtime
  libraries (`libcudart`, `libcublas`, `libcublasLt`) from the toolkit at run time.
- Git, CMake 3.26+, Make or Ninja, a C++ toolchain, `patchelf`, and libzip (Ubuntu:
  `libzip-dev zipcmp zipmerge ziptool`; its CMake package refers to the tools).
- PyTorch 2.15.0 for ExecuTorch's code generation only. The CPU wheel is enough:
  `uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0`.

## Build

From the repository root:

```sh
git submodule sync -- third-party/executorch
git submodule update --init -- third-party/executorch
uv pip install "setuptools>=77" "wheel>=0.45" pyyaml
export MUSE_INFERENCE_NATIVE_BACKEND=ggml-cuda
export MUSE_INFERENCE_CUDA_ARCHITECTURES=121   # GB10; "native" (the default) uses the build host's GPUs
uv pip install --no-build-isolation -e .
```

`MUSE_INFERENCE_LIBZIP_DIR` may name the CMake package of another libzip. On aarch64 the
build compiles one ggml CPU module for the build host (ggml's arm64 variant list includes
armv9.2+SME, which GCC 13 cannot compile); the GPU does the serving.

## Serve

```sh
muse-inference pull glimmer      # selects native-int4 on linux-aarch64
muse-inference serve
```

or with a local copy: `muse-inference serve --model native-int4/model.ptn`.
