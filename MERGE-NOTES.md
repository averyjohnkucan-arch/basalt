# Merged Basalt engine fork

Base: jesdga95/basalt commit 0a603b5 (has Qwen4/Flash-Next support, DFlash2/MTP, per-request writer edit).

Added on top:
- Q8_0 AVX-VNNI-INT8 CPU dot dispatch (CMake + ggml table + runtime probe).

Not yet ported from the DSH 0.6.2 patch:
- DeepSeek V4.1 Flash control vector on the residual stream.
- External Engram GGUF (`--deepseek-engram-gguf`); the pack's embedded Engram is used.

Build:
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all -DCMAKE_CUDA_ARCHITECTURES=120a -DBUILD_TESTING=OFF
  cmake --build build -j 20
