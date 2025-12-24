A minimal CUDA C++ implementation of FlashAttention V1 and V2 with `uv` build system integration.

## Quick Start
```bash
mkdir -p build && cd build
uv run cmake ..
make
cd ..
uv run benchmark.py > result.txt
```
Benchmark results will be saved to `result.txt`.

## Acknowledgement
This project is based on from [flash-attention-minimal](https://github.com/tspeterkim/flash-attention-minimal) by Peter Kim, licensed under the Apache License 2.0.
