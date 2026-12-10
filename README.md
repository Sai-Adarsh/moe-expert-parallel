# MoE expert parallel router

## What it is

This C++ router for a mixture of experts compares rowwise and packed dispatch over Unix sockets.

## How to run

Run from the repo root on macOS or Linux with CMake 3.24+ and a C++20 compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/moe_router
```

## Reference

[Routing policies, CPU benchmarks, and CUDA/NCCL setup](docs/reference.md)
