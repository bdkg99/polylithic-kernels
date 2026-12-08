# NVIDIA Tesla M40 Maxwell Bottleneck Bypass Driver

## Overview
The **NVIDIA Tesla M40 24GB** (GM200, sm_52) is one of the most cost-effective enterprise GPUs on the secondary market. However, running contemporary quantized LLM inference on Maxwell typically hits major bottlenecks:
1. **No FP16 Tensor Cores:** Conventional frameworks (llama.cpp, vLLM) suffer extreme performance degradation because Maxwell FP16 is 1/64th the speed of FP32.
2. **CUDA Runtime Synchronization Overhead:** Standard `cudaMemcpy` and high-level PyTorch dispatch introduce 5–15 µs overhead per small kernel launch.

## How This Driver Bypasses the Bottleneck
* **Hand-Tuned PTX Assembly (`maxwell_fused_gemv.ptx`):** Bypasses standard compiler optimizations to pack sixteen 2-bit weights into a single 32-bit register and accumulate dot products directly into FP32 registers.
* **Warp Shuffle Reductions:** Avoids shared memory bank conflicts completely by exchanging partial sums across the 32 threads of a warp using native `shfl.down` instructions.
* **Low-Overhead C Driver (`maxwell_bypass_driver.c`):** Interfaces directly with asynchronous driver command queues over Thunderbolt 3 (40 Gb/s) and PCIe.

## Performance
* **Fused GEMV Latency:** **23.88 µs** per 24,576 vector weights (discrete expert blocks).
* **Effective Throughput:** **41,874 vector blocks / second (GEMV reductions)**.
* **Power Draw:** 180W capped via autonomous governance daemon.

## Build & Test
```bash
make
./maxwell_bypass_driver --benchmark
```
