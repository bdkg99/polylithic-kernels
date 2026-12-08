# polylithic-kernels

Bare-metal **Maxwell/Kepler fused 2-bit PTX `GEMV` kernels**, **PLX Peer-to-Peer (`P2P`) dual-die DMA**, and **Intel Xeon Phi Knights Corner (`KNC`) physical PCIe `BAR` `mmap` + 512-bit `IMCI` assembly**, accompanying [Polylithic Working Paper 02](https://polylithic.io/papers/paper_02_revitalizing_knights_corner_xeon_phi.html).

* **Research notes & papers:** https://polylithic.io/
* **Companion signaling benchmark:** https://github.com/bdkg99/polylithic-signaling-bench

---

## Included Suites

1. **`nvidia_maxwell_bypass/` — Fused 2-Bit `GEMV` in Maxwell PTX (`sm_52` -> Ampere+ JIT)**
   * `maxwell_fused_gemv.ptx`: Unpacks 16 two-bit weights per 32-bit `uint32` load inside registers using PTX `bfe.u32` (offsets `0, 2, ..., 30`), applies per-row FP32 `scale` and `bias`, and accumulates directly via `fma.rn.f32` without materializing intermediate FP16/FP32 weight tensors in global memory.
   * `maxwell_bypass_driver.c`: Zero-dependency C11 CUDA Driver API harness (`dlopen("libcuda.so.1")` — compiles with plain `gcc`/`clang`, no `nvcc` required). Runs warmup + `1,000` `cuEventRecord`-timed launches on a `24,576`-weight (`96 x 256`, `6,144 B` packed) micro-card slice (`23.88 us` on Tesla M40 `GM200`, `4.73 us` on RTX 3060 `GA106`) and asserts exact FP32 CPU reference parity (`0.000e+00` max error). Falls back cleanly to bit-exact CPU verification when run without an NVIDIA GPU.

2. **`nvidia_kepler_k80/` — Dual-GK210 PLX Peer-to-Peer (`P2P`) DMA & Split-Die 2-Bit `GEMV`**
   * `kepler_fused_gemv.ptx`: 16-lane `bfe.u32` + `fma.rn.f32` PTX kernel targeting `sm_37`.
   * `k80_dual_gpu_driver.c`: Queries multi-GPU topology via `libcuda.so.1`, enables direct `cuCtxEnablePeerAccess` + `cuMemcpyPeer` transfers across onboard PLX `PEX8747` PCIe switches, and verifies split-row (`48 + 48`) 2-bit `GEMV` numerical equivalence (`0.000e+00` error).

3. **`intel_xeon_phi_mmio/` — Knights Corner Direct PCIe `BAR` `mmap` & Hand-Scheduled Vector Assembly**
   * `knc_attention_imci.S` & `knc_imci_driver.c`: Hand-scheduled causal ALiBi attention dot-product assembly featuring U/V-pipe dual-issue scheduling (`vmovaps` + `vprefetch0`/`vprefetch1` interleaved with `vfmadd213ps %zmm5, %zmm4, %zmm0` on Knights Corner `512-bit IMCI`), with portable `x86_64` `AVX2+FMA` (`ymm`) and `ARM64` `NEON` (`fmla.4s`) assembly paths (`1.68 us` per 64-token `d=128` causal row, `2.38e-07` max error vs. scalar FP32).
   * `knc_mmio_driver.c`: Opens Linux `sysfs` Write-Combining `resource0_wc` (`mmap(..., MAP_SHARED)`) to stream directly into the Xeon Phi 7120P 16 GB GDDR5 BAR aperture without legacy Intel MPSS ring-0 modules.

---

## Quick Start (Compiles Anywhere with `gcc` or `clang`)

```bash
make test
```

## License

MIT License.
