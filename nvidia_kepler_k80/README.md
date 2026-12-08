# PSC NVIDIA Kepler K80 Dual-GPU Driver Suite (sm_37)

The **NVIDIA Tesla K80** (dual GK210 GPUs, 24 GB GDDR5, 480 GB/s combined memory bandwidth) is supported as a native **Twin-Node Vector Engine**.

---

## ⚡ Hardware Architecture
* **Dual Core:** 2x Kepler GK210 GPUs on a single board (4,992 CUDA cores total).
* **VRAM:** 24 GB GDDR5 split into two independent 12 GB pools.
* **Bandwidth:** 240 GB/s per GPU = **480 GB/s aggregate bandwidth**.
* **Interconnect:** Onboard PLX PEX8747 PCIe Gen3 bridge providing ~16 GB/s hardware Peer-to-Peer (P2P) DMA.

---

## ⚠️ Pre-Flight Checklist for Swapping M40 to K80

1. **Power Requirement (300W):**
   - The K80 draws up to **300W** (vs 250W on the M40).
   - Like the M40, it requires an **8-pin EPS-12V (CPU)** connector, **NOT** a standard 8-pin PCIe power cable.
2. **Cooling (Passive Server Card):**
   - The K80 has no onboard fan. Ensure your external blower fan and 3D-printed shroud are firmly attached.
3. **NVIDIA Driver Compatibility (Crucial!):**
   - NVIDIA dropped Kepler (`sm_37`) support in driver 515+.
   - You must install **NVIDIA Driver 470.xx** (e.g. `nvidia-driver-470` on Linux) to recognize both GK210 chips.
4. **Dual PCI Enumeration:**
   - The OS will detect **two distinct devices** (`gpu:0` and `gpu:1`). This is normal and expected.

---

## 🛠️ Build and Benchmark
```bash
make
./k80_dual_gpu_driver --benchmark
```
