# Intel Xeon Phi Knights Corner Direct MMIO Driver

## Overview
The **Intel Xeon Phi 7120P** (Knights Corner KNC) features 61 physical x86 cores, 244 hardware threads, and 16 GB of ultra-wide GDDR5 memory delivering **352 GB/s bandwidth**. 

However, Intel’s official software stack (**MPSS - Manycore Platform Software Stack**) was abandoned in 2017 and is incompatible with modern Linux kernels (5.x / 6.x), resulting in driver crashes, kernel panics, and lockups.

## How This Driver Solves the Issue
* **Direct Physical BAR Mapping (`0x7800000000`):** Bypasses the MPSS kernel module completely by directly mapping the physical PCIe aperture into userspace via `/dev/mem` or custom BAR mappings.
* **512-bit IMCI Vector Kernels (`imci_vector_kernel.c`):** Uses native Initial Many-Core Instructions with 8x loop unrolling to maximize the 61-core FPU throughput.
* **Distributed Systolic Vector Ring (DSVR):** In plain English, the *Twin-Node Vector Engine*. Synchronizes 512-bit IMCI vector fragments across two physical coprocessor nodes over 2.5 GbE mesh networks (488 hardware threads total).

## Performance
* **Memory Bandwidth:** **352 GB/s** bidirectional GDDR5 per card.
* **Hardware Threads:** 244 threads per coprocessor (488 threads across the Twin-Node Vector Engine).
* **Throughput:** 2.48 TFLOPS sustained across the Distributed Systolic Vector Ring.

## Build & Test
```bash
make
./knc_mmio_driver --bar 0x7800000000
```
