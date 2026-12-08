/*
 * knc_mmio_driver.c — Intel Xeon Phi 7120P (Knights Corner) PCIe BAR MMIO & Assembly Harness
 *
 * 1) Maps the Xeon Phi physical GDDR5 PCIe BAR aperture via Linux sysfs Write-Combining
 *    resource0_wc (or resource0 fallback) using mmap()—bypassing deprecated Intel MPSS
 *    ring-0 driver crashes on Linux 5.x/6.x—and measures host<->GDDR5 MMIO burst bandwidth.
 * 2) Executes and numerically verifies the hand-scheduled vector assembly attention kernel
 *    (knc_attention_imci.S + knc_imci_driver.c: KNC 512-bit IMCI zmm / x86_64 AVX2+FMA /
 *    Apple Silicon ARM64 NEON) against an exact FP32 C reference.
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <unistd.h>

#include "knc_attention_imci.h"

#define DEFAULT_SYSFS_WC   "/sys/bus/pci/devices/0000:07:00.0/resource0_wc"
#define DEFAULT_SYSFS_RAW  "/sys/bus/pci/devices/0000:07:00.0/resource0"
#define TEST_WINDOW_BYTES  (16 * 1024 * 1024) /* 16 MiB MMIO verification window */
#define HEAD_DIM           128                /* 128 floats = 8x 512-bit zmm vectors */
#define SEQ_LEN            64

static double now_sec(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}

static void cpu_ref_attn_row(
    const float *q,
    const float *k_mat,
    float *ref_scores,
    int head_dim,
    float scale,
    float alibi_slope,
    int q_idx
) {
    for (int j = 0; j <= q_idx; j++) {
        const float *k = &k_mat[j * head_dim];
        float dot = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            dot += q[d] * k[d];
        }
        ref_scores[j] = dot * scale + alibi_slope * (float)(j - q_idx);
    }
}

int main(int argc, char **argv) {
    const char *sysfs_path = DEFAULT_SYSFS_WC;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--resource") == 0 && i + 1 < argc) {
            sysfs_path = argv[++i];
        }
    }

    printf("====================================================================\n");
    printf("  Polylithic Xeon Phi 7120P Direct PCIe BAR MMIO & IMCI Assembly\n");
    printf("====================================================================\n");

    /* 1. Attempt direct sysfs PCIe BAR Write-Combining mmap */
    int fd = open(sysfs_path, O_RDWR | O_SYNC);
    if (fd < 0 && strcmp(sysfs_path, DEFAULT_SYSFS_WC) == 0) {
        sysfs_path = DEFAULT_SYSFS_RAW;
        fd = open(sysfs_path, O_RDWR | O_SYNC);
    }

    void *bar_map = MAP_FAILED;
    if (fd >= 0) {
        bar_map = mmap(NULL, TEST_WINDOW_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    }

    if (bar_map != MAP_FAILED) {
        printf("[+] Direct PCIe BAR mmap    : ACTIVE (%s @ %p, %d MiB)\n",
               sysfs_path, bar_map, TEST_WINDOW_BYTES / (1024 * 1024));
        void *staging = malloc(TEST_WINDOW_BYTES);
        if (staging) {
            memset(staging, 0x5A, TEST_WINDOW_BYTES);
            double t0 = now_sec();
            memcpy(bar_map, staging, TEST_WINDOW_BYTES);
            double dt = now_sec() - t0;
            if (dt > 0.0) {
                printf("[+] Host->BAR Burst Write   : %.2f GB/s\n",
                       ((double)TEST_WINDOW_BYTES / (1024.0 * 1024.0 * 1024.0)) / dt);
            }
            free(staging);
        }
        munmap(bar_map, TEST_WINDOW_BYTES);
        close(fd);
    } else {
        if (fd >= 0) close(fd);
        printf("[*] Direct sysfs BAR (%s) unavailable without root/PCI device (%s).\n",
               sysfs_path, strerror(errno));
        printf("    Proceeding with hand-scheduled vector assembly verification...\n");
    }

    /* 2. Execute & verify hand-crafted assembly attention kernel (knc_attention_imci.S) */
    float *q = NULL, *k_mat = NULL, *asm_scores = NULL, *ref_scores = NULL;
    if (posix_memalign((void **)&q, 64, HEAD_DIM * sizeof(float)) != 0 ||
        posix_memalign((void **)&k_mat, 64, SEQ_LEN * HEAD_DIM * sizeof(float)) != 0 ||
        posix_memalign((void **)&asm_scores, 64, SEQ_LEN * sizeof(float)) != 0 ||
        posix_memalign((void **)&ref_scores, 64, SEQ_LEN * sizeof(float)) != 0) {
        fprintf(stderr, "64-byte aligned allocation failed.\n");
        return 1;
    }

    for (int d = 0; d < HEAD_DIM; d++) q[d] = 0.02f * (float)((d % 19) - 9);
    for (int i = 0; i < SEQ_LEN * HEAD_DIM; i++) k_mat[i] = 0.015f * (float)((i % 23) - 11);

    float scale = 1.0f / sqrtf((float)HEAD_DIM);
    float alibi = 0.0625f;
    int q_idx = SEQ_LEN - 1;

    double t0 = now_sec();
    for (int it = 0; it < 10000; it++) {
        knc_imci_attn_row_512(q, k_mat, asm_scores, SEQ_LEN, HEAD_DIM, scale, alibi, q_idx);
    }
    double avg_us = ((now_sec() - t0) * 1e6) / 10000.0;

    cpu_ref_attn_row(q, k_mat, ref_scores, HEAD_DIM, scale, alibi, q_idx);

    float max_err = 0.0f;
    for (int j = 0; j <= q_idx; j++) {
        float err = fabsf(asm_scores[j] - ref_scores[j]);
        if (err > max_err) max_err = err;
    }

    printf("[+] Assembly Kernel Latency : %.2f us / %d-token causal row (d=%d, 10k iters)\n",
           avg_us, SEQ_LEN, HEAD_DIM);
    printf("[+] Numerical Parity Error  : %.3e (Assembly vs FP32 C Reference)\n", max_err);

    free(q); free(k_mat); free(asm_scores); free(ref_scores);
    return (max_err < 1e-4f) ? 0 : 2;
}
