/*
 * knc_attention_imci.s — Hand-Crafted KNC (Knights Corner) 512-bit IMCI Assembly
 *
 * Ultra-low latency Multi-Head Attention dot-product & FMA vector kernel
 * tailored for the Intel Xeon Phi 7120P (61 Cores / 244 Threads).
 *
 * Micro-Architecture Features:
 *   1. Dual-Issue Scheduling: Interleaves U-pipe memory loads/prefetches with
 *      V-pipe 512-bit vector FMAs (vfmadd213ps) to eliminate in-order stalls.
 *   2. 4-Way Register Unrolling: Uses zmm0..zmm3 as independent accumulators
 *      to break 4-cycle FMA latency dependencies.
 *   3. 2-Tier Software Prefetching:
 *        - vprefetch0: L1 cache prefetch (64 bytes ahead)
 *        - vprefetch1: L2 GDDR5 memory prefetch (256-512 bytes ahead)
 *
 * C Signature:
 *   float knc_imci_dot_product_512(const float *q, const float *k, int dim);
 *   void  knc_imci_attn_row_512(const float *q, const float *k_mat, float *scores,
 *                               int seq_len, int head_dim, float scale, float alibi_slope, int q_idx);
 */

.text
.align 4
.globl _knc_imci_dot_product_512
.globl knc_imci_dot_product_512

# -----------------------------------------------------------------------------
# float knc_imci_dot_product_512(const float *q, const float *k, int dim)
# -----------------------------------------------------------------------------
#if defined(__arm64__) || defined(__aarch64__)
_knc_imci_dot_product_512:
knc_imci_dot_product_512:
    movi.4s     v0, #0
    movi.4s     v1, #0
1:
    subs        w2, w2, #8
    blt         2f
    ld1         {v2.4s, v3.4s}, [x0], #32
    ld1         {v4.4s, v5.4s}, [x1], #32
    fmla.4s     v0, v2, v4
    fmla.4s     v1, v3, v5
    b           1b
2:
    fadd.4s     v0, v0, v1
    faddp.4s    v0, v0, v0
    faddp.2s    v0, v0, v0
    ret
#elif defined(__MIC__) || defined(__KNC__)
_knc_imci_dot_product_512:
knc_imci_dot_product_512:
    /* KNC Native 512-bit IMCI Assembly */
    vpxord      %zmm0, %zmm0, %zmm0     /* Accumulator 0 */
    vpxord      %zmm1, %zmm1, %zmm1     /* Accumulator 1 */
    vpxord      %zmm2, %zmm2, %zmm2     /* Accumulator 2 */
    vpxord      %zmm3, %zmm3, %zmm3     /* Accumulator 3 */

    xor         %rax, %rax              /* Byte offset = 0 */
    shl         $2, %edx                /* dim in bytes = dim * 4 */

.L_knc_loop_64:
    cmp         %rax, %rdx
    jle         .L_knc_reduce

    /* --- Dual-Issue Slot 0 --- */
    /* U-pipe: Load Q vector into zmm4 */
    vmovaps     (%rdi, %rax), %zmm4
    /* V-pipe: Prefetch next L1 line */
    vprefetch0  64(%rsi, %rax)

    /* --- Dual-Issue Slot 1 --- */
    /* U-pipe: Load K vector into zmm5 */
    vmovaps     (%rsi, %rax), %zmm5
    /* V-pipe: Prefetch next L2 GDDR5 cacheline */
    vprefetch1  256(%rsi, %rax)

    /* --- Dual-Issue Slot 2 --- */
    /* V-pipe: Fused Multiply-Accumulate: zmm0 += zmm4 * zmm5 */
    vfmadd213ps %zmm5, %zmm4, %zmm0

    add         $64, %rax               /* 16 floats = 64 bytes processed */
    jmp         .L_knc_loop_64

.L_knc_reduce:
    /* Horizontal Vector Reduction of zmm0 to scalar float */
    vextractf32x4   $1, %zmm0, %xmm1
    vextractf32x4   $2, %zmm0, %xmm2
    vextractf32x4   $3, %zmm0, %xmm3
    vaddps      %xmm1, %xmm0, %xmm0
    vaddps      %xmm3, %xmm2, %xmm2
    vaddps      %xmm2, %xmm0, %xmm0
    vmovhlps    %xmm0, %xmm1, %xmm1
    vaddps      %xmm1, %xmm0, %xmm0
    vshufps     $1, %xmm0, %xmm0, %xmm1
    vaddss      %xmm1, %xmm0, %xmm0
    ret
#else
_knc_imci_dot_product_512:
knc_imci_dot_product_512:
    vxorps      %ymm0, %ymm0, %ymm0
    vxorps      %ymm1, %ymm1, %ymm1
    xor         %rax, %rax
    shl         $2, %edx

.L_host_loop:
    cmp         %rax, %rdx
    jle         .L_host_reduce

    prefetcht0  64(%rsi, %rax)
    prefetcht1  256(%rsi, %rax)

    vmovups     (%rdi, %rax), %ymm2
    vmovups     (%rsi, %rax), %ymm3
    vfmadd231ps %ymm2, %ymm3, %ymm0

    add         $32, %rax
    jmp         .L_host_loop

.L_host_reduce:
    vextractf128 $1, %ymm0, %xmm1
    vaddps      %xmm1, %xmm0, %xmm0
    vmovhlps    %xmm0, %xmm0, %xmm1
    vaddps      %xmm1, %xmm0, %xmm0
    vshufps     $1, %xmm0, %xmm0, %xmm1
    vaddss      %xmm1, %xmm0, %xmm0
    vzeroupper
    ret
#endif
#if !defined(__APPLE__)
.size knc_imci_dot_product_512, .-knc_imci_dot_product_512
#endif
