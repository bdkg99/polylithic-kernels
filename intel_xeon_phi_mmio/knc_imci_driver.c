/*
 * knc_imci_driver.c — KNC 512-bit IMCI Attention Driver with Software Prefetching
 */

#include "knc_attention_imci.h"
#if defined(__x86_64__) || defined(__i386__) || defined(__MIC__)
#include <immintrin.h>
#endif
#include <math.h>

void knc_imci_attn_row_512(
    const float *q_vec,
    const float *k_mat,
    float *scores,
    int seq_len,
    int head_dim,
    float scale,
    float alibi_slope,
    int q_idx
) {
    if (q_idx >= seq_len) q_idx = seq_len - 1;
    /* Process all causal key positions j <= q_idx */
    for (int j = 0; j <= q_idx; j++) {
        const float *k_vec = &k_mat[j * head_dim];

        /* Software prefetch next key vector into L1/L2 caches ahead of time */
        if (j + 1 <= q_idx) {
            const char *next_k = (const char *)&k_mat[(j + 1) * head_dim];
            #if defined(__MIC__) || defined(__KNC__)
            __asm__ volatile ("vprefetch0 (%0)" : : "r"(next_k));
            #elif defined(__x86_64__)
            _mm_prefetch(next_k, _MM_HINT_T0);
            #endif
        }
        if (j + 4 <= q_idx) {
            const char *future_k = (const char *)&k_mat[(j + 4) * head_dim];
            #if defined(__MIC__) || defined(__KNC__)
            __asm__ volatile ("vprefetch1 (%0)" : : "r"(future_k));
            #elif defined(__x86_64__)
            _mm_prefetch(future_k, _MM_HINT_T1);
            #endif
        }

        /* Call hand-scheduled 512-bit IMCI assembly dot product */
        float dot = knc_imci_dot_product_512(q_vec, k_vec, head_dim);

        /* ALiBi causal distance bias */
        scores[j] = dot * scale + (alibi_slope * (float)(j - q_idx));
    }
}
