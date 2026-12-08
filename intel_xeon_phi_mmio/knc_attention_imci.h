/*
 * knc_attention_imci.h — C Header for KNC 512-bit IMCI Assembly Routines
 */

#ifndef KNC_ATTENTION_IMCI_H
#define KNC_ATTENTION_IMCI_H

#ifdef __cplusplus
extern "C" {
#endif

/* Computes dot product using hand-written 512-bit vector assembly with dual-issue scheduling */
float knc_imci_dot_product_512(const float *q, const float *k, int dim);

/* Computes an entire attention row (Q dot K_mat + ALiBi) with prefetching */
void knc_imci_attn_row_512(
    const float *q_vec,
    const float *k_mat,
    float *scores,
    int seq_len,
    int head_dim,
    float scale,
    float alibi_slope,
    int q_idx
);

#ifdef __cplusplus
}
#endif

#endif /* KNC_ATTENTION_IMCI_H */
