#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Return codes for ggml_quantize_bf16_*_checked:
//   0 = ok
//   1 = non-finite BF16 activation (NaN / Inf)
//   2 = non-finite or out-of-range block scale
int ggml_quantize_bf16_q8_0_checked_avx (const uint16_t* x, void* vy, int64_t k);
int ggml_quantize_bf16_q8_K_checked_avx (const uint16_t* x, void* vy, int64_t k);
int ggml_quantize_bf16_q8_0_checked_avx2(const uint16_t* x, void* vy, int64_t k);
int ggml_quantize_bf16_q8_K_checked_avx2(const uint16_t* x, void* vy, int64_t k);

void ggml_quantize_bf16_q8_0_avx (const uint16_t* x, void* vy, int64_t k);
void ggml_quantize_bf16_q8_K_avx (const uint16_t* x, void* vy, int64_t k);
void ggml_quantize_bf16_q8_0_avx2(const uint16_t* x, void* vy, int64_t k);
void ggml_quantize_bf16_q8_K_avx2(const uint16_t* x, void* vy, int64_t k);

#define NINFER_DECL_GGML_ROWS(FN)                                                                  \
    void FN##_avx (int n, int rows, int ntok, float* s, size_t bs, const void* vx, size_t bx,      \
                   const void* vy, size_t by);                                                     \
    void FN##_avx2(int n, int rows, int ntok, float* s, size_t bs, const void* vx, size_t bx,      \
                   const void* vy, size_t by)

NINFER_DECL_GGML_ROWS(ggml_vec_dot_iq2_xxs_q8_K_rows);
NINFER_DECL_GGML_ROWS(ggml_vec_dot_iq2_xs_q8_K_rows);
NINFER_DECL_GGML_ROWS(ggml_vec_dot_iq2_s_q8_K_rows);
NINFER_DECL_GGML_ROWS(ggml_vec_dot_iq3_xxs_q8_K_rows);
NINFER_DECL_GGML_ROWS(ggml_vec_dot_iq3_s_q8_K_rows);
NINFER_DECL_GGML_ROWS(ggml_vec_dot_iq4_xs_q8_K_rows);
NINFER_DECL_GGML_ROWS(ggml_vec_dot_iq4_nl_q8_0_rows);
NINFER_DECL_GGML_ROWS(ggml_vec_dot_q8_0_q8_0_rows);

#undef NINFER_DECL_GGML_ROWS

#ifdef __cplusplus
}
#endif
