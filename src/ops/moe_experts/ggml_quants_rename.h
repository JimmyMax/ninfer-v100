// Internal helper included before third_party/ggml-quants/src/ggml-cpu/arch/x86/quants.c
// to compile AVX1+F16C and AVX2+FMA+F16C variants into the same library without symbol collisions.
// Caller must define GGML_ISA_RENAME(name) before including this file.

#ifndef GGML_ISA_RENAME
#error "GGML_ISA_RENAME(name) must be defined before including ggml_quants_rename.h"
#endif

#define quantize_row_q8_0               GGML_ISA_RENAME(quantize_row_q8_0)
#define quantize_row_q8_1               GGML_ISA_RENAME(quantize_row_q8_1)
#define quantize_row_q8_K               GGML_ISA_RENAME(quantize_row_q8_K)
#define ggml_quantize_bf16_q8_0         GGML_ISA_RENAME(ggml_quantize_bf16_q8_0)
#define ggml_quantize_bf16_q8_K         GGML_ISA_RENAME(ggml_quantize_bf16_q8_K)
#define ggml_quantize_bf16_q8_0_checked GGML_ISA_RENAME(ggml_quantize_bf16_q8_0_checked)
#define ggml_quantize_bf16_q8_K_checked GGML_ISA_RENAME(ggml_quantize_bf16_q8_K_checked)

#define ggml_vec_dot_q1_0_q8_0          GGML_ISA_RENAME(ggml_vec_dot_q1_0_q8_0)
#define ggml_vec_dot_q4_0_q8_0          GGML_ISA_RENAME(ggml_vec_dot_q4_0_q8_0)
#define ggml_vec_dot_q4_1_q8_1          GGML_ISA_RENAME(ggml_vec_dot_q4_1_q8_1)
#define ggml_vec_dot_mxfp4_q8_0         GGML_ISA_RENAME(ggml_vec_dot_mxfp4_q8_0)
#define ggml_vec_dot_nvfp4_q8_0         GGML_ISA_RENAME(ggml_vec_dot_nvfp4_q8_0)
#define ggml_vec_dot_q5_0_q8_0          GGML_ISA_RENAME(ggml_vec_dot_q5_0_q8_0)
#define ggml_vec_dot_q5_1_q8_1          GGML_ISA_RENAME(ggml_vec_dot_q5_1_q8_1)
#define ggml_vec_dot_q8_0_q8_0          GGML_ISA_RENAME(ggml_vec_dot_q8_0_q8_0)
#define ggml_vec_dot_tq1_0_q8_K         GGML_ISA_RENAME(ggml_vec_dot_tq1_0_q8_K)
#define ggml_vec_dot_tq2_0_q8_K         GGML_ISA_RENAME(ggml_vec_dot_tq2_0_q8_K)
#define ggml_vec_dot_q2_K_q8_K          GGML_ISA_RENAME(ggml_vec_dot_q2_K_q8_K)
#define ggml_vec_dot_q3_K_q8_K          GGML_ISA_RENAME(ggml_vec_dot_q3_K_q8_K)
#define ggml_vec_dot_q4_K_q8_K          GGML_ISA_RENAME(ggml_vec_dot_q4_K_q8_K)
#define ggml_vec_dot_q5_K_q8_K          GGML_ISA_RENAME(ggml_vec_dot_q5_K_q8_K)
#define ggml_vec_dot_q6_K_q8_K          GGML_ISA_RENAME(ggml_vec_dot_q6_K_q8_K)
#define ggml_vec_dot_iq2_xxs_q8_K       GGML_ISA_RENAME(ggml_vec_dot_iq2_xxs_q8_K)
#define ggml_vec_dot_iq2_xs_q8_K        GGML_ISA_RENAME(ggml_vec_dot_iq2_xs_q8_K)
#define ggml_vec_dot_iq2_s_q8_K         GGML_ISA_RENAME(ggml_vec_dot_iq2_s_q8_K)
#define ggml_vec_dot_iq3_xxs_q8_K       GGML_ISA_RENAME(ggml_vec_dot_iq3_xxs_q8_K)
#define ggml_vec_dot_iq3_s_q8_K         GGML_ISA_RENAME(ggml_vec_dot_iq3_s_q8_K)
#define ggml_vec_dot_iq1_s_q8_K         GGML_ISA_RENAME(ggml_vec_dot_iq1_s_q8_K)
#define ggml_vec_dot_iq1_m_q8_K         GGML_ISA_RENAME(ggml_vec_dot_iq1_m_q8_K)
#define ggml_vec_dot_iq4_nl_q8_0        GGML_ISA_RENAME(ggml_vec_dot_iq4_nl_q8_0)
#define ggml_vec_dot_iq4_xs_q8_K        GGML_ISA_RENAME(ggml_vec_dot_iq4_xs_q8_K)

#define ggml_vec_dot_iq2_xxs_q8_K_rows  GGML_ISA_RENAME(ggml_vec_dot_iq2_xxs_q8_K_rows)
#define ggml_vec_dot_iq2_xs_q8_K_rows   GGML_ISA_RENAME(ggml_vec_dot_iq2_xs_q8_K_rows)
#define ggml_vec_dot_iq2_s_q8_K_rows    GGML_ISA_RENAME(ggml_vec_dot_iq2_s_q8_K_rows)
#define ggml_vec_dot_iq3_xxs_q8_K_rows  GGML_ISA_RENAME(ggml_vec_dot_iq3_xxs_q8_K_rows)
#define ggml_vec_dot_iq3_s_q8_K_rows    GGML_ISA_RENAME(ggml_vec_dot_iq3_s_q8_K_rows)
#define ggml_vec_dot_iq4_xs_q8_K_rows   GGML_ISA_RENAME(ggml_vec_dot_iq4_xs_q8_K_rows)
#define ggml_vec_dot_iq4_nl_q8_0_rows   GGML_ISA_RENAME(ggml_vec_dot_iq4_nl_q8_0_rows)
#define ggml_vec_dot_q8_0_q8_0_rows     GGML_ISA_RENAME(ggml_vec_dot_q8_0_q8_0_rows)
