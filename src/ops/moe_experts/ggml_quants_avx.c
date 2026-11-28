// AVX 1.0 + F16C + SSSE3 + SSE4.1 translation unit of vendored ggml-cpu x86 quants.
#define GGML_ISA_RENAME(name) name##_avx
#include "ggml_quants_rename.h"
#include "ggml-cpu/arch/x86/quants.c"
