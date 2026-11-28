// AVX2 + FMA + F16C translation unit of vendored ggml-cpu x86 quants.
#define GGML_ISA_RENAME(name) name##_avx2
#include "ggml_quants_rename.h"
#include "ggml-cpu/arch/x86/quants.c"
