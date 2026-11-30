#pragma once

#include "core/weight.h"
#include "ops/moe_experts/gguf_expert_cpu.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::ops {

// GGUF i-quant expert rows through ggml-cpu's vecdot kernels (third_party/ggml-quants, the
// same llama.cpp commit as the GPU bridge): int8 x int8 dots with ggml's Q8_K activations for
// the i-quant gate/up and Q8_0 for the IQ4_NL down, in ggml's SIMD rounding order. A fast
// approximation of gguf_cpu_rows, not bit-identical to the GPU or the exact CPU path.
enum class GgmlActLayout { Q8K, Q8_0 };

[[nodiscard]] bool gguf_ggml_supported(QType format) noexcept;

// Whether this build's ggml vec-dot kernels can run on this CPU (x86-64 with AVX2 + FMA + F16C or
// AVX 1.0 + F16C + SSSE3 + SSE4.1, dispatched at run time).
[[nodiscard]] bool gguf_ggml_cpu_available() noexcept;
[[nodiscard]] bool gguf_ggml_cpu_backend_available(GgufCpuBackend backend) noexcept;
[[nodiscard]] GgufCpuBackend gguf_ggml_cpu_backend_selected(GgufCpuBackend requested) noexcept;

// BF16 activations quantized into ggml's Q8_K / Q8_0 row layouts, one row per token.
class GgmlCpuActivation {
public:
    GgmlCpuActivation() = default;
    GgmlCpuActivation(int token_capacity, int k);

    // Quantizes `tokens` BF16 columns, `stride` values apart, into the given layout.
    void prepare_bf16(GgmlActLayout layout, const std::uint16_t* values, std::size_t stride,
                      int tokens, GgufCpuBackend backend = GgufCpuBackend::Automatic);
    // Split preparation for parallel/deduplicated callers across disjoint token indices.
    void prepare_bf16_start(GgmlActLayout layout, int tokens);
    void prepare_bf16_token(int token, const std::uint16_t* values,
                            GgufCpuBackend backend = GgufCpuBackend::Automatic);
    void copy_token_from(int dst_token, const GgmlCpuActivation& src, int src_token);

    [[nodiscard]] int tokens() const noexcept { return tokens_; }
    [[nodiscard]] int k() const noexcept { return k_; }
    [[nodiscard]] GgmlActLayout layout() const noexcept { return layout_; }
    [[nodiscard]] const void* codes(int token) const noexcept;
    [[nodiscard]] std::size_t row_bytes() const noexcept;
    [[nodiscard]] bool all_prepared() const noexcept;

private:
    int capacity_ = 0;
    int k_        = 0;
    int tokens_   = 0;
    GgmlActLayout layout_ = GgmlActLayout::Q8K;
    std::size_t row_bytes_ = 0;
    std::vector<std::uint8_t> data_;
    std::vector<float> scratch_;
    std::vector<std::uint8_t> prepared_;
};

// y[t * y_stride + r] = row r . x[t] for rows [row_begin, row_end) and all prepared tokens.
// Throws std::invalid_argument for an unsupported format or unavailable explicit backend.
void gguf_cpu_rows_ggml(const GgufCpuMatrix& w, const GgmlCpuActivation& x, int row_begin,
                        int row_end, float* y, std::size_t y_stride,
                        GgufCpuBackend backend = GgufCpuBackend::Automatic);

}  // namespace ninfer::ops
