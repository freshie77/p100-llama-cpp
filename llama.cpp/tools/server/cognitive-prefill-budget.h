#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

struct server_cognitive_prefill_budget {
    double target_ms = 0;
    double cost_us = 0;

    explicit server_cognitive_prefill_budget(const char * value) {
        if (!value) {
            return;
        }
        char * end = nullptr;
        errno = 0;
        const double parsed = std::strtod(value, &end);
        if (errno == ERANGE || end == value || *end != '\0' || !std::isfinite(parsed) ||
                (parsed != 0 && (parsed < 1 || parsed > 3000))) {
            throw std::invalid_argument("LLAMA_ARG_COGNITIVE_PREFILL_SLICE_MS must be 0 or a finite number from 1 to 3000");
        }
        target_ms = parsed;
    }

    bool enabled() const {
        return target_ms > 0;
    }

    int32_t limit(int32_t batch, int32_t ubatch, bool background_only) const {
        if (!enabled() || !background_only || batch <= 0 || ubatch <= 0) {
            return batch;
        }
        const int32_t cap = std::min(batch, ubatch);
        // A small first slice measures cost before the estimate can grow.
        const double estimate = cost_us > 0 && std::isfinite(cost_us) ? target_ms * 1000.0 / cost_us : 64.0;
        const double bounded = std::max(32.0, std::min(static_cast<double>(cap), estimate));
        return std::min(cap, static_cast<int32_t>(bounded));
    }

    void observe(int32_t prompt_count, double elapsed_us, bool has_output = false) {
        // A short terminal batch does not predict the next full prefill slice.
        if (!enabled() || has_output || prompt_count <= 0 || elapsed_us <= 0 || !std::isfinite(elapsed_us)) {
            return;
        }
        const double sample = elapsed_us / prompt_count;
        // Slowdowns take effect at once; speedups need repeated observations.
        cost_us = cost_us > 0 && std::isfinite(cost_us) ?
            std::max(sample, cost_us * 0.875 + sample * 0.125) : sample;
    }
};
