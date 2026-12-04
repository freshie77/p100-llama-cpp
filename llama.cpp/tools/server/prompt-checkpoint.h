#pragma once
#include <algorithm>
#include <cstdint>

inline bool server_prompt_checkpoint_boundary(int64_t start, int64_t total, int32_t batch,
                                               int32_t ubatch, bool user_start, bool empty) {
    // Keep user edit boundaries and both tail rewind points. A short append
    // does not need another copy at its arbitrary cached-prefix boundary.
    return empty || user_start || start == total - std::min(batch, 4 + ubatch)
                               || start == total - std::min(batch, 4);
}
