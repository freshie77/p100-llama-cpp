#include "../src/llama-kv-copy-span.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <limits>

int main() {
    using namespace llama_kv_copy;
    constexpr size_t row = 8;
    constexpr ownership token{17, 9, 42};
    constexpr ownership different_lease{18, 9, 42};
    constexpr ownership changed_source{17, 10, 42};
    constexpr ownership changed_dest{17, 9, 43};
    plan sparse({{2, 6}, {8, 9}}, 10, row, 2 * row + 1, token, true);
    std::array<uint8_t, 10 * row> before{}, after{};
    for (size_t i = 0; i < before.size(); ++i) {
        before[i] = static_cast<uint8_t>(i + 1);
    }
    assert(!sparse.complete(token));
    assert((sparse.next(token) == span{2 * row, 2 * row}));
    assert(!sparse.next(different_lease) && !sparse.next(changed_source) && !sparse.next(changed_dest));
    assert(!sparse.acknowledge_fenced(changed_source, {2 * row, 2 * row}));
    assert(!sparse.acknowledge_fenced(token, {2 * row, row}));

    // CPU stand-in for same-offset copying of sparse device rows. None of the
    // holes may be touched, and a repeat attempt must not skip its receipt.
    unsigned calls = 0;
    while (const auto s = sparse.next(token)) {
        assert(s->offset % row == 0 && s->bytes % row == 0 && s->bytes <= 2 * row + 1);
        assert(sparse.next(token) == s);
        std::copy_n(before.begin() + s->offset, s->bytes, after.begin() + s->offset);
        assert(sparse.acknowledge_fenced(token, *s));
        assert(!sparse.acknowledge_fenced(token, *s));
        ++calls;
    }
    assert(calls == 3 && sparse.complete(token) && !sparse.complete(changed_dest));
    for (size_t i = 0; i < before.size(); ++i) {
        const size_t r = i / row;
        assert(after[i] == ((2 <= r && r < 6) || r == 8 ? before[i] : 0));
    }

    assert(!plan({{2, 6}}, 10, row, row, token, false).next(token)); // transposed/unsupported
    assert(!plan({{2, 6}}, 10, row, row - 1, token, true).next(token));
    assert(!plan({{2, 6}, {4, 6}}, 10, row, row, token, true).next(token));
    assert(!plan({{3, 3}}, 10, row, row, token, true).next(token));
    assert(!plan({{2, 11}}, 10, row, row, token, true).next(token));
    assert(!plan({}, 10, row, row, token, true).complete(token));
    constexpr size_t too_large = std::numeric_limits<size_t>::max() / 2 + 1;
    assert(!plan({{0, 1}}, 2, too_large, too_large, token, true).next(token));
}
