#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

// Planning only. The caller holds the paused source and unowned destination,
// supplies the existing occupied cell_ranges_t::data and fences each copy.
// This never queues GPU work, changes slot metadata, or grants slot ownership.
namespace llama_kv_copy {
using cell_ranges = std::vector<std::pair<uint32_t, uint32_t>>;

struct ownership {
    uint64_t lease;
    uint64_t source_generation;
    uint64_t destination_generation;

    bool operator==(const ownership & other) const {
        return lease == other.lease && source_generation == other.source_generation &&
               destination_generation == other.destination_generation;
    }
};

struct span {
    size_t offset;
    size_t bytes;

    bool operator==(const span & other) const {
        return offset == other.offset && bytes == other.bytes;
    }
};

class plan {
public:
    plan(cell_ranges ranges, uint32_t capacity, size_t bytes_per_row, size_t cap_bytes,
         ownership owner, bool contiguous_rows)
        : ranges_(std::move(ranges)), row_bytes_(bytes_per_row), cap_(cap_bytes), owner_(owner) {
        if (!contiguous_rows || owner_.lease == 0 || capacity == 0 || row_bytes_ == 0 || cap_ < row_bytes_ ||
            capacity > std::numeric_limits<size_t>::max() / row_bytes_ || ranges_.empty()) {
            return;
        }
        uint32_t end = 0;
        for (const auto & r : ranges_) {
            if (r.first < end || r.first >= r.second || r.second > capacity) {
                return;
            }
            end = r.second;
        }
        cursor_ = ranges_.front().first;
        valid_ = true;
    }

    std::optional<span> next(const ownership & current) const {
        if (!valid_ || !(owner_ == current) || range_ == ranges_.size()) {
            return std::nullopt;
        }
        const size_t rows = std::min(size_t(ranges_[range_].second - cursor_), cap_ / row_bytes_);
        return span{size_t(cursor_) * row_bytes_, rows * row_bytes_};
    }

    // Only call after the corresponding synchronous device copy is fenced.
    bool acknowledge_fenced(const ownership & current, const span & copied) {
        const auto expected = next(current);
        if (!expected || !(*expected == copied)) {
            return false;
        }
        cursor_ += static_cast<uint32_t>(copied.bytes / row_bytes_);
        if (cursor_ == ranges_[range_].second && ++range_ < ranges_.size()) {
            cursor_ = ranges_[range_].first;
        }
        return true;
    }

    bool complete(const ownership & current) const {
        return valid_ && owner_ == current && range_ == ranges_.size();
    }

private:
    cell_ranges ranges_;
    size_t row_bytes_;
    size_t cap_;
    ownership owner_;
    size_t range_ = 0;
    uint32_t cursor_ = 0;
    bool valid_ = false;
};
} // namespace llama_kv_copy
