#include "llama-memory-hybrid.h"
#include "ggml-backend.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <inttypes.h>
#include <string>
#include <utility>

#define main rollback_unchanged_test_main
#include "../llama.cpp/tests/test-recurrent-state-rollback.cpp"
#undef main

static uint64_t digest(const void * data, size_t n) {
    const auto * p = static_cast<const uint8_t *>(data);
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= UINT64_C(1099511628211); }
    return h;
}

static llama_memory_recurrent * recurrent(llama_context * ctx) {
    auto * hybrid = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(ctx));
    return hybrid ? hybrid->get_mem_recr() : nullptr;
}

struct SavedRow {
    int layer;
    char kind;
    std::vector<float> values;
};
struct SavedRows {
    std::vector<SavedRow> rows;
    uint64_t hash = UINT64_C(14695981039346656037);
};

static SavedRows capture_rows(llama_context * ctx, const char * label) {
    llama_synchronize(ctx);
    auto * mem = recurrent(ctx);
    if (!mem || mem->cells[0].tail < 0) std::abort();
    const int tail = mem->cells[0].tail;
    const auto & cell = mem->cells[tail];
    const int src = cell.src >= 0 ? cell.src : tail;
    const int idx = mem->rs_idx[0];
    const int row = idx * mem->size + src;
    SavedRows result;
    for (size_t layer = 0; layer < mem->s_l.size(); ++layer) {
        for (int kind = 0; kind < 2; ++kind) {
            ggml_tensor * t = kind ? mem->s_l[layer] : mem->r_l[layer];
            if (!t) continue;
            if (t->type != GGML_TYPE_F32) std::abort();
            SavedRow one{int(layer), kind ? 'S' : 'R', std::vector<float>(t->ne[0])};
            ggml_backend_tensor_get(t, one.values.data(), size_t(row) * t->nb[1], one.values.size() * sizeof(float));
            const uint64_t h = digest(one.values.data(), one.values.size() * sizeof(float));
            result.hash ^= h; result.hash *= UINT64_C(1099511628211);
            result.rows.push_back(std::move(one));
        }
    }
    printf("{\"event\":\"state_digest\",\"label\":\"%s\",\"hash\":\"%016" PRIx64 "\","
           "\"rs_idx\":%d,\"physical_row\":%d,\"tail\":%d,\"src\":%d,\"src0\":%d,"
           "\"position\":%d,\"head\":%u,\"size\":%u,\"rs_z\":%d}\n",
           label, result.hash, idx, row, tail, cell.src, cell.src0, cell.pos, mem->head, mem->size, mem->rs_z);
    fflush(stdout);
    return result;
}

static bool compare_rows(const SavedRows & a, const SavedRows & b, const char * label) {
    bool equal = a.rows.size() == b.rows.size();
    for (size_t r = 0; r < std::min(a.rows.size(), b.rows.size()); ++r) {
        const auto & x = a.rows[r];
        const auto & y = b.rows[r];
        if (x.layer != y.layer || x.kind != y.kind || x.values.size() != y.values.size()) std::abort();
        size_t different = 0, nonfinite = 0, first = x.values.size();
        double max_abs = 0;
        for (size_t i = 0; i < x.values.size(); ++i) {
            if (std::memcmp(&x.values[i], &y.values[i], sizeof(float))) {
                ++different; if (first == x.values.size()) first = i;
            }
            if (!std::isfinite(x.values[i]) || !std::isfinite(y.values[i])) ++nonfinite;
            else max_abs = std::max(max_abs, std::abs(double(x.values[i]) - y.values[i]));
        }
        if (different || nonfinite) {
            equal = false;
            printf("{\"event\":\"state_difference\",\"label\":\"%s\",\"layer\":%d,\"kind\":\"%c\","
                   "\"different\":%zu,\"nonfinite\":%zu,\"max_abs\":%.9g,\"first\":%zu,\"a\":%.9g,\"b\":%.9g}\n",
                   label, x.layer, x.kind, different, nonfinite, max_abs, first,
                   first < x.values.size() ? x.values[first] : 0,
                   first < y.values.size() ? y.values[first] : 0);
        }
    }
    printf("{\"event\":\"state_comparison\",\"label\":\"%s\",\"equal\":%s}\n", label, equal ? "true" : "false");
    fflush(stdout);
    return equal;
}

static std::vector<uint8_t> checkpoint_bytes(llama_context * ctx, llama_state_seq_flags flags = 0) {
    const size_t size = llama_state_seq_get_size_ext(ctx, 0, flags);
    std::vector<uint8_t> out(size);
    if (llama_state_seq_get_data_ext(ctx, out.data(), size, 0, flags) != size) std::abort();
    return out;
}

static void compare_bytes(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, const char * label) {
    size_t first = std::min(a.size(), b.size()), different = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        if (a[i] != b[i]) { if (!different) first = i; ++different; }
    }
    printf("{\"event\":\"checkpoint_comparison\",\"label\":\"%s\",\"size_a\":%zu,\"size_b\":%zu,"
           "\"hash_a\":\"%016" PRIx64 "\",\"hash_b\":\"%016" PRIx64 "\",\"different_bytes\":%zu,\"first\":%zu}\n",
           label, a.size(), b.size(), digest(a.data(), a.size()), digest(b.data(), b.size()), different, first);
    fflush(stdout);
}

static bool compare_logit_values(const float * a, const float * b, int nv, int pos, const char * label) {
    if (!a || !b) std::abort();
    int first = -1, max_i = 0, different = 0, nonfinite = 0;
    double max_abs = 0, err2 = 0, ref2 = 0;
    for (int i = 0; i < nv; ++i) {
        const double err = double(a[i]) - b[i];
        if (std::memcmp(a + i, b + i, sizeof(float))) ++different;
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) ++nonfinite;
        if (std::abs(err) > 1e-5 && first < 0) first = i;
        if (std::abs(err) > max_abs) { max_abs = std::abs(err); max_i = i; }
        err2 += err * err; ref2 += double(a[i]) * a[i];
    }
    printf("{\"event\":\"logit_comparison\",\"label\":\"%s\",\"position\":%d,\"different_bits\":%d,\"nonfinite\":%d,"
           "\"first_gt_epsilon\":%d,\"max_abs\":%.9g,\"max_index\":%d,\"nrmse\":%.9g,"
           "\"source_zero\":%.9g,\"destination_zero\":%.9g}\n",
           label, pos, different, nonfinite, first, max_abs, max_i, sqrt(err2 / std::max(ref2, 1e-100)), a[0], b[0]);
    fflush(stdout);
    return first < 0 && nonfinite == 0;
}

static bool compare_logits(llama_context * src, llama_context * dst, int nv, int pos) {
    return compare_logit_values(llama_get_logits_ith(src, 0), llama_get_logits_ith(dst, 0), nv, pos,
                               "source_vs_restored");
}

static bool branch_history_check(llama_context * src, llama_context * dst,
                                 const std::vector<llama_token> & tokens, int nv) {
    llama_memory_clear(llama_get_memory(src), true);
    llama_memory_clear(llama_get_memory(dst), true);
    if (!decode_tokens(src, tokens, 9)) return false;
    const auto prefix = checkpoint_bytes(src);

    // The native checkpoint format stores only the current state. A restored
    // context must reject older history until fresh decoding has rebuilt it.
    if (llama_state_seq_set_data(src, prefix.data(), prefix.size(), 0) != prefix.size()) return false;
    const bool unsupported_accepted = llama_memory_seq_rm(llama_get_memory(src), 0, 8, -1);
    printf("{\"event\":\"restore_history_boundary\",\"rollback_without_new_tokens_accepted\":%s}\n",
           unsupported_accepted ? "true" : "false");
    bool ok = !unsupported_accepted;

    struct BranchCase {
        const char * name;
        std::vector<int> chunks;
        int rollback;
    };
    const std::vector<BranchCase> cases = {
        {"single_offset_1", {1, 1, 1, 1, 1}, 1},
        {"single_offset_3", {1, 1, 1, 1, 1}, 3},
        {"single_offset_5", {1, 1, 1, 1, 1}, 5},
        {"chunk_3_plus_2_offset_2", {3, 2}, 2},
    };
    for (size_t which = 0; which < cases.size(); ++which) {
        const auto & test = cases[which];
        if (llama_state_seq_set_data(src, prefix.data(), prefix.size(), 0) != prefix.size()) return false;
        const int cut = 5 - test.rollback;
        auto reference = prefix;
        int advanced = 0;
        for (int chunk : test.chunks) {
            llama_batch batch = llama_batch_init(chunk, 0, 1);
            for (int j = 0; j < chunk; ++j) {
                const int pos = 9 + advanced + j;
                const llama_token tok = (41*pos + 137*int(which) + 19) % nv;
                common_batch_add(batch, tok, pos, {0}, j + 1 == chunk);
            }
            const bool decoded = llama_decode(src, batch) == 0;
            llama_batch_free(batch);
            if (!decoded) return false;
            advanced += chunk;
            if (advanced == cut) reference = checkpoint_bytes(src);
        }
        if (advanced != 5) std::abort();
        const int fork_pos = 9 + cut;
        const bool removed = llama_memory_seq_rm(llama_get_memory(src), 0, fork_pos, -1);
        printf("{\"event\":\"branch_rollback\",\"case\":\"%s\",\"offset\":%d,\"accepted\":%s}\n",
               test.name, test.rollback, removed ? "true" : "false");
        if (!removed) { ok = false; continue; }
        auto rolled = capture_rows(src, test.name);
        if (llama_state_seq_set_data(dst, reference.data(), reference.size(), 0) != reference.size()) return false;
        auto expected = capture_rows(dst, "branch_reference_checkpoint");
        ok = compare_rows(rolled, expected, test.name) && ok;
        // Continue with different tokens from the discarded branch. Identical
        // replay cannot conceal a stale S snapshot at another absolute position.
        for (int j = 0; j < 3; ++j) {
            const int pos = fork_pos + j;
            const llama_token tok = (97*pos + 113*int(which) + 31) % nv;
            if (!decode_one(src, tok, pos) || !decode_one(dst, tok, pos)) return false;
            ok = compare_logit_values(llama_get_logits_ith(src, 0), llama_get_logits_ith(dst, 0),
                                      nv, pos, test.name) && ok;
        }
    }
    fflush(stdout);
    return ok;
}

int main(int argc, char ** argv) {
    const unsigned snapshots = getenv("ANDREW_ROLLBACK_RS") ? atoi(getenv("ANDREW_ROLLBACK_RS")) : 8;
    const bool clear = getenv("ANDREW_ROLLBACK_CLEAR") && atoi(getenv("ANDREW_ROLLBACK_CLEAR"));
    const bool normalize = getenv("ANDREW_ROLLBACK_NORMALIZE") && atoi(getenv("ANDREW_ROLLBACK_NORMALIZE"));
    const bool history = getenv("ANDREW_ROLLBACK_HISTORY") && atoi(getenv("ANDREW_ROLLBACK_HISTORY"));
    const bool branch = getenv("ANDREW_ROLLBACK_BRANCH") && atoi(getenv("ANDREW_ROLLBACK_BRANCH"));
    if (snapshots != 0 && snapshots != 8) return 2;
    common_params params;
    params.sampling.seed = 1234;
    params.n_predict = 1;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 2;
    ggml_backend_load_all();
    common_init_result_ptr init = common_init_from_params(params);
    llama_model * model = init->model();
    if (!model || !llama_model_is_hybrid(model)) return 2;
    auto cp = common_context_params_to_llama(params);
    cp.n_seq_max = 1; cp.n_rs_seq = snapshots;
    cp.n_batch = std::max(cp.n_batch, 9u); cp.n_ubatch = std::max(cp.n_ubatch, 9u);
    llama_context * src = llama_init_from_model(model, cp);
    llama_context * dst = llama_init_from_model(model, cp);
    if (!src || !dst) return 2;
    if (clear) { llama_memory_clear(llama_get_memory(src), true); llama_memory_clear(llama_get_memory(dst), true); }
    std::vector<llama_token> tokens = common_tokenize(src, "The quick brown fox jumps over the lazy dog", true);
    tokens.resize(9, tokens.back());
    printf("{\"event\":\"diagnostic_begin\",\"snapshots\":%u,\"clear\":%s,\"normalize\":%s,\"token_hash\":\"%016" PRIx64 "\"}\n",
           snapshots, clear ? "true" : "false", normalize ? "true" : "false", digest(tokens.data(), tokens.size() * sizeof(llama_token)));
    if (!decode_tokens(src, tokens, 9)) return 3;
    auto full = capture_rows(src, "after_full_prompt");
    if (snapshots && !llama_memory_seq_rm(llama_get_memory(src), 0, 6, -1)) return 4;
    const int replay_start = snapshots ? 6 : 9;
    auto pending = capture_rows(src, "pending_or_current_source");
    auto bytes = checkpoint_bytes(src);
    if (llama_state_seq_set_data(dst, bytes.data(), bytes.size(), 0) != bytes.size()) return 5;
    auto loaded = capture_rows(dst, "restored_destination");
    compare_rows(pending, loaded, "logical_state_before_replay");
    compare_bytes(bytes, checkpoint_bytes(dst), "save_load_resave");
    if (normalize) {
        if (llama_state_seq_set_data(src, bytes.data(), bytes.size(), 0) != bytes.size()) return 5;
        auto norm = capture_rows(src, "normalized_source");
        compare_rows(pending, norm, "source_self_normalization");
    }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    bool ok = true;
    std::vector<std::vector<float>> first_replay(3), partial_replay(3);
    for (int i = 0; i < 3; ++i) {
        const int pos = replay_start + i;
        const llama_token tok = tokens[snapshots ? pos : 6 + i];
        auto before = capture_rows(dst, "destination_before_source_decode");
        if (!decode_one(src, tok, pos)) return 6;
        auto after_other = capture_rows(dst, "destination_after_source_decode");
        compare_rows(before, after_other, "cross_context_mutation");
        if (!decode_one(dst, tok, pos)) return 6;
        ok = compare_logits(src, dst, nv, pos) && ok;
        const float * first_logits = llama_get_logits_ith(src, 0);
        first_replay[i].assign(first_logits, first_logits + nv);
        auto sr = capture_rows(src, "source_after_replay");
        auto dr = capture_rows(dst, "destination_after_replay");
        compare_rows(sr, dr, "logical_state_after_replay");
    }
    bool history_ok = true;
    if (history && snapshots) {
        // Keep first replay's reference separate. The unchanged test reuses its
        // reference vector for partial replay, so the dirty stage compares the
        // original checkpoint against the second rollback's state.
        if (!llama_memory_seq_rm(llama_get_memory(src), 0, 6, -1) ||
            !llama_memory_seq_rm(llama_get_memory(dst), 0, 6, -1)) return 8;
        auto second = capture_rows(src, "second_rollback_source");
        history_ok = compare_rows(pending, second, "original_vs_second_rollback") && history_ok;

        constexpr llama_state_seq_flags partial_flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        auto partial_bytes = checkpoint_bytes(src, partial_flags);
        if (llama_state_seq_set_data_ext(dst, partial_bytes.data(), partial_bytes.size(), 0, partial_flags)
                != partial_bytes.size()) return 9;
        auto partial_loaded = capture_rows(dst, "partial_restored_destination");
        ok = compare_rows(second, partial_loaded, "partial_save_load_logical_state") && ok;
        compare_bytes(partial_bytes, checkpoint_bytes(dst, partial_flags), "partial_save_load_resave");

        for (int i = 0; i < 3; ++i) {
            const int pos = 6 + i;
            if (!decode_one(src, tokens[pos], pos) || !decode_one(dst, tokens[pos], pos)) return 10;
            ok = compare_logits(src, dst, nv, pos) && ok;
            const float * partial_logits = llama_get_logits_ith(src, 0);
            partial_replay[i].assign(partial_logits, partial_logits + nv);
            history_ok = compare_logit_values(first_replay[i].data(), partial_replay[i].data(), nv, pos,
                                             "first_vs_partial_replay") && history_ok;
        }

        llama_context * dirty = llama_init_from_model(model, cp);
        if (!dirty) return 11;
        std::vector<llama_token> noise = tokens;
        for (auto & t : noise) {
            t = (t + 1) % nv;
            if (t < 0) t = 0;
        }
        if (!decode_tokens(dirty, noise, 9) ||
            !llama_memory_seq_rm(llama_get_memory(dirty), 0, 6, -1)) return 12;
        auto dirty_pending = capture_rows(dirty, "dirty_before_original_load");
        if (llama_state_seq_set_data(dirty, bytes.data(), bytes.size(), 0) != bytes.size()) return 13;
        auto dirty_loaded = capture_rows(dirty, "dirty_after_original_load");
        ok = compare_rows(pending, dirty_loaded, "original_vs_dirty_restored_state") && ok;
        compare_bytes(bytes, checkpoint_bytes(dirty), "dirty_original_save_load_resave");
        for (int i = 0; i < 3; ++i) {
            const int pos = 6 + i;
            if (!decode_one(dirty, tokens[pos], pos)) return 14;
            const float * dirty_logits = llama_get_logits_ith(dirty, 0);
            ok = compare_logit_values(first_replay[i].data(), dirty_logits, nv, pos,
                                      "first_replay_vs_dirty") && ok;
            history_ok = compare_logit_values(partial_replay[i].data(), dirty_logits, nv, pos,
                                             "partial_replay_vs_dirty_original_test_reference") && history_ok;
        }
        llama_free(dirty);
    }
    const bool branch_ok = !branch || !snapshots || branch_history_check(src, dst, tokens, nv);
    llama_free(src); llama_free(dst);
    printf("{\"event\":\"diagnostic_end\",\"original_epsilon_pass\":%s,\"history_enabled\":%s,"
           "\"history_consistency_pass\":%s,\"branch_enabled\":%s,\"branch_consistency_pass\":%s}\n",
           ok ? "true" : "false", history ? "true" : "false", history_ok ? "true" : "false",
           branch ? "true" : "false", branch_ok ? "true" : "false");
    return ok && history_ok && branch_ok ? 0 : 7;
}
