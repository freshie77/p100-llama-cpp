// Capture resident prefill logits without changing sequence ownership.
#include "llama.h"

#include <openssl/sha.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

static std::string sha256(const void * data, size_t size) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256(static_cast<const unsigned char *>(data), size, hash);
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (unsigned char byte : hash) {
        out << std::setw(2) << unsigned(byte);
    }
    return out.str();
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    const int count = -llama_tokenize(vocab, text.data(), int(text.size()), nullptr, 0, false, false);
    if (count <= 0) {
        throw std::runtime_error("token count failed");
    }
    std::vector<llama_token> result(count);
    if (llama_tokenize(vocab, text.data(), int(text.size()), result.data(), count, false, false) != count) {
        throw std::runtime_error("tokenization failed");
    }
    return result;
}

static void ingest(llama_context * ctx, llama_seq_id seq, const std::vector<llama_token> & ids,
                   size_t first, size_t count, llama_pos position,
                   int prefill_shape, std::vector<int> * decode_chunks) {
    if (first + count > ids.size() || count == 0) {
        throw std::runtime_error("invalid input slice");
    }
    const uint32_t batch_capacity = llama_n_batch(ctx);
    if (batch_capacity == 0) {
        throw std::runtime_error("invalid context batch capacity");
    }
    llama_batch batch = llama_batch_init(int(batch_capacity), 0, 1);
    size_t done = 0;
    while (done < count) {
        const size_t remaining = count - done;
        int part = int(std::min<size_t>(batch_capacity, remaining));
        if (prefill_shape) {
            part = std::min(part, 4096);
            if ((prefill_shape & 1) && remaining > 2048 && remaining < 4096) {
                part = std::min(part, 2048);
            } else if ((prefill_shape & 2) && (remaining == 513 || remaining == 1025)) {
                part = std::min(part, int(remaining - 1));
            }
        }
        batch.n_tokens = part;
        for (int i = 0; i < part; ++i) {
            batch.token[i] = ids[first + done + i];
            batch.pos[i] = position + int(done) + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = seq;
            batch.logits[i] = (done + i + 1 == count);
        }
        if (llama_decode(ctx, batch) != 0) {
            llama_batch_free(batch);
            throw std::runtime_error("decode failed");
        }
        if (decode_chunks) {
            decode_chunks->push_back(part);
        }
        done += part;
    }
    llama_batch_free(batch);
    llama_synchronize(ctx);
    if (llama_memory_seq_pos_max(llama_get_memory(ctx), seq) != position + int(count) - 1) {
        throw std::runtime_error("resident position mismatch");
    }
}

static std::pair<size_t, std::string> state_hash(llama_context * ctx, llama_seq_id seq, bool partial) {
    const llama_state_seq_flags flags = partial ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE;
    const size_t bytes = llama_state_seq_get_size_ext(ctx, seq, flags);
    if (bytes == 0) {
        throw std::runtime_error("empty native state");
    }
    std::vector<uint8_t> data(bytes);
    const size_t written = llama_state_seq_get_data_ext(ctx, data.data(), bytes, seq, flags);
    if (written != bytes) {
        throw std::runtime_error("incomplete native state");
    }
    return {bytes, sha256(data.data(), data.size())};
}

static void capture(llama_context * ctx, int n_vocab, llama_seq_id seq, int depth,
                    const std::string & name, const std::filesystem::path & directory,
                    std::ofstream & records, bool full_state,
                    const std::vector<int> * decode_chunks) {
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) {
        throw std::runtime_error("missing logits");
    }
    std::vector<float> values(logits, logits + n_vocab);
    int best = 0;
    for (int i = 0; i < n_vocab; ++i) {
        if (!std::isfinite(values[i])) {
            throw std::runtime_error("nonfinite logits");
        }
        if (values[i] > values[best]) {
            best = i;
        }
    }
    const auto file = directory / (name + ".f32");
    std::ofstream binary(file, std::ios::binary | std::ios::out);
    binary.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
    binary.close();
    if (!binary) {
        throw std::runtime_error("logits write failed");
    }
    const auto recurrent = state_hash(ctx, seq, true);
    const auto full = full_state ? state_hash(ctx, seq, false) : std::pair<size_t, std::string>{0, ""};
    records << "{\"case\":\"" << name << "\",\"slot\":" << seq
            << ",\"depth\":" << depth << ",\"n_vocab\":" << n_vocab
            << ",\"dtype\":\"float32-le\",\"file\":\"" << name << ".f32\""
            << ",\"logits_sha256\":\"" << sha256(values.data(), values.size() * sizeof(float)) << "\""
            << ",\"argmax\":" << best << ",\"argmax_logit\":" << std::setprecision(9) << values[best]
            << ",\"recurrent_state_bytes\":" << recurrent.first
            << ",\"recurrent_state_sha256\":\"" << recurrent.second << "\""
            << ",\"full_state_bytes\":" << full.first << ",\"full_state_sha256\":\"" << full.second << "\"";
    if (decode_chunks) {
        records << ",\"decode_chunks\":[";
        for (size_t i = 0; i < decode_chunks->size(); ++i) {
            records << (i ? "," : "") << (*decode_chunks)[i];
        }
        records << "]";
    }
    records << "}\n";
    records.flush();
    if (!records) {
        throw std::runtime_error("manifest write failed");
    }
    std::printf("captured %s slot %d depth %d top %d\n", name.c_str(), seq, depth, best);
    std::fflush(stdout);
}

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 5) {
        std::fprintf(stderr, "usage: %s MODEL OUTPUT_DIRECTORY [BASE_DEPTH [UBATCH]]\n", argv[0]);
        return 2;
    }
    int base = 8192;
    int ubatch = 2048;
    int prefill_shape = 0;
    std::vector<int> deltas = {128, 512, 1024, 2048};
    try {
        for (int i = 3; i < argc; ++i) {
            size_t consumed = 0;
            const int value = std::stoi(argv[i], &consumed);
            if (argv[i][consumed] != '\0') {
                throw std::invalid_argument("trailing argument characters");
            }
            (i == 3 ? base : ubatch) = value;
        }
        if (const char * value = std::getenv("ANDREW_LOGITS_PREFILL_SHAPE")) {
            const std::string specification(value);
            if (specification != "1" && specification != "3") {
                throw std::invalid_argument("ANDREW_LOGITS_PREFILL_SHAPE must be 1 or 3");
            }
            prefill_shape = specification == "1" ? 1 : 3;
        }
        if (const char * value = std::getenv("ANDREW_LOGITS_DELTAS")) {
            const std::string specification(value);
            std::set<int> seen;
            deltas.clear();
            size_t first = 0;
            while (true) {
                const size_t comma = specification.find(',', first);
                const std::string item = specification.substr(first,
                    comma == std::string::npos ? std::string::npos : comma - first);
                size_t consumed = 0;
                const int delta = std::stoi(item, &consumed);
                if (consumed != item.size() || delta <= 0 || !seen.insert(delta).second) {
                    throw std::invalid_argument("deltas must be unique positive counts");
                }
                deltas.push_back(delta);
                if (comma == std::string::npos) {
                    break;
                }
                first = comma + 1;
            }
        }
    } catch (const std::exception & error) {
        std::fprintf(stderr, "invalid numeric argument or delta list: %s\n", error.what());
        return 2;
    }
    if (ubatch <= 0 || ubatch > 8192) {
        std::fprintf(stderr, "microbatch must be positive and at most 8192\n");
        return 2;
    }
    if (prefill_shape && ubatch != 4096) {
        std::fprintf(stderr, "prefill shaping requires microbatch 4096\n");
        return 2;
    }
    int64_t appended_tokens = 0;
    for (const int delta : deltas) {
        appended_tokens += delta;
    }
    if (base < 128 || int64_t(base) + appended_tokens >= 65536) {
        std::fprintf(stderr, "base plus appended tokens exceeds test bounds\n");
        return 2;
    }
    const std::filesystem::path out(argv[2]);
    if (std::filesystem::exists(out)) {
        std::fprintf(stderr, "output already exists\n");
        return 2;
    }
    std::filesystem::create_directories(out);
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    try {
        const char * backend_dir = std::getenv("ANDREW_LOGITS_BACKEND_DIR");
        if (!backend_dir || !*backend_dir) {
            throw std::runtime_error("set ANDREW_LOGITS_BACKEND_DIR to the compared engine library directory");
        }
        ggml_backend_load_all_from_path(backend_dir);
        size_t gpu_count = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            gpu_count += ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU;
        }
        if (gpu_count != 1) {
            throw std::runtime_error("expected exactly one visible GPU backend");
        }
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        mp.main_gpu = 0;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        model = llama_model_load_from_file(argv[1], mp);
        if (!model) {
            throw std::runtime_error("model load failed");
        }
        auto cp = llama_context_default_params();
        cp.n_ctx = 131072;
        cp.n_seq_max = 2;
        cp.n_rs_seq = 0;
        cp.n_batch = std::max<uint32_t>(4096, 2 * uint32_t(ubatch));
        cp.n_ubatch = uint32_t(ubatch);
        cp.n_outputs_max = 2;
        cp.n_outputs_max_per_seq = 1;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        cp.type_k = GGML_TYPE_F16;
        cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.kv_unified = false;
        cp.no_perf = false;
        ctx = llama_init_from_model(model, cp);
        if (!ctx || llama_n_ctx(ctx) != 131072 || llama_n_seq_max(ctx) != 2) {
            throw std::runtime_error("context configuration mismatch");
        }
        if (prefill_shape && llama_n_ubatch(ctx) != 4096) {
            throw std::runtime_error("prefill shaping requires actual microbatch 4096");
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        std::string text = "Synthetic engineering record. Preserve sources, uncertainty, and corrections.\n";
        for (int i = 0; i < 6000; ++i) {
            text += "Record " + std::to_string(i) + ": retain the original report; attach its correction to the source. "
                    "The Cedar code is amber. The Willow code is violet.\n";
        }
        const auto corpus = tokenize(vocab, text);
        if (corpus.size() < size_t(base + 65536)) {
            throw std::runtime_error("corpus is too short");
        }
        for (size_t step = 0; step < deltas.size(); ++step) {
            const size_t last_input = 64000 + step * 97 + 1024 + size_t(deltas[step]);
            if (last_input > corpus.size()) {
                throw std::runtime_error("append slice exceeds corpus bounds");
            }
        }
        std::ofstream records(out / "logits.jsonl");
        records << "{\"case\":\"metadata\",\"base\":" << base
                << ",\"context_total\":131072,\"context_per_slot\":65536,\"parallel\":2"
                << ",\"batch\":" << llama_n_batch(ctx) << ",\"microbatch\":" << llama_n_ubatch(ctx)
                << ",\"recurrent_snapshots\":0";
        if (prefill_shape) {
            records << ",\"prefill_shape\":" << prefill_shape << ",\"decode_admission_max\":4096";
        }
        records << ",\"deltas\":[";
        for (size_t i = 0; i < deltas.size(); ++i) {
            records << (i ? "," : "") << deltas[i];
        }
        records << "]"
                << ",\"corpus_tokens\":" << corpus.size() << ",\"corpus_token_sha256\":\""
                << sha256(corpus.data(), corpus.size() * sizeof(llama_token)) << "\""
                << ",\"note\":\"numerical capture; no server or vision execution; no timing claims\"}\n";
        int depths[2] = {0, 0};
        for (int seq = 0; seq < 2; ++seq) {
            std::vector<int> chunks;
            auto * decode_chunks = prefill_shape ? &chunks : nullptr;
            ingest(ctx, seq, corpus, seq * 1024, base, 0, prefill_shape, decode_chunks);
            depths[seq] = base;
            capture(ctx, n_vocab, seq, depths[seq], "seed-s" + std::to_string(seq), out, records, true, decode_chunks);
        }
        int step = 0;
        for (const int delta : deltas) {
            for (int seq = 0; seq < 2; ++seq) {
                const int other = 1 - seq;
                const auto other_before = state_hash(ctx, other, true);
                std::vector<int> chunks;
                auto * decode_chunks = prefill_shape ? &chunks : nullptr;
                const auto start = std::chrono::steady_clock::now();
                ingest(ctx, seq, corpus, 64000 + step * 97 + seq * 1024, delta, depths[seq], prefill_shape, decode_chunks);
                depths[seq] += delta;
                const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                const auto other_after = state_hash(ctx, other, true);
                if (other_before != other_after) {
                    throw std::runtime_error("inactive recurrent state changed");
                }
                capture(ctx, n_vocab, seq, depths[seq], "append" + std::to_string(delta) + "-s" + std::to_string(seq),
                        out, records, size_t(step + 1) == deltas.size(), decode_chunks);
                records << "{\"case\":\"continuity\",\"slot\":" << seq << ",\"new_tokens\":" << delta
                        << ",\"cached_depth\":" << depths[seq] - delta << ",\"depth_after\":" << depths[seq]
                        << ",\"inactive_recurrent_unchanged\":true,\"decode_wall_ms\":" << elapsed * 1000 << "}\n";
                records.flush();
            }
            ++step;
        }
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "prefill logits capture: %s\n", e.what());
        if (ctx) {
            llama_free(ctx);
        }
        if (model) {
            llama_model_free(model);
        }
        llama_backend_free();
        return 1;
    }
}
