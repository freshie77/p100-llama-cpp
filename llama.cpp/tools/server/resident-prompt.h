#pragma once
// Exact, bounded derived prompt state. No cognitive records or KV state live here.
// The owning broker supplies immutable-row continuation identity; versioned opaque
// references prevent stale/cross-slot preparation from reaching native inference.
#include "server-common.h"
#include "../../src/llama-vocab.h"
#include "resident-qwen-template.h"
#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

class resident_prompt_cache {
    struct overlap { int64_t offset; std::string spelling; };
    struct entry {
        uint64_t revision = 0, used = 0;
        int slot = -1;
        size_t prefix_tokens = 0;
        std::string seam_left;
        std::shared_ptr<const std::vector<llama_token>> tokens;
    };
    std::mutex mutex;
    std::map<std::string, entry> entries;
    std::vector<overlap> overlaps;
    size_t max_spelling = 0;
    uint64_t epoch = 0, clock = 0, revision = 0;
    const llama_vocab * qualified_vocab = nullptr;
    static constexpr const char * delimiter = "<|im_end|>";
    static constexpr size_t max_entries = 4;
    static constexpr size_t max_bytes = 2 * 1024 * 1024;
    static constexpr size_t max_tokens = 131072;

    static void require(bool ok, const char * reason) {
        if (!ok) throw std::invalid_argument(reason);
    }

    void qualify(const llama_vocab * vocab, const server_chat_params & opt, uint64_t current_epoch) {
        if (qualified_vocab == vocab && epoch == current_epoch) return;
        entries.clear(); overlaps.clear(); qualified_vocab = nullptr; max_spelling = 0;
        require(opt.use_jinja && common_chat_templates_source(opt.tmpls.get(), "") == resident_qwen_template,
                "resident prompt: template is outside the exact append profile");
        require(vocab->get_tokenizer_model() == "gpt2" && vocab->get_tokenizer_pre() == "qwen35"
                && llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_BPE
                && !llama_vocab_get_add_bos(vocab) && !llama_vocab_get_add_eos(vocab),
                "resident prompt: tokenizer is outside the exact append profile");
        const std::string seam(delimiter);
        bool found = false;
        // Conservative superset of cache_special_tokens. Longer/equal spellings
        // that overlap the delimiter could preempt its longest-first partition.
        for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
            const std::string spelling(llama_vocab_get_text(vocab, id));
            max_spelling = std::max(max_spelling, spelling.size());
            if (spelling == seam) {
                auto attr = llama_vocab_get_attr(vocab, id);
                found = (attr & LLAMA_TOKEN_ATTR_CONTROL) != 0;
            }
            if (spelling.size() < seam.size()) continue;
            for (size_t inside = 0; inside < seam.size(); ++inside) {
                if (spelling.compare(0, seam.size()-inside, seam, inside, seam.size()-inside) == 0
                        && !(inside == 0 && spelling == seam))
                    overlaps.push_back({int64_t(inside), spelling});
            }
            for (size_t at = spelling.find(seam); at != std::string::npos; at = spelling.find(seam, at+1))
                if (at > 0) overlaps.push_back({-int64_t(at), spelling});
            for (size_t count = 1; count < seam.size(); ++count)
                if (spelling.compare(spelling.size()-count, count, seam, 0, count) == 0)
                    overlaps.push_back({int64_t(count)-int64_t(spelling.size()), spelling});
        }
        require(found && max_spelling <= 4096, "resident prompt: delimiter profile is unqualified");
        epoch = current_epoch; qualified_vocab = vocab;
    }

    bool seam_valid(const std::string & text, size_t cut) const {
        if (cut == 0 || cut >= text.size() || text[cut-1] < 33 || text[cut-1] > 126
                || text.compare(cut, std::char_traits<char>::length(delimiter), delimiter) != 0) return false;
        for (const auto & match : overlaps) {
            const int64_t start = int64_t(cut) + match.offset;
            if (start >= 0 && text.compare(size_t(start), match.spelling.size(), match.spelling) == 0)
                return false;
        }
        return true;
    }

    static void validate_body(const json & body) {
        const auto kwargs = json_value(body, "chat_template_kwargs", json::object());
        require(kwargs == json({{"enable_thinking", false}}),
                "resident prompt: only explicit non-thinking text is qualified");
        require(!body.contains("tools") || body.at("tools").empty(),
                "resident prompt: tools require the ordinary complete path");
        require(!body.contains("continue_final_message")
                && json_value(body, "add_generation_prompt", true),
                "resident prompt: assistant continuation requires the complete path");
        require(!body.contains("reasoning_effort") && !body.contains("chat_template"),
                "resident prompt: extra template controls require the complete path");
        const auto & messages = body.at("messages");
        require(messages.is_array() && !messages.empty(), "resident prompt: messages are required");
        bool user = false;
        for (const auto & message : messages) {
            require(message.is_object(), "resident prompt: invalid message");
            for (const auto & item : message.items())
                require(item.key()=="role" || item.key()=="content" || item.key()=="reasoning_content",
                        "resident prompt: unsupported message field");
            const std::string role = message.at("role").get<std::string>();
            require(role=="user" || role=="assistant" || role=="system", "resident prompt: unsupported role");
            require(message.at("content").is_string(), "resident prompt: media requires the complete path");
            if (message.contains("reasoning_content"))
                require(message.at("reasoning_content").is_string(), "resident prompt: invalid reasoning");
            const auto text = message.at("content").get<std::string>();
            require(text.find(get_media_marker()) == std::string::npos && text.find('\0') == std::string::npos,
                    "resident prompt: media marker or NUL requires the complete path");
            user = user || role=="user";
        }
        require(user && messages.back().at("role")=="user", "resident prompt: final user message required");
    }

    static std::string render(json body, const server_chat_params & opt) {
        std::vector<raw_buffer> files;
        // Count preparation must not compile an unused output grammar.
        body.erase("andrew_resident_prompt"); body.erase("response_format");
        body.erase("json_schema"); body.erase("grammar");
        auto parsed = oaicompat_chat_params_parse(body, opt, files);
        require(files.empty(), "resident prompt: media reached text preparation");
        return parsed.at("prompt").get<std::string>();
    }

    static std::string key_of(const json & value) {
        const std::string key = value.at("key").get<std::string>();
        require(key.size()==64 && key.find_first_not_of("0123456789abcdef")==std::string::npos,
                "resident prompt: invalid opaque owner key");
        return key;
    }

public:
    json prepare(const llama_vocab * vocab, const server_chat_params & opt, uint64_t current_epoch,
                 const json & body) {
        std::lock_guard<std::mutex> lock(mutex);
        qualify(vocab, opt, current_epoch);
        validate_body(body);
        const auto & control = body.at("andrew_resident_prompt");
        const auto key = key_of(control);
        const int slot = control.at("slot").get<int>();
        require(slot >= 0 && slot < 2, "resident prompt: invalid primary slot");
        const uint64_t base_revision = control.at("revision").get<uint64_t>();
        auto previous = entries.find(key);
        const bool append = base_revision != 0;
        if (append)
            require(previous != entries.end() && previous->second.revision == base_revision
                    && previous->second.slot == slot,
                    "resident prompt: stale prefix reference; reseed complete messages");
        std::string suffix;
        size_t retained = 0;
        if (append) {
            auto partial = body;
            // The qualified template renders non-first system/user/assistant
            // messages independently when thinking is false. A real dummy user
            // satisfies its last-query scan and avoids first-system handling.
            json messages = json::array({{{"role","user"},{"content","resident-prefix"}}});
            for (const auto & message : body.at("messages")) messages.push_back(message);
            partial["messages"] = std::move(messages);
            suffix = render(std::move(partial), opt);
            const std::string dummy = "<|im_start|>user\nresident-prefix<|im_end|>\n";
            require(suffix.compare(0, dummy.size(), dummy)==0, "resident prompt: template prefix changed");
            suffix.erase(0, dummy.size());
            suffix.insert(0, "<|im_end|>\n");
            const auto & old = previous->second;
            require(seam_valid(old.seam_left + suffix, old.seam_left.size()),
                    "resident prompt: append changes tokenizer seam");
            retained = old.prefix_tokens;
        } else {
            suffix = render(body, opt);
        }
        require(!suffix.empty() && suffix.size() <= max_bytes
                && suffix.find(get_media_marker()) == std::string::npos,
                "resident prompt: rendered text is outside bounded profile");
        const size_t cut = suffix.rfind(delimiter);
        require(cut != std::string::npos && seam_valid(suffix, cut),
                "resident prompt: no exact final delimiter seam");
        auto tail = common_tokenize(vocab, suffix, false, true);
        auto full = std::make_shared<std::vector<llama_token>>();
        require(retained + tail.size() <= max_tokens, "resident prompt: token bound exceeded");
        full->reserve(retained + tail.size());
        if (append)
            full->insert(full->end(), previous->second.tokens->begin(), previous->second.tokens->begin()+retained);
        full->insert(full->end(), tail.begin(), tail.end());
        const auto final_tail = common_tokenize(vocab, suffix.substr(cut), false, true);
        require(final_tail.size() <= tail.size()
                && std::equal(final_tail.rbegin(), final_tail.rend(), full->rbegin()),
                "resident prompt: exact token suffix disagrees with whole fragment");
        entry next;
        next.slot = slot; next.revision = ++revision; next.used = ++clock;
        next.prefix_tokens = full->size() - final_tail.size();
        next.tokens = full;
        std::string window = (append ? previous->second.seam_left : std::string()) + suffix.substr(0, cut);
        next.seam_left = window.substr(window.size() > max_spelling ? window.size()-max_spelling : 0);
        // A seed must establish a sufficiently complete left overlap window.
        // Short contexts simply remain on the complete request path.
        require(next.seam_left.size() == max_spelling, "resident prompt: prefix is too short for overlap proof");
        entries[key] = std::move(next);
        while (entries.size() > max_entries) {
            auto oldest = std::min_element(entries.begin(), entries.end(),
                [](const auto & a, const auto & b) { return a.second.used < b.second.used; });
            entries.erase(oldest);
        }
        return {{"input_tokens", full->size()}, {"object","response.input_tokens"},
                {"andrew_resident_prompt", {{"key", key}, {"revision", revision}, {"slot", slot},
                 {"epoch", epoch}, {"mode", append ? "append" : "seed"},
                 {"retained_tokens", retained}, {"tokenized_bytes", suffix.size()},
                 {"rendered_messages", body.at("messages").size()}}}};
    }

    std::shared_ptr<const std::vector<llama_token>> acquire(const llama_vocab * vocab,
            const server_chat_params & opt, uint64_t current_epoch, const json & body) {
        std::lock_guard<std::mutex> lock(mutex);
        qualify(vocab, opt, current_epoch);
        validate_body(body);
        const auto & control = body.at("andrew_resident_prompt");
        const auto key = key_of(control);
        const auto found = entries.find(key);
        require(found != entries.end() && found->second.revision==control.at("revision").get<uint64_t>()
                && control.at("epoch").get<uint64_t>()==epoch
                && found->second.slot==json_value(body,"id_slot",-1),
                "resident prompt: prepared request expired before inference");
        found->second.used = ++clock;
        return found->second.tokens;
    }
};
