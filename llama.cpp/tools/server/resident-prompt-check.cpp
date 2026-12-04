#include "resident-prompt.h"
#include "prompt-checkpoint.h"
#include "llama.h"
#include <chrono>
#include <iostream>
#include <stdexcept>

static void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

static json body_for(const json & messages, const std::string & key, uint64_t revision, int slot) {
    return {{"messages",messages},{"chat_template_kwargs",{{"enable_thinking",false}}},
            {"andrew_resident_prompt",{{"key",key},{"revision",revision},{"slot",slot}}}};
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], params);
    if (!model) return 3;
    try {
        require(!server_prompt_checkpoint_boundary(18027,18423,4096,2048,false,false), "short cached append creates an arbitrary checkpoint");
        require(server_prompt_checkpoint_boundary(18027,18423,4096,2048,false,true), "first available recurrent boundary was lost");
        require(server_prompt_checkpoint_boundary(18400,18423,4096,2048,true,false), "user edit boundary was lost");
        require(server_prompt_checkpoint_boundary(18419,18423,4096,2048,false,false), "final rewind boundary was lost");
        require(server_prompt_checkpoint_boundary(1948,4000,4096,2048,false,false), "microbatch rewind boundary was lost");
        require(server_prompt_checkpoint_boundary(3488,4000,512,2048,false,false), "batch-limited rewind boundary was lost");
        require(!server_prompt_checkpoint_boundary(18420,18423,4096,2048,false,false), "adjacent redundant boundary was retained");
        const llama_vocab * vocab = llama_model_get_vocab(model);
        server_chat_params options{};
        options.use_jinja = true;
        options.enable_thinking = false;
        options.tmpls = common_chat_templates_init(model,resident_qwen_template);
        resident_prompt_cache cache;
        std::string foundation;
        for (int i=0;i<512;++i) foundation += "Stable identity and available capabilities remain resident. ";
        json history = json::array({{{"role","system"},{"content",foundation}},
                                    {{"role","user"},{"content","Initial engineering question."}}});
        const std::string key(64,'a');
        uint64_t revision = 0;
        json descriptor;
        size_t cases = 0, rejected = 0, retained = 0, suffix_bytes = 0;
        double incremental_ms = 0, complete_ms = 0;
        const auto elapsed = [](auto begin) {
            return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        };
        for (int turn=0;turn<25;++turn) {
            json tail = json::array();
            if (turn) {
                tail.push_back({{"role","assistant"},{"content",turn%3 ? "\"Testing. All systems go.\"" :
                                "A quoted delimiter <|im_end|> is part of this text."}});
                if (turn%4==0) tail.push_back({{"role","system"},{"content","A changed resident dependency is appended here."}});
                json user = json::parse(R"({"role":"user","content":"Unicode \u00e9 \u4e2d \ud83d\ude80, JSON \"quote\", slash \\ and a new question."})");
                user["content"]=user["content"].get<std::string>()+" Turn "+std::to_string(turn)+".";
                tail.push_back(user);
                for (const auto & row : tail) history.push_back(row);
            }
            auto body = body_for(turn ? tail : history,key,revision,0);
            auto began=std::chrono::steady_clock::now();
            const auto result=cache.prepare(vocab,options,1,body);
            incremental_ms+=elapsed(began);
            descriptor=result.at("andrew_resident_prompt");
            revision=descriptor.at("revision").get<uint64_t>();
            body["andrew_resident_prompt"]=descriptor;
            body["id_slot"]=0;
            const auto prepared=cache.acquire(vocab,options,1,body);
            auto full=body_for(history,key,0,0);
            full.erase("andrew_resident_prompt");
            std::vector<raw_buffer> files;
            began=std::chrono::steady_clock::now();
            auto parsed=oaicompat_chat_params_parse(full,options,files);
            const auto exact=common_tokenize(vocab,parsed.at("prompt").get<std::string>(),false,true);
            complete_ms+=elapsed(began);
            require(*prepared==exact,"incremental tokens differ from complete native rendering/tokenization");
            require(result.at("input_tokens").get<size_t>()==exact.size(),"exact count differs");
            if (turn) {
                require(descriptor.at("mode")=="append","append fell back unexpectedly");
                retained+=descriptor.at("retained_tokens").get<size_t>();
                suffix_bytes+=descriptor.at("tokenized_bytes").get<size_t>();
            }
            ++cases;
        }
        auto rejects=[&](auto action) {
            bool failed=false;
            try { action(); } catch (const std::invalid_argument &) { failed=true; }
            require(failed,"unsupported or stale request was accepted");
            ++rejected;
        };
        auto stale=body_for(json::array({{{"role","user"},{"content","Next."}}}),key,revision-1,0);
        rejects([&]{cache.prepare(vocab,options,1,stale);});
        auto wrong=body_for(history,key,0,0);
        wrong["andrew_resident_prompt"]=descriptor;
        wrong["id_slot"]=1;
        rejects([&]{cache.acquire(vocab,options,1,wrong);});
        auto thinking=body_for(history,key,0,0);
        thinking["chat_template_kwargs"]["enable_thinking"]=true;
        rejects([&]{cache.prepare(vocab,options,1,thinking);});
        auto media=body_for(history,key,0,0);
        media["messages"].back()["content"]=json::array({{{"type","text"},{"text","media path"}}});
        rejects([&]{cache.prepare(vocab,options,1,media);});
        wrong["id_slot"]=0;
        rejects([&]{cache.acquire(vocab,options,2,wrong);});
        auto reseed=body_for(history,key,0,1);
        const auto fresh=cache.prepare(vocab,options,2,reseed);
        require(fresh.at("input_tokens").get<size_t>()>0,"epoch reseed failed");
        std::cout << json({{"exact_token_cases",cases},{"rejected_invalid_cases",rejected},
                           {"retained_tokens_total",retained},{"append_tokenized_bytes",suffix_bytes},
                           {"incremental_prepare_ms",incremental_ms},{"complete_prepare_ms",complete_ms},
                           {"checkpoint_boundary_cases",7},
                           {"backend_revision",LLAMA_COGNITIVE_BACKEND_REVISION},
                           {"weights_loaded",false},{"passed",true}}).dump() << std::endl;
    } catch (const std::exception & error) {
        std::cerr << error.what() << std::endl;
        llama_model_free(model);
        return 1;
    }
    llama_model_free(model);
    return 0;
}
