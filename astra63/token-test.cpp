#include "llama.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 2) return 1;
    auto p = llama_model_default_params();
    p.n_gpu_layers = 0;
    p.vocab_only = true;
    auto * model = llama_model_load_from_file(argv[1], p);
    if (!model) return 2;
    const auto * vocab = llama_model_get_vocab(model);
    std::mt19937 gen(777);
    const std::vector<std::string> words = {
        "Andrew", " evidence", " restoration", "\n", " . ", " ", "\r\n", "state-",
        "<|im_start|>", "<|im_end|>", "assistant", " .5", "token", "\t", "12345",
        u8"\u00e9", u8"e\u0301", u8"\u4e2d\u6587", u8"\U0001f680", u8"\u05e7",
        " JSON: {\"key\":", "''", "\\", std::string("\0x",2), "<think>", "</think>"
    };
    for (int k=0; k<1024; ++k) {
        std::string text;
        const int n = k == 0 ? 9000 : int(gen()%480);
        for (int i=0; i<n; ++i) {
            if (k==0) {
                text += " ";
                for (int j=0;j<9;++j) text.push_back('a'+gen()%26);
            } else if (k%4==0) {
                text += i%3 ? " source original" : " evidence";
            } else {
                text += words[gen()%words.size()];
            }
        }
        for (int special=0; special<2; ++special) {
            std::vector<llama_token> ids(4*text.size()+16);
            int count=llama_tokenize(vocab,text.data(),text.size(),ids.data(),ids.size(),k%2,special);
            if (count<0) return 3;
            if (fwrite(&count,sizeof(int),1,stdout)!=1 ||
                fwrite(ids.data(),sizeof(llama_token),count,stdout)!=size_t(count)) return 4;
        }
    }
    llama_model_free(model);
    return 0;
}
