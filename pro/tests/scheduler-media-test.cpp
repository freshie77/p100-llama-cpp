#include "../../llama.cpp/tools/server/server-common.h"
#include "../../llama.cpp/tools/server/cognitive-prefill-budget.h"

#include <cassert>
#include <iostream>

int main() {
    const llama_tokens text = {1, 2, 3};
    server_tokens ordinary(text, false);
    server_tokens vision_enabled_text(text, true);
    server_tokens empty_vision_text(llama_tokens{}, true);
    server_cognitive_prefill_budget budget("100");

    assert(!ordinary.has_mtmd && !ordinary.has_media());
    assert(vision_enabled_text.has_mtmd && !vision_enabled_text.has_media());
    assert(empty_vision_text.has_mtmd && !empty_vision_text.has_media());
    assert(vision_enabled_text.get_text_tokens() == text);
    assert(budget.limit(2048, 2048, !vision_enabled_text.has_media()) == 64);
    assert(budget.limit(2048, 2048, !vision_enabled_text.has_mtmd) == 2048);

    // Real image/audio construction belongs to the private-server model test.
    std::cout << "scheduler text with multimodal wrapper: PASS (real server_tokens constructor; baseline predicate excluded text)\n";
}
