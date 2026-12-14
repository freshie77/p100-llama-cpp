#include "../llama.cpp/tools/server/cognitive-prefill-budget.h"

#include <cassert>
#include <iostream>
#include <limits>

int main() {
    server_cognitive_prefill_budget disabled(nullptr);
    assert(!disabled.enabled());
    assert(disabled.limit(4096, 2048, true) == 4096);
    assert(server_cognitive_prefill_budget("0").limit(4096, 2048, true) == 4096);

    const char * invalid[] = {"", "abc", "-1", "0.5", "3001", "nan", "NaN", "inf", "1e999", "1e-999", "100ms", "100 "};
    for (const char * value : invalid) {
        bool rejected = false;
        try {
            server_cognitive_prefill_budget candidate(value);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        assert(rejected);
    }
    assert(server_cognitive_prefill_budget("1").target_ms == 1);
    assert(server_cognitive_prefill_budget("1000").target_ms == 1000);
    assert(server_cognitive_prefill_budget("1500").target_ms == 1500);
    assert(server_cognitive_prefill_budget("3000").target_ms == 3000);
    assert(server_cognitive_prefill_budget("100.5").target_ms == 100.5);

    server_cognitive_prefill_budget budget("100");
    // Baseline has a 2048-token physical batch before it checks queued work.
    assert(budget.limit(2048, 2048, true) == 64);
    assert(budget.limit(2048, 2048, false) == 2048);
    assert(budget.limit(16, 2048, true) == 16);
    assert(budget.limit(4096, 16, true) == 16);
    assert(budget.limit(0, 2048, true) == 0);
    assert(budget.limit(2048, 0, true) == 2048);

    budget.observe(64, 64000);
    assert(budget.cost_us == 1000);
    assert(budget.limit(2048, 2048, true) == 100);
    assert(budget.limit(2048, 2048, false) == 2048);
    budget.observe(32, 128000);
    assert(budget.cost_us == 4000);
    assert(budget.limit(2048, 2048, true) == 32);
    budget.observe(64, 64000);
    assert(budget.cost_us == 3625);

    const double before_invalid = budget.cost_us;
    budget.observe(0, 100);
    budget.observe(-1, 100);
    budget.observe(64, -1);
    budget.observe(64, 0);
    budget.observe(64, std::numeric_limits<double>::infinity());
    budget.observe(64, std::numeric_limits<double>::quiet_NaN());
    assert(budget.cost_us == before_invalid);

    budget.cost_us = std::numeric_limits<double>::quiet_NaN();
    assert(budget.limit(2048, 2048, true) == 64);
    budget.observe(64, 64000);
    assert(budget.cost_us == 1000);
    budget.cost_us = std::numeric_limits<double>::infinity();
    assert(budget.limit(2048, 2048, true) == 64);
    budget.observe(64, 1e-300);
    assert(budget.limit(2048, 2048, true) == 2048);
    budget.cost_us = 1e300;
    assert(budget.limit(2048, 2048, true) == 32);

    server_cognitive_prefill_budget balanced("2000");
    balanced.observe(64, 128000);
    assert(balanced.cost_us == 2000);
    assert(balanced.limit(4096, 4096, true) == 1000);
    assert(balanced.limit(4096, 4096, false) == 4096);

    server_cognitive_prefill_budget steady("1000");
    steady.observe(64, 128000);
    assert(steady.cost_us == 2000);
    assert(steady.limit(2048, 2048, true) == 500);
    steady.observe(1, 180000, true);
    assert(steady.cost_us == 2000);
    assert(steady.limit(2048, 2048, true) == 500);
    steady.observe(400, 1200000, false);
    assert(steady.cost_us == 3000);
    assert(steady.limit(2048, 2048, true) == 333);

    server_cognitive_prefill_budget only_terminal("1000");
    only_terminal.observe(1, 180000, true);
    assert(only_terminal.cost_us == 0);
    assert(only_terminal.limit(2048, 2048, true) == 64);

    for (int batch = 1; batch <= 4096; ++batch) {
        for (int ubatch : {1, 16, 32, 64, 256, 2048}) {
            int result = budget.limit(batch, ubatch, true);
            assert(result >= 1);
            assert(result <= batch && result <= ubatch);
            assert(budget.limit(batch, ubatch, false) == batch);
        }
    }
    std::cout << "scheduler prefill policy: PASS (configuration, cold-start, adaptation, bounds, foreground exclusion)\n";
}
