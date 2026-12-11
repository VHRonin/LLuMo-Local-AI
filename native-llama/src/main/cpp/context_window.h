#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>

namespace llumo {

template<typename Tokens>
struct FittedPrompt {
    Tokens tokens;
    std::size_t dropped_turns;
};

// Render each candidate with the model's template, since trimming can change role delimiters.
template<typename Render>
auto fit_prompt(std::size_t turns, std::size_t context, int limit, Render render) {
    auto required = render(turns);
    using Result = FittedPrompt<decltype(required)>;
    if (required.size() >= context || turns == 0) {
        return Result{std::move(required), turns};
    }

    const auto reserve = limit < 0 ? 1 : std::min<std::size_t>(limit, context - required.size());
    const auto prompt_budget = context - reserve;
    for (std::size_t dropped = 0; dropped < turns; ++dropped) {
        auto candidate = render(dropped);
        if (candidate.size() <= prompt_budget) {
            return Result{std::move(candidate), dropped};
        }
    }
    return Result{std::move(required), turns};
}

} // namespace llumo
