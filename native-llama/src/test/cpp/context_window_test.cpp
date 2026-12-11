#include "context_window.h"

#include <iostream>
#include <vector>

int main() {
    // Three mandatory tokens stand for the system prompt and current question.
    // Each retained user/assistant pair adds four tokens.
    const auto render = [](std::size_t dropped) {
        return std::vector<int>(3 + (3 - dropped) * 4);
    };
    const auto trimmed = llumo::fit_prompt(3, 13, 4, render);
    const auto unlimited = llumo::fit_prompt(3, 16, -1, render);
    const auto large_request = llumo::fit_prompt(3, 13, 100, render);
    const auto no_room = llumo::fit_prompt(3, 3, 1, render);
    if (trimmed.dropped_turns != 2 || trimmed.tokens.size() != 7 ||
        unlimited.dropped_turns != 0 || unlimited.tokens.size() != 15 ||
        large_request.dropped_turns != 3 || large_request.tokens.size() != 3 ||
        no_room.dropped_turns != 3 || no_room.tokens.size() != 3) {
        std::cerr << "Prompt fitting failed to preserve the required turns and response budget\n";
        return 1;
    }
}
