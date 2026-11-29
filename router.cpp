#include "moe.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>

namespace {

bool has_extent(std::size_t elements, std::size_t rows, std::size_t columns) {
    return elements % columns == 0 && elements / columns == rows;
}

void validate_route_grid(const Workload& work) {
    if (work.ranks == 0 || work.tokens_per_rank == 0) {
        throw std::runtime_error("workload needs at least one rank and one token per rank");
    }
    if (!has_extent(work.routes.size(), work.ranks, work.ranks)) {
        throw std::runtime_error("rank-pair grid shape does not match the rank count");
    }
}

} // namespace

void validate_workload(const Workload& work) {
    validate_route_grid(work);
    if (work.activations.size() % width != 0 ||
        !has_extent(work.activations.size() / width, work.ranks, work.tokens_per_rank)) {
        throw std::runtime_error("activation shape does not match the rank and token counts");
    }
    constexpr auto weights_per_rank = experts_per_rank * width * hidden;
    if (!has_extent(work.up.size(), work.ranks, weights_per_rank) ||
        !has_extent(work.down.size(), work.ranks, weights_per_rank)) {
        throw std::runtime_error("expert weight shape does not match the rank count");
    }
    struct TokenGate {
        std::size_t count = 0;
        std::size_t last_expert = 0;
        double weight = 0;
    };
    std::vector<TokenGate> gates(work.activations.size() / width);
    for (std::size_t pair = 0; pair < work.routes.size(); ++pair) {
        const auto source = pair / work.ranks;
        const auto destination = pair % work.ranks;
        for (const auto& route : work.routes[pair]) {
            if (route.token / work.tokens_per_rank != source) {
                throw std::runtime_error("route token belongs to the wrong source rank");
            }
            if (route.expert / experts_per_rank != destination) {
                throw std::runtime_error("route expert belongs to the wrong destination rank");
            }
            if (!std::isfinite(route.weight)) {
                throw std::runtime_error("nonfinite route weight");
            }
            if (route.weight <= 0 || route.weight > 1) {
                throw std::runtime_error("route weight must be in (0, 1]");
            }
            auto& gate = gates[route.token];
            if (gate.count == 2 || (gate.count == 1 && gate.last_expert == route.expert)) {
                throw std::runtime_error("a token can route to at most two distinct experts");
            }
            ++gate.count;
            gate.last_expert = route.expert;
            gate.weight += route.weight;
        }
    }
    for (const auto& gate : gates) {
        if (gate.count != 0 && std::abs(gate.weight - 1.0) > 1e-6) {
            throw std::runtime_error("route weights must sum to one");
        }
    }
}

void make_routes(Workload& work, bool balanced, std::optional<std::size_t> capacity) {
    validate_route_grid(work);
    if (work.tokens_per_rank > std::numeric_limits<std::size_t>::max() / work.ranks) {
        throw std::runtime_error("token count overflows the rank layout");
    }
    const std::size_t expert_count = work.ranks * experts_per_rank;
    const std::size_t tokens = work.ranks * work.tokens_per_rank;
    if (capacity && tokens > std::vector<float>{}.max_size() / expert_count) {
        throw std::runtime_error("routing score grid is too large");
    }
    std::vector<std::size_t> load(expert_count);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> noise(-1.0f, 1.0f);
    const double fair_share = 2.0 * static_cast<double>(tokens) / expert_count;
    for (auto& peer : work.routes) peer.clear();

    const auto fill_scores = [&](std::span<float> scores) {
        for (std::size_t expert = 0; expert < expert_count; ++expert) {
            // Skew scores toward the first shard to exercise expert hot spots.
            scores[expert] = noise(rng) + (expert < experts_per_rank ? 0.8f : 0.0f);
        }
    };
    const auto select = [&](std::span<const float> scores, std::size_t exclude) {
        double best = -std::numeric_limits<double>::infinity();
        std::size_t chosen = expert_count;
        for (std::size_t expert = 0; expert < expert_count; ++expert) {
            if (expert == exclude || (capacity && load[expert] >= *capacity)) continue;
            const double score = scores[expert] - (balanced ? 1.5 * load[expert] / fair_share : 0.0);
            if (score > best) {
                best = score;
                chosen = expert;
            }
        }
        if (chosen != expert_count) ++load[chosen];
        return chosen;
    };
    const auto append = [&](std::size_t token, std::size_t expert, float weight) {
        const auto source = token / work.tokens_per_rank;
        const auto destination = expert / experts_per_rank;
        work.routes[source * work.ranks + destination].push_back({token, expert, weight});
    };
    const auto emit = [&](std::size_t token, std::span<const float> scores,
                          std::size_t first, std::size_t second) {
        if (second == expert_count) {
            append(token, first, 1.0f);
            return;
        }
        const auto max_score = std::max(scores[first], scores[second]);
        const float first_weight = std::exp(scores[first] - max_score);
        const float second_weight = std::exp(scores[second] - max_score);
        append(token, first, first_weight / (first_weight + second_weight));
        append(token, second, second_weight / (first_weight + second_weight));
    };

    if (!capacity) {
        std::vector<float> scores(expert_count);
        for (std::size_t token = 0; token < tokens; ++token) {
            fill_scores(scores);
            const auto first = select(scores, expert_count);
            const auto second = select(scores, first);
            emit(token, scores, first, second);
        }
        return;
    }

    std::vector<float> logits(tokens * expert_count);
    const auto scores_at = [&](std::size_t token) {
        return std::span(logits).subspan(token * expert_count, expert_count);
    };
    for (std::size_t token = 0; token < tokens; ++token) fill_scores(scores_at(token));
    // Give every token a first slot before filling second slots. Round-robin
    // source ranks so early source ranks do not take the entire budget.
    const auto token_at = [&](std::size_t order) {
        return (order % work.ranks) * work.tokens_per_rank + order / work.ranks;
    };
    std::vector<std::size_t> primary(tokens);
    for (std::size_t order = 0; order < tokens; ++order) {
        const auto token = token_at(order);
        primary[token] = select(scores_at(token), expert_count);
    }
    for (std::size_t order = 0; order < tokens; ++order) {
        const auto token = token_at(order);
        if (primary[token] == expert_count) continue;
        const auto scores = scores_at(token);
        emit(token, scores, primary[token], select(scores, primary[token]));
    }
}

Difference difference(const std::vector<float>& left, const std::vector<float>& right) {
    if (left.size() != right.size()) throw std::runtime_error("expert output shape mismatch");
    Difference errors;
    for (std::size_t i = 0; i < left.size(); ++i) {
        if (!std::isfinite(left[i]) || !std::isfinite(right[i])) {
            throw std::runtime_error("nonfinite expert output at element " + std::to_string(i));
        }
        const double error = static_cast<double>(left[i]) - right[i];
        errors.max_abs = std::max(errors.max_abs, std::abs(error));
        errors.rms_abs += error * error;
    }
    errors.rms_abs = std::sqrt(errors.rms_abs / left.size());
    return errors;
}

void require_exact_match(const std::vector<float>& rowwise, const std::vector<float>& packed) {
    if (difference(rowwise, packed).max_abs != 0) {
        throw std::runtime_error("rowwise and packed CPU outputs differ");
    }
}
