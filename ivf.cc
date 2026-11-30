#include "internal.h"

#include <parlay/parallel.h>

#include <algorithm>
#include <array>
#include <queue>
#include <utility>

#if PROFILING_MODE
#include <chrono>
#include <cstdio>
#endif

namespace customized {

std::vector<InvertedList> build_ivf(
    const std::vector<float>& database, const std::vector<float>& centroids,
    std::size_t dimension, std::size_t nlist) {
#if PROFILING_MODE
    using Clock = std::chrono::steady_clock;
    const auto assign_start = Clock::now();
#endif

    const auto nb_samples = database.size() / dimension;
    std::vector<std::size_t> buckets(nb_samples); // NOTE: can be really large
    parlay::parallel_for(0, nb_samples, [&](std::size_t i) {
        const auto* row = database.data() + i * dimension;
        std::size_t nearest = 0;
        float best_dist = F32INF;
        for (std::size_t j = 0; j < nlist; ++j) {
            const auto* centroid = centroids.data() + j * dimension;
            const auto distance = squared_l2(row, centroid, dimension);
            if (distance < best_dist) {
                nearest = j;
                best_dist = distance;
            }
        }
        buckets[i] = nearest;
    });

#if PROFILING_MODE
    const auto group_start = Clock::now();
#endif

    // XXX: bucket filling can be parallel, benefits uncertain
    std::vector<InvertedList> inverted_lists(nlist);
    for (std::size_t i = 0; i < nb_samples; ++i)
        inverted_lists[buckets[i]].ids.push_back(i);

    // Pack each list's vectors in the same order as its IDs.
    for (auto& list : inverted_lists) {
        list.vectors.reserve(list.ids.size() * dimension);
        for (const auto id : list.ids) {
            const auto* row = database.data() + id * dimension;
            list.vectors.insert(list.vectors.end(), row, row + dimension);
        }
    }

#if PROFILING_MODE
    const auto group_end = Clock::now();
    using Millis = std::chrono::duration<double, std::milli>;
    std::printf("IVF Add profiling (ms): assign=%.6f, group=%.6f\n",
        Millis(group_start - assign_start).count(),
        Millis(group_end - group_start).count());
#endif
    return inverted_lists;
}

void search_ivf(const std::vector<float>& queries,
    const std::vector<float>& centroids, const std::vector<InvertedList>& ivf,
    std::size_t dimension, std::size_t nlist, std::size_t nprobe,
    std::size_t k, std::vector<std::int64_t>& neighbors) {
    using Candidate = std::pair<float, std::size_t>;
    constexpr std::size_t QUERY_BATCH = 32;
    constexpr std::size_t PT_BLOCK = 32;

    const auto nb_queries = queries.size() / dimension;
#if PROFILING_MODE
    using Clock = std::chrono::steady_clock;
    const auto probe_start = Clock::now();
#endif

    // Select the lists for every query before grouping scan work.
    std::vector<std::size_t> selected_lists(nb_queries * nprobe);
    parlay::parallel_for(0, nb_queries, [&](std::size_t i) {
        const auto* query = queries.data() + i * dimension;
        std::vector<Candidate> probes(nlist);
        for (std::size_t j = 0; j < nlist; ++j) {
            const auto* centroid = centroids.data() + j * dimension;
            probes[j] = {squared_l2(query, centroid, dimension), j};
        }
        // XXX: might be optimizable
        std::partial_sort(probes.begin(), probes.begin() + nprobe, probes.end());
        for (std::size_t j = 0; j < nprobe; ++j)
            selected_lists[i * nprobe + j] = probes[j].second;
    });

#if PROFILING_MODE
    const auto scan_start = Clock::now();
#endif
    parlay::blocked_for(0, nb_queries, QUERY_BATCH,
        [&](std::size_t, std::size_t begin, std::size_t end) {
            // Group the batch's queries by the lists they selected.
            std::vector<std::vector<std::size_t>> requests(nlist);
            for (std::size_t i = begin; i < end; ++i)
                for (std::size_t j = 0; j < nprobe; ++j)
                    requests[selected_lists[i * nprobe + j]].push_back(i);

            // XXX: max-heap impl, not the best algorithm for top-k
            std::array<std::priority_queue<Candidate>, QUERY_BATCH> heaps;
            // Reuse each row block across the queries that selected its list.
            for (std::size_t j = 0; j < nlist; ++j) {
                if (requests[j].empty()) continue;
                const auto& cluster = ivf[j]; // NOTE: likely load into cache
                for (std::size_t first = 0; first < cluster.ids.size(); first += PT_BLOCK) {
                    const auto stop = first + std::min(PT_BLOCK, cluster.ids.size() - first);
                    for (const auto i : requests[j]) {
                        const auto* query = queries.data() + i * dimension;
                        const auto* point = cluster.vectors.data() + first * dimension;
                        auto& best = heaps[i - begin];
                        for (std::size_t r = first; r < stop; ++r) {
                            const Candidate candidate{
                                squared_l2(query, point, dimension), cluster.ids[r]};
                            point += dimension;
                            if (best.size() < k) {
                                best.push(candidate);
                            } else if (candidate < best.top()) {
                                best.pop();
                                best.push(candidate);
                            }
                        }
                    }
                }
            }

            // Write nearest IDs first and mark missing results.
            for (std::size_t i = begin; i < end; ++i) {
                auto& best = heaps[i - begin];
                auto* result = neighbors.data() + i * k;
                std::fill(result + best.size(), result + k, -1);
                while (!best.empty()) {
                    result[best.size() - 1] = static_cast<std::int64_t>(best.top().second);
                    best.pop();
                }
            }
        });

#if PROFILING_MODE
    const auto scan_end = Clock::now();
    using Millis = std::chrono::duration<double, std::milli>;
    std::printf("IVF Search profiling (ms): probe=%.6f, scan=%.6f\n",
        Millis(scan_start - probe_start).count(),
        Millis(scan_end - scan_start).count());
#endif
}

}  // namespace customized
