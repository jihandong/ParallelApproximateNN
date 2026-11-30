#include "internal.h"

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#if PROFILING_MODE
#include <iostream>
#endif

IVFImpl make_customized_impl(const std::vector<float>& database,
    const std::vector<float>& queries, std::vector<std::int64_t>& neighbors,
    std::size_t dimension, std::size_t nlist, std::size_t nprobe,
    std::size_t k, int threads) {
    // Set the worker count before Parlay creates its scheduler.
    const auto value = std::to_string(threads);
#ifdef _WIN32
    const auto status = _putenv_s("PARLAY_NUM_THREADS", value.c_str());
#else
    const auto status = setenv("PARLAY_NUM_THREADS", value.c_str(), 1);
#endif
    if (status != 0) {
        throw std::runtime_error("Could not set PARLAY_NUM_THREADS");
    }
#if PROFILING_MODE
    std::clog << "Squared L2 target width: "
        << customized::squared_l2_width << " double lanes\n";
#endif
    const auto trained_centroids = std::make_shared<std::vector<float>>();
    const auto ivf = std::make_shared<std::vector<customized::InvertedList>>();
    return {
        .train = [&database, dimension, nlist, trained_centroids] {
            const auto sample = customized::sample_rows(database, dimension, nlist);
            auto centroids = customized::init_centroids(sample, dimension, nlist);
            customized::lloyd(sample, dimension, nlist, centroids);
#if PROFILING_MODE
            std::clog << "Sampled " << sample.size() / dimension
                << " rows for K-means training.\n"
                << "Initialized " << nlist
                << " centroids.\n";
#endif
            *trained_centroids = std::move(centroids);
        },
        .add = [&database, dimension, nlist, trained_centroids, ivf] {
            *ivf = customized::build_ivf(database,
                *trained_centroids, dimension, nlist);
        },
        .search = [&queries, &neighbors, dimension, nlist, nprobe, k,
                       trained_centroids, ivf] {
            customized::search_ivf(queries, *trained_centroids, *ivf,
                dimension, nlist, nprobe, k, neighbors);
        }
    };
}
