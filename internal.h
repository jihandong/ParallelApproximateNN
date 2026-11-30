#ifndef PARALLEL_APPROXIMATE_NN_INTERNAL_H_
#define PARALLEL_APPROXIMATE_NN_INTERNAL_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

struct IVFImpl {
    std::function<void()> train;
    std::function<void()> add;
    std::function<void()> search;
};

// The data buffers must outlive the returned callbacks.
IVFImpl make_faiss_impl(const std::vector<float>& database,
    const std::vector<float>& queries, std::vector<std::int64_t>& neighbors,
    std::size_t dimension, std::size_t nlist, std::size_t nprobe,
    std::size_t k, int threads);
IVFImpl make_customized_impl(const std::vector<float>& database,
    const std::vector<float>& queries, std::vector<std::int64_t>& neighbors,
    std::size_t dimension, std::size_t nlist, std::size_t nprobe,
    std::size_t k, int threads);

namespace customized {

inline constexpr std::size_t squared_l2_width =
#if defined(__AVX512F__)
    8;
#elif defined(__AVX__)
    4;
#elif defined(__SSE2__) || defined(_M_X64)
    2;
#else
    1;
#endif

static inline double squared_l2(const float* lhs, const float* rhs,
    std::size_t dimension) {
    // Keep two independent groups of sums to reduce the add dependency chain.
    constexpr auto lanes = 2 * squared_l2_width;
    double sums[lanes] = {0.0};
    std::size_t i = 0;
    for (; dimension - i >= lanes; i += lanes) {
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            const double diff = static_cast<double>(lhs[i + lane]) - rhs[i + lane];
            sums[lane] += diff * diff;
        }
    }
    double distance = 0.0;
    for (const auto sum : sums)
        distance += sum;
    for (; i < dimension; ++i) { // residuals
        const double diff = static_cast<double>(lhs[i]) - rhs[i];
        distance += diff * diff;
    }
    return distance;
}

std::vector<float> sample_rows(const std::vector<float>& database,
    std::size_t dimension, std::size_t nlist);
std::vector<float> init_centroids(const std::vector<float>& sample,
    std::size_t dimension, std::size_t nlist);
void lloyd(const std::vector<float>& sample, std::size_t dimension,
    std::size_t nlist, std::vector<float>& centroids);

struct InvertedList {
    std::vector<std::size_t> ids;
    std::vector<float> vectors;
};

std::vector<InvertedList> build_ivf(
    const std::vector<float>& database, const std::vector<float>& centroids,
    std::size_t dimension, std::size_t nlist);
void search_ivf(const std::vector<float>& queries,
    const std::vector<float>& centroids, const std::vector<InvertedList>& ivf,
    std::size_t dimension, std::size_t nlist, std::size_t nprobe,
    std::size_t k, std::vector<std::int64_t>& neighbors);

}  // namespace customized

#endif  // PARALLEL_APPROXIMATE_NN_INTERNAL_H_
