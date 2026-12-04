/*!
 * Copyright (c) 2026 LightGBM contributors.
 * \file feature_comparisons.hpp
 * \brief Small, bounded CPU kernels for screening cross-feature comparisons.
 */
#ifndef LIGHTGBM_FEATURE_COMPARISONS_HPP_
#define LIGHTGBM_FEATURE_COMPARISONS_HPP_

#include <LightGBM/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace LightGBM {
namespace comparison {

enum Operation : int32_t {
  kGreater = 0,
  kLess = 1,
  kDifference = 2,
  kDifferenceGreater = 3
};

struct Candidate {
  int32_t operation;
  int32_t first;
  int32_t second;
  int32_t third;
};

struct Statistics {
  double gradient = 0.0;
  double hessian = 0.0;
  int32_t count = 0;

  void Add(double gradient_value, double hessian_value) {
    gradient += gradient_value;
    hessian += hessian_value;
    ++count;
  }

  void Subtract(const Statistics& other) {
    gradient -= other.gradient;
    hessian -= other.hessian;
    count -= other.count;
  }
};

struct ScreeningRow {
  int32_t index;
  int32_t group;
  double gradient;
  double hessian;
};

inline bool IsValidOperation(int32_t operation) {
  return operation >= kGreater && operation <= kDifferenceGreater;
}

inline int ComparisonThreads(int requested) {
  if (requested <= 0) {
    return OMP_NUM_THREADS();
  }
  return LGBM_MAX_NUM_THREADS > 0 ? std::min(requested, LGBM_MAX_NUM_THREADS) : requested;
}

inline void ValidateArguments(int32_t nrow, int32_t ncol, const double* columns,
                              int32_t n_candidates, const int32_t* candidates) {
  if (nrow <= 0 || ncol <= 0 || columns == nullptr) {
    throw std::runtime_error("comparison kernels require a non-empty column-major matrix");
  }
  if (n_candidates < 0 || (n_candidates > 0 && candidates == nullptr)) {
    throw std::runtime_error("comparison candidate descriptors are invalid");
  }
  for (int32_t candidate_index = 0; candidate_index < n_candidates; ++candidate_index) {
    const int32_t* descriptor = candidates + static_cast<int64_t>(4) * candidate_index;
    if (!IsValidOperation(descriptor[0]) || descriptor[1] < 0 || descriptor[1] >= ncol ||
        descriptor[2] < 0 || descriptor[2] >= ncol ||
        (descriptor[0] == kDifferenceGreater &&
         (descriptor[3] < 0 || descriptor[3] >= ncol))) {
      throw std::runtime_error("comparison candidate references an invalid feature or operation");
    }
  }
}

inline double TransformValue(const double* columns, int32_t nrow,
                             const Candidate& candidate, int32_t row) {
  const double first = columns[static_cast<int64_t>(candidate.first) * nrow + row];
  const double second = columns[static_cast<int64_t>(candidate.second) * nrow + row];
  if (!std::isfinite(first) || !std::isfinite(second)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  switch (candidate.operation) {
    case kGreater:
      return first > second ? 1.0 : 0.0;
    case kLess:
      return first < second ? 1.0 : 0.0;
    case kDifference: {
      const double difference = first - second;
      return std::isfinite(difference) ? difference : std::numeric_limits<double>::quiet_NaN();
    }
    case kDifferenceGreater: {
      const double third = columns[static_cast<int64_t>(candidate.third) * nrow + row];
      if (!std::isfinite(third)) {
        return std::numeric_limits<double>::quiet_NaN();
      }
      const double difference = first - second;
      if (!std::isfinite(difference)) {
        return std::numeric_limits<double>::quiet_NaN();
      }
      return difference > third ? 1.0 : 0.0;
    }
    default:
      return std::numeric_limits<double>::quiet_NaN();
  }
}

inline Candidate ReadCandidate(const int32_t* descriptors, int32_t candidate_index) {
  const int32_t* descriptor = descriptors + static_cast<int64_t>(4) * candidate_index;
  return {descriptor[0], descriptor[1], descriptor[2], descriptor[3]};
}

inline double SquaredGradientOverHessian(const Statistics& statistics) {
  if (statistics.hessian <= 0.0) {
    return 0.0;
  }
  const double square = statistics.gradient * statistics.gradient;
  if (std::isfinite(square)) {
    return square / statistics.hessian;
  }
  const double scaled = statistics.gradient / std::sqrt(statistics.hessian);
  return scaled * scaled;
}

inline double Gain(const Statistics& total, const Statistics& left,
                   int32_t min_leaf, bool missing_goes_left,
                   const Statistics& missing) {
  Statistics actual_left = left;
  Statistics actual_right = total;
  actual_right.Subtract(left);
  actual_right.Subtract(missing);
  if (missing_goes_left) {
    actual_left.gradient += missing.gradient;
    actual_left.hessian += missing.hessian;
    actual_left.count += missing.count;
  } else {
    actual_right.gradient += missing.gradient;
    actual_right.hessian += missing.hessian;
    actual_right.count += missing.count;
  }
  if (actual_left.count < min_leaf || actual_right.count < min_leaf ||
      actual_left.hessian <= 0.0 || actual_right.hessian <= 0.0) {
    return -std::numeric_limits<double>::infinity();
  }
  return SquaredGradientOverHessian(actual_left) +
         SquaredGradientOverHessian(actual_right) -
         SquaredGradientOverHessian(total);
}

template <typename Output>
inline void Transform(int32_t nrow, int32_t ncol, const double* columns,
                      int32_t n_candidates, const int32_t* candidates,
                      int32_t num_threads, int64_t output_stride, Output* output) {
  ValidateArguments(nrow, ncol, columns, n_candidates, candidates);
  if ((output == nullptr && n_candidates > 0) || output_stride < nrow ||
      output_stride > std::numeric_limits<int64_t>::max() / std::max<int32_t>(1, n_candidates)) {
    throw std::runtime_error("comparison transform output or stride is invalid");
  }
  const int threads = ComparisonThreads(num_threads);
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(threads) schedule(static)
  for (int32_t candidate_index = 0; candidate_index < n_candidates; ++candidate_index) {
    OMP_LOOP_EX_BEGIN();
    const Candidate candidate = ReadCandidate(candidates, candidate_index);
    Output* output_column = output + candidate_index * output_stride;
    for (int32_t row = 0; row < nrow; ++row) {
      output_column[row] = static_cast<Output>(TransformValue(columns, nrow, candidate, row));
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

inline void Score(int32_t nrow, int32_t ncol, const double* columns,
                  const double* gradients, const double* hessians,
                  const int32_t* groups, int32_t n_groups,
                  int32_t n_candidates, const int32_t* candidates,
                  int32_t min_leaf, int32_t num_threads, double* scores) {
  ValidateArguments(nrow, ncol, columns, n_candidates, candidates);
  if (gradients == nullptr || hessians == nullptr || scores == nullptr || min_leaf <= 0 ||
      n_groups < 0 || n_groups > 8 || (n_groups > 0 && groups == nullptr)) {
    throw std::runtime_error("comparison score arguments are invalid");
  }
  if (n_groups > 0) {
    for (int32_t row = 0; row < nrow; ++row) {
      if (groups[row] < 0 || groups[row] >= n_groups) {
        throw std::runtime_error("comparison group id is out of range");
      }
    }
  }
  const int32_t output_groups = n_groups + 1;
  std::vector<Statistics> totals(output_groups);
  std::vector<ScreeningRow> active_rows;
  active_rows.reserve(nrow);
  for (int32_t row = 0; row < nrow; ++row) {
    const double gradient = gradients[row];
    const double hessian = hessians[row];
    if (!std::isfinite(gradient) || !std::isfinite(hessian) || hessian <= 0.0) {
      continue;
    }
    const int32_t group = n_groups > 0 ? groups[row] + 1 : 0;
    active_rows.push_back({row, group, gradient, hessian});
    totals[0].Add(gradient, hessian);
    if (group != 0) totals[group].Add(gradient, hessian);
  }
  const int threads = ComparisonThreads(num_threads);
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(threads) schedule(static)
  for (int32_t candidate_index = 0; candidate_index < n_candidates; ++candidate_index) {
    OMP_LOOP_EX_BEGIN();
    const Candidate candidate = ReadCandidate(candidates, candidate_index);
    double* candidate_scores = scores + static_cast<int64_t>(candidate_index) * output_groups;
    std::fill(candidate_scores, candidate_scores + output_groups, 0.0);

    double lower = std::numeric_limits<double>::infinity();
    double upper = -std::numeric_limits<double>::infinity();
    if (candidate.operation == kDifference) {
      for (const auto& row : active_rows) {
        const double value = TransformValue(columns, nrow, candidate, row.index);
        if (std::isfinite(value)) {
          lower = std::min(lower, value);
          upper = std::max(upper, value);
        }
      }
    }
    const int32_t bins = candidate.operation == kDifference ? (lower < upper ? 64 : 1) : 2;
    std::vector<Statistics> missing(output_groups);
    std::vector<Statistics> histograms(static_cast<size_t>(output_groups) * bins);

    for (const auto& row : active_rows) {
      const int32_t group = row.group;
      const double value = TransformValue(columns, nrow, candidate, row.index);
      const double gradient = row.gradient;
      const double hessian = row.hessian;
      if (!std::isfinite(value)) {
        missing[0].Add(gradient, hessian);
        if (group != 0) missing[group].Add(gradient, hessian);
        continue;
      }
      int32_t bin = 0;
      if (candidate.operation == kDifference) {
        if (lower < upper) {
          const double scale = std::max(std::fabs(lower), std::fabs(upper));
          const double normalized = ((value / scale) - (lower / scale)) /
                                    ((upper / scale) - (lower / scale));
          if (normalized <= 0.0) {
            bin = 0;
          } else if (normalized >= 1.0) {
            bin = bins - 1;
          } else {
            bin = static_cast<int32_t>(normalized * bins);
          }
        }
      } else {
        bin = value > 0.5 ? 1 : 0;
      }
      histograms[bin].Add(gradient, hessian);
      if (group != 0) histograms[static_cast<size_t>(group) * bins + bin].Add(gradient, hessian);
    }

    for (int32_t group = 0; group < output_groups; ++group) {
      Statistics left;
      double best = 0.0;
      if (bins == 1 && missing[group].count > 0) {
        best = std::max(best, Gain(totals[group], left, min_leaf, true, missing[group]));
      }
      for (int32_t bin = 0; bin < bins - 1; ++bin) {
        left.gradient += histograms[static_cast<size_t>(group) * bins + bin].gradient;
        left.hessian += histograms[static_cast<size_t>(group) * bins + bin].hessian;
        left.count += histograms[static_cast<size_t>(group) * bins + bin].count;
        best = std::max(best, Gain(totals[group], left, min_leaf, true, missing[group]));
        best = std::max(best, Gain(totals[group], left, min_leaf, false, missing[group]));
      }
      candidate_scores[group] = best;
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

}  // namespace comparison
}  // namespace LightGBM

#endif  // LIGHTGBM_FEATURE_COMPARISONS_HPP_
