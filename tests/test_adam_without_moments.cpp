/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda/sh_layout.cuh"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "optimizer/adam_optimizer.hpp"

#include <algorithm>
#include <cstdint>
#include <gtest/gtest.h>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace lfs::core;
using namespace lfs::training;

namespace {

    SplatData create_adam_test_splat(size_t n_points, int degree = 0) {
        auto means = Tensor::randn({n_points, 3}, Device::CUDA);
        auto sh0 = Tensor::randn({n_points, 1, 3}, Device::CUDA);
        auto shN = Tensor::full({n_points, sh_rest_coefficients_for_degree(degree), 3}, 0.05f, Device::CUDA);
        auto scaling = Tensor::randn({n_points, 3}, Device::CUDA);
        auto rotation = Tensor::randn({n_points, 4}, Device::CUDA);
        auto opacity = Tensor::randn({n_points, 1}, Device::CUDA);
        return SplatData(degree, means, sh0, shN, scaling, rotation, opacity, 1.0f);
    }

} // namespace

// Without moments (AdamConfig::moments off, the optgs optimizer): the optimizer holds the gradients only. They grow
// with the rows, old rows keeping their values and new ones zero; nothing is allocated for moments; the step needs
// the external one; checkpoints carry no moments.
class AdamWithoutMoments : public ::testing::TestWithParam<std::tuple<bool, bool>> {};

TEST_P(AdamWithoutMoments, GradientsGrowWithTheRowsAndNoMomentsAreKept) {
    using ParamType = lfs::training::ParamType;
    const auto [gather, slow] = GetParam();
    constexpr int degree = 3;
    constexpr size_t n0 = 253;
    constexpr size_t added = 10;
    constexpr size_t n = n0 + added;
    constexpr size_t reserved = 769;
    const uint32_t rest = sh_rest_coefficients_for_degree(degree);
    auto splat = create_adam_test_splat(n0, degree);
    splat.reserve_capacity(reserved);
    AdamConfig cfg;
    cfg.initial_capacity = slow ? n0 + 1 : reserved;
    cfg.growth_factor = 1.5f;
    cfg.moments = false;
    AdamOptimizer opt(splat, cfg);
    EXPECT_FALSE(opt.keeps_moments());
    opt.allocate_gradients();
    for (const auto type : AdamOptimizer::all_param_types()) {
        const auto* state = opt.get_state(type);
        ASSERT_NE(state, nullptr);
        EXPECT_FALSE(state->exp_avg.is_valid());
        EXPECT_FALSE(state->joint_bounds.is_valid());
        EXPECT_EQ(state->joint_bits, 0);
    }
    opt.get_grad(ParamType::Means).fill_(0.5f);
    opt.get_grad(ParamType::ShN).fill_(0.125f);

    auto indices = Tensor::arange(0.f, static_cast<float>(added), 1.f).to(DataType::Int32).cuda();
    for (const auto type : {ParamType::Means, ParamType::Sh0, ParamType::Scaling, ParamType::Rotation,
                            ParamType::Opacity}) {
        opt.add_new_params_gather(type, indices);
    }
    if (gather) {
        opt.add_new_params_gather(ParamType::ShN, indices);
    } else {
        auto& param = splat.shN();
        param.reserve(sh_swizzled_float_count(reserved, rest));
        param.append_zeros(sh_swizzled_float_count(n, rest) - param.numel());
        opt.extend_state_for_new_params(ParamType::ShN, added);
    }
    ASSERT_EQ(splat.size(), n);

    const auto* means = opt.get_state(ParamType::Means);
    EXPECT_EQ(means->size, n);
    EXPECT_GE(means->capacity, n);
    EXPECT_FALSE(means->exp_avg.is_valid());
    const auto means_grad = opt.get_grad(ParamType::Means).cpu();
    ASSERT_EQ(means_grad.shape()[0], n);
    for (size_t row = 0; row < n; ++row)
        for (size_t c = 0; c < 3; ++c)
            EXPECT_EQ(means_grad.ptr<float>()[row * 3 + c], row < n0 ? 0.5f : 0.f);

    const auto* shN = opt.get_state(ParamType::ShN);
    EXPECT_EQ(shN->size, sh_swizzled_float_count(n, rest));
    EXPECT_GE(shN->capacity, shN->size);
    EXPECT_FALSE(shN->exp_avg.is_valid());
    const auto shN_grad = opt.get_grad(ParamType::ShN).cpu();
    ASSERT_EQ(shN_grad.numel(), sh_swizzled_float_count(n, rest));
    // Rows past n0 in its last 32-row block were padding of the filled buffer; the rows grown after it are zero.
    for (size_t prim = 0; prim < n; ++prim) {
        if (prim >= n0 && prim < sh_swizzled_padded_n(n0))
            continue;
        for (uint32_t cell = 0; cell < sh_float4_slots_for_rest(rest) * 4; ++cell)
            EXPECT_EQ(shN_grad.ptr<float>()[sh_swizzled_index(prim, cell / 4, rest) * 4 + cell % 4],
                      prim < n0 ? 0.125f : 0.f);
    }

    // Resets and the fused path have nothing to do; the step is the external one's.
    EXPECT_NO_THROW(opt.reset_state_at_indices(ParamType::Means, std::vector<int64_t>{0, 1}));
    EXPECT_FALSE(opt.prepare_fastgs_fused_adam(1).enabled);
    EXPECT_THROW(opt.step(0), std::logic_error);
    opt.set_external_step([](int) {});
    EXPECT_NO_THROW(opt.step(0));
    EXPECT_TRUE(opt.stepped());

    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    opt.serialize(stream);
    AdamOptimizer resumed(splat, cfg);
    ASSERT_NO_THROW(resumed.deserialize(stream));
    EXPECT_FALSE(resumed.keeps_moments());
    EXPECT_EQ(resumed.get_state(ParamType::Means), nullptr);
    EXPECT_EQ(resumed.get_grad(ParamType::Means).shape()[0], n);
    EXPECT_FALSE(resumed.get_state(ParamType::Means)->exp_avg.is_valid());
}

INSTANTIATE_TEST_SUITE_P(GrowthPaths, AdamWithoutMoments, ::testing::Combine(::testing::Bool(), ::testing::Bool()));

TEST(AdamWithoutMoments, ACheckpointsMomentsAreDropped) {
    using ParamType = lfs::training::ParamType;
    auto splat = create_adam_test_splat(300, 3);
    AdamConfig with;
    AdamOptimizer adam(splat, with);
    adam.allocate_gradients();
    ASSERT_TRUE(adam.get_state(ParamType::Means)->exp_avg.is_valid());
    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    adam.serialize(stream);

    AdamConfig without;
    without.moments = false;
    AdamOptimizer resumed(splat, without);
    ASSERT_NO_THROW(resumed.deserialize(stream));
    EXPECT_FALSE(resumed.keeps_moments());
    for (const auto type : AdamOptimizer::all_param_types()) {
        const auto* state = resumed.get_state(type);
        ASSERT_NE(state, nullptr);
        EXPECT_FALSE(state->exp_avg.is_valid());
        EXPECT_FALSE(state->joint_bounds.is_valid());
        EXPECT_EQ(state->joint_bits, 0);
    }
    EXPECT_EQ(resumed.get_grad(ParamType::Means).shape()[0], 300u);
}

// Several views per update: the gradients of each view add up until the update; with --view-loss-reduction mean the
// update sees them divided by the views in it (fewer at the first update when it starts mid-group).
class ViewLossReduction : public ::testing::TestWithParam<bool> {};

TEST_P(ViewLossReduction, TheUpdateSeesTheSumOrTheMeanOfItsViews) {
    using ParamType = lfs::training::ParamType;
    const bool average = GetParam();
    auto splat = create_adam_test_splat(16);
    AdamConfig cfg;
    cfg.moments = false;
    AdamOptimizer opt(splat, cfg);
    opt.allocate_gradients();
    opt.set_views_per_update(4);
    opt.set_average_views(average);
    std::vector<float> seen;
    opt.set_external_step([&](int) { seen.push_back(opt.get_grad(ParamType::Opacity).cpu().ptr<float>()[0]); });

    // Iterations 2..11: the first update (at 3) has views 2 and 3, the next (at 7) views 4..7, then 8..11.
    for (int iter = 2; iter <= 11; ++iter) {
        auto& grad = opt.get_grad(ParamType::Opacity);
        grad.add_(1.0f); // one view's gradient, added as the backward does
        opt.step(iter);
        opt.zero_grad(iter);
    }
    ASSERT_EQ(seen.size(), 3u);
    if (average) {
        EXPECT_FLOAT_EQ(seen[0], 1.0f);
        EXPECT_FLOAT_EQ(seen[1], 1.0f);
        EXPECT_FLOAT_EQ(seen[2], 1.0f);
    } else {
        EXPECT_FLOAT_EQ(seen[0], 2.0f);
        EXPECT_FLOAT_EQ(seen[1], 4.0f);
        EXPECT_FLOAT_EQ(seen[2], 4.0f);
    }
}

INSTANTIATE_TEST_SUITE_P(SumAndMean, ViewLossReduction, ::testing::Bool());

// optgs's model was trained on 0.8 L1 + 0.2 (1 - SSIM): choosing optgs sets the SSIM weight, MRNF's 0.22 included.
TEST(OptgsSettings, SetTheSsimWeightTheModelWasTrainedWith) {
    auto opt = lfs::core::param::OptimizationParameters::mrnf_defaults();
    ASSERT_NE(opt.lambda_dssim, 0.2f);
    const auto changes = lfs::core::param::apply_optgs_settings(opt);
    EXPECT_EQ(opt.lambda_dssim, 0.2f);
    EXPECT_TRUE(std::ranges::any_of(changes, [](const auto& c) { return c.prop == "lambda_dssim"; }));
    EXPECT_TRUE(lfs::core::param::optgs_settings(opt).empty());
}
