/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

// RowMap (src/training/optimizer/row_map.hpp): each operation's source and origin on a few rows, as optgs's PyTorch
// reference carries per-row state through densification.

#include "optimizer/row_map.hpp"

#include <gtest/gtest.h>

#include <vector>

using lfs::core::DataType;
using lfs::core::Device;
using lfs::core::Tensor;
using lfs::core::TensorShape;
using lfs::training::RowMap;

namespace {
    constexpr int K = RowMap::Kept, C = RowMap::Child, F = RowMap::Fresh, N = RowMap::New;

    Tensor rows(const std::vector<int>& v) {
        return Tensor::from_vector(v, TensorShape({v.size()}), Device::CUDA).to(DataType::Int64);
    }

    std::vector<int> host(const Tensor& t) {
        std::vector<int> out;
        for (const float f : t.to(DataType::Float32).to_vector())
            out.push_back(static_cast<int>(f));
        return out;
    }

    void expect(const RowMap& map, const std::vector<int>& source, const std::vector<int>& origin) {
        EXPECT_EQ(host(map.source()), source);
        EXPECT_EQ(host(map.origin()), origin);
    }
} // namespace

TEST(RowMap, ResetKeepsEveryRow) {
    RowMap map;
    EXPECT_TRUE(map.empty());
    map.relocate(rows({0}), rows({1})); // ignored while empty
    map.reset(3);
    expect(map, {0, 1, 2}, {K, K, K});
}

TEST(RowMap, RelocationMakesBothRowsChildren) {
    RowMap map;
    map.reset(4);
    map.relocate(rows({2}), rows({0})); // MCMC: dead row 0 takes live row 2
    expect(map, {2, 1, 2, 3}, {C, K, C, K});
}

TEST(RowMap, AddedCopiesAreNewAndSourcesKeepTheirs) {
    RowMap map;
    map.reset(3);
    map.append_copies(rows({1, 1}));
    expect(map, {0, 1, 2, 1, 1}, {K, K, K, N, N});
}

TEST(RowMap, SplitIntoFreeSlotAndAppendedRow) {
    // IGS+ / MRNF: parents 1 and 2 split; row 1's child goes into free row 0, row 2's is appended as row 4.
    RowMap map;
    map.reset(4);
    map.clear(rows({0}));
    map.grow_to(5);
    expect(map, {-1, 1, 2, 3, -1}, {F, K, K, K, F});
    map.relocate(rows({1, 2}), rows({0, 4}));
    expect(map, {1, 1, 2, 3, 2}, {C, C, C, K, C});
}

TEST(RowMap, ParentWithDroppedChildIsAChild) {
    RowMap map;
    map.reset(3);
    map.mark_children(rows({2}));
    expect(map, {0, 1, 2}, {K, K, C});
}

TEST(RowMap, RowsMadeSinceTheMarkStayAsTheyAre) {
    // A child of a FRESH row has no state to copy; a child of a NEW row draws a new one.
    RowMap map;
    map.reset(3);
    map.clear(rows({0}));
    map.append_copies(rows({1}));       // row 3: NEW from 1
    map.relocate(rows({0}), rows({2})); // row 2 from FRESH row 0: FRESH
    map.relocate(rows({3}), rows({1})); // row 1 from NEW row 3: NEW
    expect(map, {-1, 1, -1, 1}, {F, N, F, N});
}

TEST(RowMap, SeedsAreNewFromRowZero) {
    RowMap map;
    map.reset(3);
    map.clear(rows({1}));
    map.grow_to(4);
    map.seed(rows({1, 3}));
    expect(map, {0, 0, 2, 0}, {K, N, K, N});

    RowMap none; // a session with no rows: nothing to name, FRESH
    none.reset(0);
    none.grow_to(1);
    none.seed(rows({0}));
    expect(none, {-1}, {F});
}

TEST(RowMap, CompactionKeepsTheSurvivors) {
    RowMap map;
    map.reset(5);
    map.relocate(rows({4}), rows({1}));
    map.select(rows({0, 1, 3}));
    expect(map, {0, 4, 3}, {K, C, K});
}

TEST(RowMap, OpacityResetFlagLastsUntilTheNextMark) {
    RowMap map;
    map.reset(2);
    EXPECT_FALSE(map.opacity_moments_reset());
    map.reset_opacity_moments();
    EXPECT_TRUE(map.opacity_moments_reset());
    map.reset(2);
    EXPECT_FALSE(map.opacity_moments_reset());
}

TEST(RowMap, PermutedWithTheModel) {
    RowMap map;
    map.reset(3);
    map.clear(rows({0}));
    // As a Morton reorder: each visited row tensor becomes tensor[perm].
    const Tensor perm = rows({2, 0, 1});
    map.for_each_row_tensor([&](Tensor& t) { t = t.index_select(0, perm).contiguous(); });
    expect(map, {2, -1, 1}, {K, F, K});
}

TEST(RowMap, ChangedUntilTheNextMark) {
    RowMap map;
    map.reset(3);
    EXPECT_FALSE(map.changed());
    map.relocate(rows({0}), rows({2}));
    EXPECT_TRUE(map.changed());
    map.reset(3);
    EXPECT_FALSE(map.changed());
    map.reset_opacity_moments();
    EXPECT_TRUE(map.changed());
    map.reset(3);
    map.for_each_row_tensor([](Tensor&) {}); // a read, as the refine undo snapshot's
    EXPECT_FALSE(map.changed());
    map.mark_changed(); // after a permutation
    EXPECT_TRUE(map.changed());
}
