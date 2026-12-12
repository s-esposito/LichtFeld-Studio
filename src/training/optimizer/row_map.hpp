/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// Where each of the model's rows comes from since a mark (reset), for an optimizer that keeps per-row state of its own
// (--optimizer optgs, optgs_optimizer.hpp). A densifier records each change it makes to the rows; at its next step
// the optimizer carries its state along the map, then resets it. On the GPU, int32 per row:
//   source  the row it comes from at the mark, or -1;
//   origin  optgs's optgs_row_origin, which says what the row takes of its source's two kinds of state, the latent
//           state (optgs's learned per-row vector) and the Adam state (the moments m, v and the step t of the gradient
//           normalization):
//             KEPT   both (that row, kept or moved);
//             CHILD  the latent state; the moments and t zero;
//             NEW    a fresh random latent state; the moments and t zero;
//             FRESH  nothing (no source): everything zero.
//
// MCMC's copies: the latent state of a relocated copy is its source's, an added copy's is new (random). The moments
// follow the reference MCMC (gsplat's relocate and sample_add, LichtFeld's Adam): a relocation zeroes those of its
// sources and of the relocated rows; an addition zeroes those of the added rows only, the sources keeping theirs.
// Where the moments are zeroed, t restarts with them.
//
// The other densifiers follow optgs's PyTorch reference (optgs/scene_trainer/optimizer): a split's parent and children
// are all CHILD of the parent (relocate, after grow_to for children appended at the end); a pruned row is dropped
// (clear, or select for a compaction, whose survivors keep everything); a Gaussian with no parent (MRNF's seeds) is NEW,
// with a random latent state as at scene start (seed); an opacity reset zeroes the opacity moments of every row
// (reset_opacity_moments).

#include "core/tensor.hpp"

#include <cstdint>

namespace lfs::training {

    class RowMap {
    public:
        enum Origin : int32_t { Kept = 0,
                                Child = 1,
                                Fresh = 2,
                                New = 3 };

        // n rows, each its own source, kept.
        void reset(size_t n) {
            using namespace lfs::core;
            source_ = Tensor::arange(int64_t{0}, static_cast<int64_t>(n), int64_t{1}, Device::CUDA, DataType::Int32);
            origin_ = Tensor::zeros(TensorShape({n}), Device::CUDA, DataType::Int32);
            marked_n_ = n;
            reset_opacity_moments_ = false;
            changed_ = false;
        }
        // Whether a change was recorded since the mark: every row is otherwise still its own source, kept.
        bool changed() const { return changed_; }
        bool empty() const { return !source_.is_valid(); }
        size_t size() const { return source_.is_valid() ? source_.numel() : 0; }

        // Rows `to` become copies of rows `from` (int64, the same length; MCMC's relocation of dead rows onto live
        // ones): copies and sources CHILD of the sources.
        void relocate(const lfs::core::Tensor& from, const lfs::core::Tensor& to) {
            if (empty() || from.numel() == 0)
                return;
            const lfs::core::Tensor source = source_.index_select(0, from);
            const lfs::core::Tensor child = derived(from, Child);
            changed_ = true;
            source_.index_put_(to, source);
            origin_.index_put_(to, child);
            origin_.index_put_(from, child);
        }

        // New rows at the end, a copy of each of rows `from` (int64; MCMC's added Gaussians): the copies NEW from the
        // sources. The sources keep everything.
        void append_copies(const lfs::core::Tensor& from) {
            if (empty() || from.numel() == 0)
                return;
            changed_ = true;
            source_ = lfs::core::Tensor::cat({source_, source_.index_select(0, from)}, 0);
            origin_ = lfs::core::Tensor::cat({origin_, derived(from, New)}, 0);
        }

        // Rows appended at the end, up to n rows, FRESH until a later call says where they come from (a split's children
        // appended: grow_to, then relocate onto them).
        void grow_to(size_t n) {
            if (empty() || n <= size())
                return;
            const size_t added = n - size();
            changed_ = true;
            source_ = lfs::core::Tensor::cat({source_, filled(added, -1)}, 0);
            origin_ = lfs::core::Tensor::cat({origin_, filled(added, Fresh)}, 0);
        }

        // Rows (int64) made from themselves: their Gaussian changed (a split parent whose child was dropped), so their
        // moments restart as a CHILD's.
        void mark_children(const lfs::core::Tensor& rows) {
            if (empty() || rows.numel() == 0)
                return;
            changed_ = true;
            origin_.index_put_(rows, derived(rows, Child));
        }

        // Rows (int64) that hold Gaussians with no parent (MRNF's seeds): NEW, a random latent state. optgs.cpp wants a
        // NEW row to name a row of the session, of which it takes nothing: row 0. FRESH if the session had none.
        void seed(const lfs::core::Tensor& rows) {
            if (empty() || rows.numel() == 0)
                return;
            const bool any = marked_n_ > 0;
            changed_ = true;
            source_.index_put_(rows, filled(rows.numel(), any ? 0 : -1));
            origin_.index_put_(rows, filled(rows.numel(), any ? New : Fresh));
        }

        // Only rows `keep` (int64, ascending), in that order: a compaction. The survivors keep everything.
        void select(const lfs::core::Tensor& keep) {
            if (empty())
                return;
            changed_ = true;
            source_ = source_.index_select(0, keep).contiguous();
            origin_ = origin_.index_select(0, keep).contiguous();
        }

        // Every row's opacity moments zeroed at the next step, the rest kept (an opacity reset).
        void reset_opacity_moments() { reset_opacity_moments_ = changed_ = true; }
        bool opacity_moments_reset() const { return reset_opacity_moments_; }

        // Rows (int64) whose state is dropped: deleted rows, kept in place until something takes them.
        void clear(const lfs::core::Tensor& rows) {
            if (empty() || rows.numel() == 0)
                return;
            changed_ = true;
            source_.index_put_(rows, filled(rows.numel(), -1));
            origin_.index_put_(rows, filled(rows.numel(), Fresh));
        }

        // Row tensors to permute with the model's rows (a Morton reorder, through IStrategy::for_each_gaussian_row):
        // a row moved keeps its source and origin. Visiting does not mark the map changed, since visitors also only
        // read (the refine undo snapshot, every iteration): one that permutes calls mark_changed().
        template <typename Visit>
        void for_each_row_tensor(Visit&& visit) {
            visit(source_);
            visit(origin_);
        }
        void mark_changed() { changed_ = true; }

        const lfs::core::Tensor& source() const { return source_; }
        const lfs::core::Tensor& origin() const { return origin_; }

    private:
        static lfs::core::Tensor filled(size_t n, int32_t value) {
            using namespace lfs::core;
            return Tensor::full(TensorShape({n}), float(value), Device::CUDA, DataType::Int32);
        }

        // The origin of a row derived (CHILD or NEW) from each of rows `rows`: `as`, or the row's own when it is FRESH
        // or NEW (no latent state to copy yet: FRESH stays without source, NEW draws again). Fresh < New.
        lfs::core::Tensor derived(const lfs::core::Tensor& rows, Origin as) const {
            const lfs::core::Tensor origin = origin_.index_select(0, rows);
            const size_t n = rows.numel();
            return lfs::core::Tensor::where(origin.ge(filled(n, Fresh)), origin, filled(n, as));
        }

        lfs::core::Tensor source_, origin_;
        size_t marked_n_ = 0;
        bool reset_opacity_moments_ = false;
        bool changed_ = false;
    };

} // namespace lfs::training
