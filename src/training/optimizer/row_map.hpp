/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// Where each of the model's rows comes from since a mark (reset), for an optimizer that keeps per-row state of its own
// (--optimizer optgs, optgs_optimizer.hpp). A densifier records each change it makes to the rows; at its next step
// the optimizer carries its state along the map, then resets it. On the GPU, int32 per row:
//   source  the row it comes from at the mark, or -1;
//   origin  optgs's optgs_row_origin: KEPT (that row, kept or moved: all its state), CHILD (made from it: its state
//           with the moments zero) or FRESH (no source: state zero).

#include "core/tensor.hpp"

#include <cstdint>

namespace lfs::training {

    class RowMap {
    public:
        enum Origin : int32_t { Kept = 0,
                                Child = 1,
                                Fresh = 2 };

        // n rows, each its own source, kept.
        void reset(size_t n) {
            using namespace lfs::core;
            source_ = Tensor::arange(int64_t{0}, static_cast<int64_t>(n), int64_t{1}, Device::CUDA, DataType::Int32);
            origin_ = Tensor::zeros(TensorShape({n}), Device::CUDA, DataType::Int32);
        }
        bool empty() const { return !source_.is_valid(); }
        size_t size() const { return source_.is_valid() ? source_.numel() : 0; }

        // Rows `to` take the values of rows `from` (int64, the same length), and with them their state: MCMC's
        // relocation of dead rows onto live ones.
        void copy(const lfs::core::Tensor& from, const lfs::core::Tensor& to) {
            if (empty() || from.numel() == 0)
                return;
            source_.index_put_(to, source_.index_select(0, from));
            origin_.index_put_(to, origin_.index_select(0, from));
        }

        // count new rows at the end, with no state carried.
        void append(size_t count) {
            using namespace lfs::core;
            if (empty() || count == 0)
                return;
            source_ = Tensor::cat({source_, Tensor::full(TensorShape({count}), -1.0f, Device::CUDA, DataType::Int32)}, 0);
            origin_ = Tensor::cat({origin_, Tensor::full(TensorShape({count}), float(Fresh), Device::CUDA, DataType::Int32)}, 0);
        }

        // Rows (int64) whose state is dropped: deleted rows, kept in place until something takes them.
        void clear(const lfs::core::Tensor& rows) {
            using namespace lfs::core;
            if (empty() || rows.numel() == 0)
                return;
            source_.index_put_(rows, Tensor::full(TensorShape({rows.numel()}), -1.0f, Device::CUDA, DataType::Int32));
            origin_.index_put_(rows, Tensor::full(TensorShape({rows.numel()}), float(Fresh), Device::CUDA, DataType::Int32));
        }

        const lfs::core::Tensor& source() const { return source_; }
        const lfs::core::Tensor& origin() const { return origin_; }

    private:
        lfs::core::Tensor source_, origin_;
    };

} // namespace lfs::training
