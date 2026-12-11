/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// optgs.cpp's learned optimizer in place of Adam (--optimizer optgs). LichtFeld renders, computes the loss and
// backpropagates as usual, on the deferred backward path that leaves the gradients in AdamOptimizer's buffers; this
// class takes the update step from them. The gradients of kViewsPerStep views add up before each step, as the model
// was trained on. LichtFeld's Gaussians are the reference: before each step they are set into the optgs session (MCMC's
// noise moves them after each step, and the strategy densifies them, as recorded in row_map()), and the stepped values
// are written back.

#include "optgs_library.hpp"
#include "row_map.hpp"

#include "core/tensor.hpp"

#include <expected>
#include <memory>
#include <string>

namespace lfs::core {
    class SplatData;
}

namespace lfs::training {

    class AdamOptimizer;

    class OptgsOptimizer {
    public:
        static constexpr int kViewsPerStep = 8; // the model was trained on the gradient summed over 8 views

        // Loads the library and the model (OptgsLibrary, OptgsModel). The session is created at the first step, on
        // the Gaussians as they are then, with `run`'s step variant (knn_every, active_only); backend and device stay
        // the default, CUDA device 0, where LichtFeld's tensors are.
        static std::expected<std::unique_ptr<OptgsOptimizer>, std::string> create(const std::string& library_path,
                                                                                  const std::string& model_path,
                                                                                  const optgs::RunParams& run = {});
        ~OptgsOptimizer();

        // In place of Adam's step, after the backward of iteration `iteration` (one view) added its gradient. Returns
        // true when it stepped, false while the gradients accumulate: the caller must then keep them. It steps at the
        // iterations one before a multiple of kViewsPerStep, so that a strategy refining at a multiple of it (the
        // optgs settings round refine_every so) changes the rows between two steps, with no gradient pending, as in
        // optgs's PyTorch reference. On a failure it returns true (the gradients may be cleared) and error() says why.
        bool step(int iteration, lfs::core::SplatData& model, AdamOptimizer& gradients);
        static bool steps_at(int iteration) { return iteration % kViewsPerStep == kViewsPerStep - 1; }

        // The last failure, or empty. Training stops on one.
        const std::string& error() const { return error_; }
        int steps_done() const { return steps_done_; }

        // Where the densifier records how it changes the rows between steps (MCMC::set_row_map). Empty, and
        // ignored, until the first step.
        RowMap& row_map() { return row_map_; }

    private:
        OptgsOptimizer() = default;
        std::string run_step(lfs::core::SplatData& model, AdamOptimizer& gradients);

        std::unique_ptr<optgs::OptgsModel> model_;
        optgs::RunParams run_;
        optgs::Session* session_ = nullptr;
        int steps_done_ = 0;
        std::string error_;
        RowMap row_map_;
        // Scratch in optgs's layout, reused between steps while the count stays.
        lfs::core::Tensor out_means_, out_scales_, out_quats_, out_opacities_, out_sh_;
    };

} // namespace lfs::training
