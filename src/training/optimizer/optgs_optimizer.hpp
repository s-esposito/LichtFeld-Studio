/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// optgs.cpp's learned optimizer in place of Adam (--optimizer optgs). LichtFeld renders, computes the loss and
// backpropagates as usual, on the deferred backward path that leaves the gradients in AdamOptimizer's buffers; this
// class takes the update step from them. AdamOptimizer adds up the gradients of several views before each step
// (--views-per-update; by default kOptgsViewsPerStep, what the model was trained on). The optgs session reads those
// gradients and updates the model's tensors in place (optgs.cpp's bound columns, API version 6), keeping no copy of
// either; between steps the strategy densifies the model, as recorded in row_map(), and the session's per-row state
// follows.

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
        // Loads the library and the model (OptgsLibrary, OptgsModel). The session is created at the first step, on
        // the Gaussians as they are then, with `run`'s step variant (knn_every, all_rows); backend and device stay
        // the default, CUDA device 0, where LichtFeld's tensors are.
        static std::expected<std::unique_ptr<OptgsOptimizer>, std::string> create(const std::string& library_path,
                                                                                  const std::string& model_path,
                                                                                  const optgs::RunParams& run = {});
        ~OptgsOptimizer();

        // In place of Adam's update, from the gradients AdamOptimizer added up (it calls this only at the last view
        // of each update, so that a strategy refining at a multiple of the views per update changes the rows between
        // two steps, with no gradient pending, as in optgs's PyTorch reference). On a failure error() says why, and
        // later calls do nothing.
        void step(lfs::core::SplatData& model, AdamOptimizer& gradients);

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
        // shN in canonical fp32 [n,15,3] while its values are stored as 16-bit codes, bound in their place.
        lfs::core::Tensor sh_scratch_;
    };

} // namespace lfs::training
