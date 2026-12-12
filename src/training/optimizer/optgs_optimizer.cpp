/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "optgs_optimizer.hpp"

#include "adam_optimizer.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/logger.hpp"
#include "core/splat_data.hpp"
#include "lfs/training/live_model_mutation_guard.hpp"
#include "lfs/training/sh_value_storage.hpp"

#include <format>

namespace lfs::training {

    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::Tensor;
    using lfs::core::TensorShape;

    static_assert(RowMap::Kept == optgs::ROW_KEPT && RowMap::Child == optgs::ROW_CHILD &&
                      RowMap::Fresh == optgs::ROW_FRESH && RowMap::New == optgs::ROW_NEW,
                  "RowMap's origins are optgs_row_origin's");

    namespace {
        // Gaussians in optgs's layout (optgs_gaussians_view), contiguous fp32 on the GPU: means [n,3], log scales
        // [n,3], quaternions WXYZ [n,4], logit opacities [n], sh [n,3,1+rest] channel-major with the DC term first.
        struct Rows {
            Tensor means, scales, quats, opacities, sh;
            uint32_t n = 0, sh_degree = 0;

            optgs::GaussiansView view() const {
                return {n, sh_degree, means.ptr<float>(), scales.ptr<float>(), quats.ptr<float>(),
                        opacities.ptr<float>(), sh.ptr<float>()};
            }
        };

        uint32_t degree_of(const uint32_t rest) {
            return static_cast<uint32_t>(lfs::core::sh_degree_for_rest_coefficients(rest));
        }

        // sh0 [n,1,3] and the rest [n,rest,3] as optgs's [n,3,1+rest].
        Tensor pack_sh(const Tensor& sh0, const Tensor& rest) {
            const Tensor all = rest.is_valid() && rest.numel() > 0 ? Tensor::cat({sh0, rest}, 1) : sh0;
            return all.permute({0, 2, 1}).contiguous();
        }

        // The model's current values. shN is decoded from its 16-bit codes when quantized.
        Rows model_rows(lfs::core::SplatData& model) {
            Rows r;
            r.n = static_cast<uint32_t>(model.size());
            const auto rest = static_cast<uint32_t>(model.max_sh_coeffs_rest());
            r.sh_degree = degree_of(rest);
            r.means = model.means().contiguous();
            r.scales = model.scaling_raw().contiguous();
            r.quats = model.rotation_raw().contiguous();
            r.opacities = model.opacity_raw().contiguous();
            Tensor canonical;
            if (rest > 0) {
                const Tensor all = Tensor::arange(int64_t{0}, int64_t{r.n}, int64_t{1}, Device::CUDA, DataType::Int64);
                sh_value::gather_shN_to_canonical(model, all, canonical);
            }
            r.sh = pack_sh(model.sh0(), canonical);
            return r;
        }

        // A contiguous CUDA float tensor as an optgs column: row 0 and the floats between rows.
        optgs::Column column(Tensor& t) {
            size_t row = 1;
            for (size_t d = 1; d < t.shape().rank(); ++d)
                row *= t.shape()[d];
            return {t.ptr<float>(), static_cast<uint32_t>(row)};
        }

        // The model's value ranges, as optgs.cpp clamps the rows it updates (the released optgs config's).
        constexpr float kLogScaleMin = -8.0f, kLogScaleMax = 1.0986f, kLogitOpacityMax = 7.0f, kShMax = 2.0f;

        // Is `t` bindable as columns: contiguous float32 on the GPU, with at least `rows` rows?
        bool bindable(const Tensor& t, const size_t rows) {
            return t.is_valid() && t.device() == Device::CUDA && t.dtype() == DataType::Float32 && t.is_contiguous() &&
                   t.shape().rank() > 0 && t.shape()[0] >= rows;
        }
    } // namespace

    std::expected<std::unique_ptr<OptgsOptimizer>, std::string> OptgsOptimizer::create(
        const std::string& library_path, const std::string& model_path, const optgs::RunParams& run) {
        auto library = optgs::OptgsLibrary::load(library_path);
        if (!library)
            return std::unexpected(library.error());
        auto model = optgs::OptgsModel::load(*library, model_path);
        if (!model)
            return std::unexpected(model.error());
        std::unique_ptr<OptgsOptimizer> out(new OptgsOptimizer());
        out->model_ = std::move(*model);
        out->run_ = run;
        out->run_.backend = nullptr;
        out->run_.device = 0;
        LOG_INFO("optgs optimizer: {} (API version {}), {}", (*library)->path(), optgs::kApiVersion,
                 run.active_only ? std::string("only Gaussians with a gradient")
                                 : std::format("every Gaussian, neighbours searched every {} steps",
                                               run.knn_every ? run.knn_every : 100u));
        return out;
    }

    OptgsOptimizer::~OptgsOptimizer() {
        if (session_)
            model_->library()->api().session_free(session_);
    }

    bool OptgsOptimizer::step(lfs::core::SplatData& model, AdamOptimizer& gradients) {
        if (!error_.empty())
            return true;
        error_ = run_step(model, gradients);
        if (!error_.empty())
            LOG_ERROR("{}", error_);
        return true;
    }

    std::string OptgsOptimizer::run_step(lfs::core::SplatData& model, AdamOptimizer& gradients) {
        const optgs::Api& api = model_->library()->api();
        const auto text = [&](int status) { return model_->library()->status_text(status); };
        const auto n = static_cast<uint32_t>(model.size());
        if (model.max_sh_coeffs_rest() != 15)
            return std::format("optgs optimizer: the model holds {} SH coefficients after the DC term; optgs needs SH "
                               "degree 3 (15)",
                               model.max_sh_coeffs_rest());

        if (!session_) {
            // Created on the Gaussians as they are at the first step, from host memory (the C API's only creation).
            // The first bind below writes them back as the session made them (clamped).
            const Rows values = model_rows(model);
            const Rows host{values.means.cpu(), values.scales.cpu(), values.quats.cpu(), values.opacities.cpu(),
                            values.sh.cpu(), n, values.sh_degree};
            const optgs::GaussiansView init = host.view();
            if (const int st = api.session_create_optimizer(model_->get(), &init, &run_, &session_); st != optgs::OK)
                return std::format("optgs optimizer: creating the session failed: {}", text(st));
        } else if (row_map_.size() != n) {
            return std::format("optgs optimizer: the model has {} Gaussians, but the densifier's changes account for "
                               "{}: something changed the rows without recording them",
                               n, row_map_.size());
        } else if (row_map_.changed()) {
            // The densifier changed the rows: the session's per-row state follows them along the map. The values are
            // already the model's.
            const Tensor origin = row_map_.origin().to(DataType::UInt8);
            if (const int st = api.session_set_gaussians_bound(session_, n, row_map_.source().ptr<int32_t>(),
                                                               origin.ptr<uint8_t>(),
                                                               row_map_.opacity_moments_reset() ? optgs::RESET_OPACITY_MOMENTS : 0u);
                st != optgs::OK)
                return std::format("optgs optimizer: setting the Gaussians failed: {}", text(st));
        }
        row_map_.reset(n);

        // The session reads the gradients in the optimizer's buffers and updates the model's tensors in place. shN is
        // bound in place when stored as fp32 (swizzled); its 16-bit codes go through a canonical fp32 copy, decoded
        // here and encoded after the step.
        Tensor& sh_rest = model.shN();
        const bool sh_in_place = sh_rest.is_valid() && sh_rest.dtype() == DataType::Float32;
        Tensor all; // every row, for the 16-bit codes' decode and encode
        if (!sh_in_place) {
            all = Tensor::arange(int64_t{0}, int64_t{n}, int64_t{1}, Device::CUDA, DataType::Int64);
            sh_value::gather_shN_to_canonical(model, all, sh_scratch_);
        }
        Tensor& sh_values = sh_in_place ? sh_rest : sh_scratch_;
        Tensor* const values[] = {&model.means(), &model.scaling_raw(), &model.rotation_raw(), &model.opacity_raw(),
                                  &model.sh0()};
        Tensor* const grads[] = {&gradients.get_grad(ParamType::Means), &gradients.get_grad(ParamType::Scaling),
                                 &gradients.get_grad(ParamType::Rotation), &gradients.get_grad(ParamType::Opacity),
                                 &gradients.get_grad(ParamType::Sh0)};
        Tensor& sh_grad = gradients.get_grad(ParamType::ShN);
        for (int i = 0; i < 5; ++i)
            if (!bindable(*values[i], n) || !bindable(*grads[i], n))
                return std::format("optgs optimizer: a parameter or gradient tensor ({}) is not contiguous fp32 on the "
                                   "GPU with {} rows",
                                   i, n);
        if (!bindable(sh_values, sh_in_place ? 1 : n) || !bindable(sh_grad, 1))
            return "optgs optimizer: the SH tensors are not contiguous fp32 on the GPU";

        const auto columns = [&](Tensor* const (&t)[5]) {
            return optgs::DeviceColumns{.n = n,
                                        .sh_degree = 3,
                                        .means = column(*t[0]),
                                        .log_scales = column(*t[1]),
                                        .quats_wxyz = column(*t[2]),
                                        .logit_opacities = column(*t[3]),
                                        .sh0 = column(*t[4])};
        };
        optgs::DeviceColumns params = columns(values);
        params.sh_rest = sh_in_place ? optgs::Column{sh_values.ptr<float>(), 0} : column(sh_values);
        params.sh_rest_layout = sh_in_place ? optgs::SH_SWIZZLED32 : optgs::SH_ROWS;
        optgs::DeviceColumns grad = columns(grads);
        grad.sh_rest = {sh_grad.ptr<float>(), 0};
        grad.sh_rest_layout = optgs::SH_SWIZZLED32;

        LiveModelMutationGuard guard("optgs optimizer step");
        // The engine clamps only what it updates, but its network reads the values as inputs: give it them as optgs
        // sets them (log scales, logit opacities and SH in the model's ranges, unit quaternions; a zero one, a deleted
        // row's, stays zero), since densifiers and other edits write between steps.
        model.scaling_raw().slice(0, 0, n).clamp_(kLogScaleMin, kLogScaleMax);
        model.opacity_raw().slice(0, 0, n).clamp_(-kLogitOpacityMax, kLogitOpacityMax);
        model.sh0().slice(0, 0, n).clamp_(-kShMax, kShMax);
        sh_values.clamp_(-kShMax, kShMax);
        {
            Tensor quats = model.rotation_raw().slice(0, 0, n);
            quats.copy_(quats.div(quats.norm(2.0f, 1, true).clamp_min(1e-12f)));
        }
        // Bound before every step: densification may have moved the tensors. Host-only after the first bind.
        if (const int st = api.session_bind_device_columns(session_, &params, &grad); st != optgs::OK)
            return std::format("optgs optimizer: binding the Gaussians failed: {}", text(st));
        if (const int st = api.session_step_bound(session_); st != optgs::OK)
            return std::format("optgs optimizer: step {} failed: {}", steps_done_ + 1, text(st));
        ++steps_done_;
        if (!sh_in_place)
            sh_value::scatter_canonical_into_shN(model, all, sh_scratch_);

        // optgs steps every row by default (RunParams::active_only 0), soft-deleted ones too. A deleted row stays dead
        // by its zero rotation until a strategy reuses it: keep it zero.
        if (model.has_deleted_mask()) {
            const Tensor deleted = model.deleted().slice(0, 0, n).nonzero().squeeze(-1);
            if (deleted.numel() > 0)
                model.rotation_raw().index_put_(deleted, Tensor::zeros(TensorShape({deleted.numel(), 4u}), Device::CUDA));
        }
        return {};
    }

} // namespace lfs::training
