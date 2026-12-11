/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "optgs_optimizer.hpp"

#include "adam_optimizer.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/logger.hpp"
#include "core/splat_data.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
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

        // The gradients the deferred backward left in the optimizer's buffers, in the same layout. The shN gradient
        // is fp32 in the swizzled layout, whatever the values' storage.
        Rows gradient_rows(lfs::core::SplatData& model, AdamOptimizer& opt) {
            Rows r;
            r.n = static_cast<uint32_t>(model.size());
            const auto rest = static_cast<uint32_t>(model.max_sh_coeffs_rest());
            r.sh_degree = degree_of(rest);
            const auto rows = [&](ParamType type, int width) {
                return opt.get_grad(type).slice(0, 0, r.n).contiguous().reshape({static_cast<int>(r.n), width});
            };
            r.means = rows(ParamType::Means, 3);
            r.scales = rows(ParamType::Scaling, 3);
            r.quats = rows(ParamType::Rotation, 4);
            r.opacities = rows(ParamType::Opacity, 1);
            const Tensor sh0 = rows(ParamType::Sh0, 3).reshape({static_cast<int>(r.n), 1, 3});
            Tensor canonical;
            if (rest > 0) {
                canonical = Tensor::empty(TensorShape({r.n, rest, 3u}), Device::CUDA, DataType::Float32);
                lfs::core::undo_reorder_sh_from_swizzled(opt.get_grad(ParamType::ShN).ptr<float>(),
                                                         canonical.ptr<float>(), r.n, rest, rest,
                                                         lfs::core::getCurrentCUDAStream());
            }
            r.sh = pack_sh(sh0, canonical);
            return r;
        }

        void ensure(Tensor& t, const TensorShape& shape) {
            if (!t.is_valid() || t.shape() != shape)
                t = Tensor::empty(shape, Device::CUDA, DataType::Float32);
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
        LOG_INFO("optgs optimizer: {} (API version {}), {} views per step, {}", (*library)->path(), optgs::kApiVersion,
                 kViewsPerStep,
                 run.active_only ? std::string("only Gaussians with a gradient")
                                 : std::format("every Gaussian, neighbours searched every {} steps",
                                               run.knn_every ? run.knn_every : 100u));
        return out;
    }

    OptgsOptimizer::~OptgsOptimizer() {
        if (session_)
            model_->library()->api().session_free(session_);
    }

    bool OptgsOptimizer::step(const int iteration, lfs::core::SplatData& model, AdamOptimizer& gradients) {
        if (!error_.empty())
            return true;
        if (!steps_at(iteration))
            return false;
        error_ = run_step(model, gradients);
        if (!error_.empty())
            LOG_ERROR("{}", error_);
        return true;
    }

    std::string OptgsOptimizer::run_step(lfs::core::SplatData& model, AdamOptimizer& gradients) {
        const optgs::Api& api = model_->library()->api();
        const auto text = [&](int status) { return model_->library()->status_text(status); };
        const Rows values = model_rows(model);
        const uint32_t n = values.n;

        if (!session_) {
            // Created on the Gaussians as they are at the first step. The C API takes them from host memory here.
            const Rows host{values.means.cpu(), values.scales.cpu(), values.quats.cpu(), values.opacities.cpu(),
                            values.sh.cpu(), n, values.sh_degree};
            const optgs::GaussiansView init = host.view();
            if (const int st = api.session_create_optimizer(model_->get(), &init, &run_, &session_); st != optgs::OK)
                return std::format("optgs optimizer: creating the session failed: {}", text(st));
        } else {
            if (row_map_.size() != n)
                return std::format("optgs optimizer: the model has {} Gaussians, but the densifier's changes account "
                                   "for {}: something changed the rows without recording them",
                                   n, row_map_.size());
            // The values may have changed since the last step (MCMC's noise moves the means after each step), and the
            // rows with them (densification): set them, the optimizer state following the rows along the map.
            const Tensor origin = row_map_.origin().to(DataType::UInt8);
            const optgs::GaussiansView set = values.view();
            if (const int st = api.session_set_gaussians_device(session_, &set, row_map_.source().ptr<int32_t>(),
                                                                origin.ptr<uint8_t>(),
                                                                row_map_.opacity_moments_reset() ? optgs::RESET_OPACITY_MOMENTS : 0u);
                st != optgs::OK)
                return std::format("optgs optimizer: setting the Gaussians failed: {}", text(st));
        }
        row_map_.reset(n);

        const Rows grads = gradient_rows(model, gradients);
        const optgs::GaussiansView g = grads.view();
        if (const int st = api.session_step_with_device_gradients(session_, &g); st != optgs::OK)
            return std::format("optgs optimizer: step {} failed: {}", steps_done_ + 1, text(st));
        ++steps_done_;

        ensure(out_means_, TensorShape({n, 3u}));
        ensure(out_scales_, TensorShape({n, 3u}));
        ensure(out_quats_, TensorShape({n, 4u}));
        ensure(out_opacities_, TensorShape({n, 1u}));
        ensure(out_sh_, TensorShape({n, 3u, 16u}));
        if (const int st = api.session_read_gaussians_device(session_, out_means_.ptr<float>(), out_scales_.ptr<float>(),
                                                             out_quats_.ptr<float>(), out_opacities_.ptr<float>(),
                                                             out_sh_.ptr<float>());
            st != optgs::OK)
            return std::format("optgs optimizer: reading the Gaussians failed: {}", text(st));

        // Back into the model: sh [n,3,16] to sh0 [n,1,3] and the rest [n,rest,3], quantized again if it is.
        LiveModelMutationGuard guard("optgs optimizer step");
        const auto rest = static_cast<size_t>(model.max_sh_coeffs_rest());
        const Tensor sh = out_sh_.slice(2, 0, 1 + rest).permute({0, 2, 1}).contiguous(); // [n,1+rest,3]
        model.means().slice(0, 0, n).copy_from(out_means_);
        model.scaling_raw().slice(0, 0, n).copy_from(out_scales_);
        model.rotation_raw().slice(0, 0, n).copy_from(out_quats_);
        model.opacity_raw().slice(0, 0, n).copy_from(out_opacities_);
        model.sh0().slice(0, 0, n).copy_from(sh.slice(1, 0, 1).contiguous());
        if (rest > 0) {
            const Tensor all = Tensor::arange(int64_t{0}, int64_t{n}, int64_t{1}, Device::CUDA, DataType::Int64);
            sh_value::scatter_canonical_into_shN(model, all, sh.slice(1, 1, 1 + rest).contiguous());
        }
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
