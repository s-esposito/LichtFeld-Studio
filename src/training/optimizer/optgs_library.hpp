/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// optgs.cpp's learned optimizer (https://github.com/s-esposito/optgs.cpp), loaded at run time: LichtFeld's build does
// not depend on it. The C API's types below are copied from optgs.cpp's include/optgs.h at OPTGS_API_VERSION 1;
// OptgsLibrary::load refuses a library of another version, so the copies always match the library in use.

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>

namespace lfs::training::optgs {

    inline constexpr uint32_t kApiVersion = 2; // OPTGS_API_VERSION these declarations match

    // optgs_status
    enum Status : int {
        OK = 0,
        ERR_INVALID_ARG,
        ERR_IO,
        ERR_MODEL_FORMAT,
        ERR_SCENE_FORMAT,
        ERR_NO_BACKEND,
        ERR_UNSUPPORTED_OP,
        ERR_OUT_OF_MEMORY,
        ERR_UNIMPLEMENTED,
        ERR_TOO_FEW_ACTIVE,
        ERR_DIVERGED,
    };

    struct Model;   // optgs_model
    struct Session; // optgs_session

    // optgs_run_params
    struct RunParams {
        const char* backend = nullptr; // NULL: the default backend
        int device = 0;
        uint32_t num_steps = 0; // unused by an optimizer-only session
        uint64_t seed = 0;
        float eps2d = 0.0f;       // unused by an optimizer-only session (it renders nothing)
        uint32_t knn_every = 0;   // steps between neighbour searches; 0: 100
        uint32_t active_only = 0; // 0: every Gaussian stepped (optgs's fastest setting); else only those with a gradient
    };
    static_assert(sizeof(RunParams) == 40, "optgs_run_params of API version 2");

    // optgs_gaussians_view: means [n,3], log scales [n,3], quaternions [n,4] WXYZ, logit opacities [n],
    // sh [n,3,(sh_degree+1)^2] channel-major. Host or (the *_device calls) CUDA device memory.
    struct GaussiansView {
        uint32_t n = 0, sh_degree = 0;
        const float* means = nullptr;
        const float* log_scales = nullptr;
        const float* quats_wxyz = nullptr;
        const float* logit_opacities = nullptr;
        const float* sh = nullptr;
    };

    // optgs_step_info
    struct StepInfo {
        uint32_t step = 0, n_active = 0;
        float loss = 0.0f;
    };

    // optgs_row_origin, for set_gaussians_device's per-row origin
    enum RowOrigin : uint8_t { ROW_KEPT = 0,
                               ROW_CHILD = 1,
                               ROW_FRESH = 2,
                               ROW_NEW = 3 };

    // The calls the optimizer uses, resolved from the library.
    struct Api {
        uint32_t (*api_version)();
        const char* (*status_str)(int);
        int (*model_load)(const char* gguf_path, Model** out);
        void (*model_free)(Model*);
        int (*session_create_optimizer)(const Model*, const GaussiansView* init, const RunParams*, Session** out);
        uint32_t (*session_num_gaussians)(const Session*);
        int (*session_last_step)(const Session*, StepInfo* out);
        int (*session_step_with_device_gradients)(Session*, const GaussiansView* grads);
        int (*session_read_gaussians_device)(const Session*, float* means, float* log_scales, float* quats_wxyz,
                                             float* logit_opacities, float* sh);
        int (*session_set_gaussians_device)(Session*, const GaussiansView*, const int32_t* source,
                                            const uint8_t* origin, uint32_t flags);
        void (*session_free)(Session*);
    };

    // liboptgs.so, loaded once per path and kept for the life of the process (a CUDA library is not unloaded).
    class OptgsLibrary {
    public:
        // `path` empty: $OPTGS_LIBRARY, else "liboptgs.so" on the loader's search path. The error says what to fix.
        static std::expected<std::shared_ptr<OptgsLibrary>, std::string> load(const std::string& path);

        const Api& api() const { return api_; }
        const std::string& path() const { return path_; }
        std::string status_text(int status) const;

    private:
        OptgsLibrary() = default;
        void* handle_ = nullptr;
        std::string path_;
        Api api_{};
    };

    // An optgs model (.gguf), freed with the object.
    class OptgsModel {
    public:
        // `path` empty: $OPTGS_MODEL.
        static std::expected<std::unique_ptr<OptgsModel>, std::string> load(std::shared_ptr<OptgsLibrary> library,
                                                                            const std::string& path);
        ~OptgsModel();
        OptgsModel(const OptgsModel&) = delete;
        OptgsModel& operator=(const OptgsModel&) = delete;

        const Model* get() const { return model_; }
        const std::shared_ptr<OptgsLibrary>& library() const { return library_; }

    private:
        OptgsModel() = default;
        std::shared_ptr<OptgsLibrary> library_;
        Model* model_ = nullptr;
    };

} // namespace lfs::training::optgs
