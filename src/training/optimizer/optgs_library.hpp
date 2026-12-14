/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// optgs.cpp's learned optimizer (https://github.com/s-esposito/optgs.cpp), loaded at run time: LichtFeld's build does
// not depend on it. The C API's types below are copied from optgs.cpp's include/optgs.h at kApiVersion;
// OptgsLibrary::load refuses a library of another version, so the copies always match the library in use.

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>

namespace lfs::training::optgs {

    inline constexpr uint32_t kApiVersion = 6; // OPTGS_API_VERSION these declarations match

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
        uint64_t seed = 0;      // of the initial network state
        uint32_t knn_every = 0; // steps between neighbour searches; 0: 1
        // 0: only the Gaussians with a gradient stepped (with knn_every 1, setting A, the released config's); else
        // every Gaussian (with knn_every 100, setting B, optgs's fastest)
        uint32_t all_rows = 0;
    };
    static_assert(sizeof(RunParams) == 32 && offsetof(RunParams, seed) == 16 && offsetof(RunParams, knn_every) == 24 &&
                      offsetof(RunParams, all_rows) == 28,
                  "optgs_run_params of API version 6");

    // optgs_gaussians_view: means [n,3], log scales [n,3], quaternions [n,4] WXYZ, logit opacities [n],
    // sh [n,3,(sh_degree+1)^2] channel-major, in host memory (the session's creation).
    struct GaussiansView {
        uint32_t n = 0, sh_degree = 0;
        const float* means = nullptr;
        const float* log_scales = nullptr;
        const float* quats_wxyz = nullptr;
        const float* logit_opacities = nullptr;
        const float* sh = nullptr;
    };

    // optgs_column: a CUDA device pointer to row 0 and the floats between rows; a row's components are contiguous.
    struct Column {
        float* ptr = nullptr;
        uint32_t row_stride = 0;
    };
    // sh_rest's layouts, element f = coeff * 3 + channel of the 15 coefficients after the DC term.
    inline constexpr uint32_t SH_ROWS = 0u;       // OPTGS_SH_ROWS: [rows, 15, 3], row_stride apart
    inline constexpr uint32_t SH_SWIZZLED32 = 1u; // OPTGS_SH_SWIZZLED32: LichtFeld's float4 groups of 32 rows
    // optgs_device_columns: raw values (or their gradient), SH degree 3.
    struct DeviceColumns {
        uint32_t n = 0, sh_degree = 0;
        Column means, log_scales, quats_wxyz, logit_opacities, sh0, sh_rest;
        uint32_t sh_rest_layout = SH_ROWS;
    };
    static_assert(sizeof(Column) == 16 && sizeof(DeviceColumns) == 112 && offsetof(DeviceColumns, sh_rest_layout) == 104,
                  "optgs_device_columns of API version 6");

    // optgs_row_origin, for set_gaussians_bound's per-row origin
    enum RowOrigin : uint8_t { ROW_KEPT = 0,
                               ROW_CHILD = 1,
                               ROW_FRESH = 2,
                               ROW_NEW = 3 };

    // optgs_session_set_gaussians flags
    inline constexpr uint32_t RESET_OPACITY_MOMENTS = 1u; // OPTGS_RESET_OPACITY_MOMENTS

    // The calls the optimizer uses, resolved from the library.
    struct Api {
        uint32_t (*api_version)();
        const char* (*status_str)(int);
        int (*model_load)(const char* gguf_path, Model** out);
        void (*model_free)(Model*);
        int (*session_create_optimizer)(const Model*, const GaussiansView* init, const RunParams*, Session** out);
        int (*session_bind_device_columns)(Session*, const DeviceColumns* params, const DeviceColumns* grads);
        int (*session_step_bound)(Session*);
        int (*session_set_gaussians_bound)(Session*, uint32_t n, const int32_t* source, const uint8_t* origin,
                                           uint32_t flags);
        void (*session_free)(Session*);
    };

    // liboptgs.so, loaded once per path and kept for the life of the process (a CUDA library is not unloaded).
    class OptgsLibrary {
    public:
        // `path` empty: $OPTGS_LIBRARY, else the one scripts/setup_optgs.sh installed (<data dir>/optgs), else
        // "liboptgs.so" on the loader's search path. The error says what to fix.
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
        // `path` empty: $OPTGS_MODEL, else the one scripts/setup_optgs.sh installed (<data dir>/optgs/model.gguf).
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
