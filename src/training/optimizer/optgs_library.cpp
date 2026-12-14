/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "optgs_library.hpp"

#include <cstdlib>
#include <filesystem>
#include <format>
#include <map>
#include <mutex>
#include <type_traits>

#ifdef _WIN32
#include <Windows.h>
#else
#include <dlfcn.h>
#endif

namespace lfs::training::optgs {

    namespace {
        // The file scripts/setup_optgs.sh installs under the user data folder, or empty when it is not there.
        std::string installed(const char* file) {
            const char* data_dir = std::getenv("LFS_RESOLVED_DATA_DIR");
            if (!data_dir || !*data_dir)
                return {};
            const auto path = std::filesystem::path(data_dir) / "optgs" / file;
            std::error_code ec;
            return std::filesystem::is_regular_file(path, ec) ? path.string() : std::string();
        }

        // The path given, else the environment variable's, else the installed file's.
        std::string resolve(const std::string& value, const char* env_name, const char* file) {
            if (!value.empty())
                return value;
            if (const char* env = std::getenv(env_name); env && *env)
                return env;
            return installed(file);
        }

        void* open_library(const std::string& path, std::string& error) {
#ifdef _WIN32
            void* handle = reinterpret_cast<void*>(LoadLibraryA(path.c_str()));
            if (!handle)
                error = std::format("error {}", GetLastError());
#else
            // RTLD_LOCAL: liboptgs.so's own dependencies (Slang, its static CUDA runtime) stay out of LichtFeld's
            // symbol namespace.
            void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!handle) {
                const char* message = dlerror();
                error = message ? message : "unknown error";
            }
#endif
            return handle;
        }

        void* find_symbol(void* handle, const char* name) {
#ifdef _WIN32
            return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name));
#else
            return dlsym(handle, name);
#endif
        }
    } // namespace

    std::expected<std::shared_ptr<OptgsLibrary>, std::string> OptgsLibrary::load(const std::string& requested) {
        std::string path = resolve(requested, "OPTGS_LIBRARY", "liboptgs.so");
        if (path.empty())
            path = "liboptgs.so"; // on the loader's search path

        // A library is loaded once per path and never unloaded: the CUDA state it creates lives as long as the
        // process does.
        static std::mutex mutex;
        static std::map<std::string, std::shared_ptr<OptgsLibrary>> loaded;
        std::lock_guard lock(mutex);
        if (const auto it = loaded.find(path); it != loaded.end())
            return it->second;

        std::string error;
        void* handle = open_library(path, error);
        if (!handle)
            return std::unexpected(std::format(
                "optgs optimizer: cannot load '{}' ({}). Run scripts/setup_optgs.sh (docs/optgs_setup.md), or set "
                "optgs Library in the training panel, --optgs-library or $OPTGS_LIBRARY to liboptgs.so from a build "
                "of optgs.cpp with -DOPTGS_CUDA=ON -DOPTGS_BUILD_SHARED=ON.",
                path, error));

        const auto version = reinterpret_cast<uint32_t (*)()>(find_symbol(handle, "optgs_api_version"));
        if (!version)
            return std::unexpected(std::format(
                "optgs optimizer: '{}' predates optgs_api_version; rebuild it from an optgs.cpp checkout with API "
                "version {}.",
                path, kApiVersion));
        if (const uint32_t v = version(); v != kApiVersion)
            return std::unexpected(std::format(
                "optgs optimizer: '{}' has API version {}, LichtFeld expects {}. Use a library built from a matching "
                "optgs.cpp checkout.",
                path, v, kApiVersion));

        std::shared_ptr<OptgsLibrary> lib(new OptgsLibrary());
        lib->handle_ = handle;
        lib->path_ = path;
        Api& a = lib->api_;
        const char* missing = nullptr;
        const auto bind = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(find_symbol(handle, name));
            if (!fn && !missing)
                missing = name;
        };
        a.api_version = version;
        bind(a.status_str, "optgs_status_str");
        bind(a.model_load, "optgs_model_load");
        bind(a.model_free, "optgs_model_free");
        bind(a.session_create_optimizer, "optgs_session_create_optimizer");
        bind(a.session_bind_device_columns, "optgs_session_bind_device_columns");
        bind(a.session_step_bound, "optgs_session_step_bound");
        bind(a.session_set_gaussians_bound, "optgs_session_set_gaussians_bound");
        bind(a.session_free, "optgs_session_free");
        if (missing)
            return std::unexpected(std::format("optgs optimizer: '{}' has no {}.", path, missing));

        loaded.emplace(path, lib);
        return lib;
    }

    std::string OptgsLibrary::status_text(const int status) const {
        const char* text = api_.status_str ? api_.status_str(status) : nullptr;
        return text ? text : std::format("status {}", status);
    }

    std::expected<std::unique_ptr<OptgsModel>, std::string> OptgsModel::load(std::shared_ptr<OptgsLibrary> library,
                                                                             const std::string& requested) {
        const std::string path = resolve(requested, "OPTGS_MODEL", "model.gguf");
        if (path.empty())
            return std::unexpected("optgs optimizer: no model. Run scripts/setup_optgs.sh --model FILE.gguf "
                                   "(docs/optgs_setup.md), or set optgs Model in the training panel, --optgs-model "
                                   "or $OPTGS_MODEL to an optgs model (.gguf).");
        Model* model = nullptr;
        if (const int status = library->api().model_load(path.c_str(), &model); status != OK)
            return std::unexpected(std::format("optgs optimizer: cannot load the model '{}': {}.", path,
                                               library->status_text(status)));
        std::unique_ptr<OptgsModel> out(new OptgsModel());
        out->library_ = std::move(library);
        out->model_ = model;
        return out;
    }

    OptgsModel::~OptgsModel() {
        if (model_)
            library_->api().model_free(model_);
    }

} // namespace lfs::training::optgs
