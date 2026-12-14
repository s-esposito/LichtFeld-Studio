/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

// The optgs optimizer's library loader. Without a liboptgs.so it checks the refusals; with OPTGS_TEST_LIBRARY (and
// OPTGS_TEST_MODEL, a .gguf) it loads a real one.

#include "optgs_library.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>

using namespace lfs::training::optgs;

namespace {
    const char* env(const char* name) {
        const char* value = std::getenv(name);
        return value && *value ? value : nullptr;
    }
} // namespace

TEST(OptgsLibrary, MissingFileSaysHowToSetIt) {
    const auto lib = OptgsLibrary::load("/nonexistent/liboptgs.so");
    ASSERT_FALSE(lib);
    EXPECT_NE(lib.error().find("cannot load '/nonexistent/liboptgs.so'"), std::string::npos) << lib.error();
    EXPECT_NE(lib.error().find("--optgs-library"), std::string::npos) << lib.error();
}

TEST(OptgsLibrary, NotALibrary) {
    const auto path = std::filesystem::temp_directory_path() / "lfs_optgs_not_a_library.so";
    std::ofstream(path) << "not a shared library";
    const auto lib = OptgsLibrary::load(path.string());
    std::filesystem::remove(path);
    ASSERT_FALSE(lib);
    EXPECT_NE(lib.error().find("cannot load"), std::string::npos) << lib.error();
}

#ifndef _WIN32
TEST(OptgsLibrary, WithNoPathUsesTheInstalledLibrary) {
    // What scripts/setup_optgs.sh installs: <data dir>/optgs/liboptgs.so. An explicit path and $OPTGS_LIBRARY win.
    const auto data_dir = std::filesystem::temp_directory_path() / "lfs_optgs_data_dir";
    const auto installed = data_dir / "optgs" / "liboptgs.so";
    std::filesystem::create_directories(installed.parent_path());
    std::ofstream(installed) << "not a shared library";
    const char* previous = env("OPTGS_LIBRARY");
    const std::string saved = previous ? previous : "";
    unsetenv("OPTGS_LIBRARY");
    setenv("LFS_RESOLVED_DATA_DIR", data_dir.c_str(), 1);

    const auto lib = OptgsLibrary::load("");
    ASSERT_FALSE(lib);
    EXPECT_NE(lib.error().find("cannot load '" + installed.string() + "'"), std::string::npos) << lib.error();

    setenv("OPTGS_LIBRARY", "/nonexistent/from_env.so", 1);
    const auto from_env = OptgsLibrary::load("");
    ASSERT_FALSE(from_env);
    EXPECT_NE(from_env.error().find("'/nonexistent/from_env.so'"), std::string::npos) << from_env.error();

    unsetenv("LFS_RESOLVED_DATA_DIR");
    if (previous)
        setenv("OPTGS_LIBRARY", saved.c_str(), 1);
    else
        unsetenv("OPTGS_LIBRARY");
    std::filesystem::remove_all(data_dir);
}

TEST(OptgsLibrary, ALibraryWithoutTheVersionCallIsTooOld) {
    // A loadable library without optgs_api_version, as a liboptgs.so from before versioning is.
    const auto lib = OptgsLibrary::load("libm.so.6");
    ASSERT_FALSE(lib);
    EXPECT_NE(lib.error().find("predates optgs_api_version"), std::string::npos) << lib.error();
}
#endif

TEST(OptgsLibrary, LoadsARealLibraryAndModel) {
    const char* path = env("OPTGS_TEST_LIBRARY");
    if (!path)
        GTEST_SKIP() << "OPTGS_TEST_LIBRARY not set";
    const auto lib = OptgsLibrary::load(path);
    ASSERT_TRUE(lib) << lib.error();
    EXPECT_EQ((*lib)->api().api_version(), kApiVersion);
    EXPECT_EQ((*lib)->status_text(ERR_OUT_OF_MEMORY).empty(), false);
    // Loaded once per path.
    const auto again = OptgsLibrary::load(path);
    ASSERT_TRUE(again);
    EXPECT_EQ(lib->get(), again->get());

    const auto missing = OptgsModel::load(*lib, "/nonexistent.gguf");
    ASSERT_FALSE(missing);
    EXPECT_NE(missing.error().find("cannot load the model"), std::string::npos) << missing.error();

    const char* model_path = env("OPTGS_TEST_MODEL");
    if (!model_path)
        GTEST_SKIP() << "OPTGS_TEST_MODEL not set";
    const auto model = OptgsModel::load(*lib, model_path);
    ASSERT_TRUE(model) << model.error();
    EXPECT_NE((*model)->get(), nullptr);
}
