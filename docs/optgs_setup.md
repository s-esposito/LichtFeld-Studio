# Setting up the optgs optimizer

The optgs optimizer (`--optimizer optgs`) steps the Gaussians with a learned model in place of Adam. LichtFeld renders
and computes the gradients; [optgs.cpp](https://github.com/s-esposito/optgs.cpp) takes the step. It needs two files
that LichtFeld does not ship: optgs.cpp's library, `liboptgs.so`, and an optgs model, a `.gguf` file. One script
builds and installs both. Design, settings and results are in [optgs_strategies_plan.md](optgs_strategies_plan.md).

Linux with an NVIDIA GPU only. The setup was tested on Ubuntu 22.04 with an RTX 4090.

## Setup

1. **Build LichtFeld** from this branch, as any LichtFeld checkout (the repository's README). optgs adds no build
   dependency: the library is loaded when a run asks for it.
2. **Get access to optgs.cpp.** The repository is private: ask its owner to add you, then sign in with
   `gh auth login` or add an SSH key to your GitHub account.
3. **Get the model**, `l2s_joint.gguf` (10 MB), from a colleague who has it. See [The model](#the-model) to make it
   yourself.
4. **Run the script:**

   ```bash
   scripts/setup_optgs.sh --model /path/to/l2s_joint.gguf
   ```

   It takes about a minute. It ends with `setup_optgs: ready`.
5. **Train:**

   ```bash
   LichtFeld-Studio -d <dataset> -o <output> --optimizer optgs --strategy mcmc
   ```

   or choose **optgs** under Optimizer in the training panel. The log names the library it loaded:
   `optgs optimizer: .../liboptgs.so (API version 6)`.

## What the script needs

| | |
|---|---|
| git, and access to optgs.cpp | step 2 above |
| CMake 3.25 or newer | Ubuntu 22.04's is 3.22: name a newer one with `CMAKE=/path/to/cmake scripts/setup_optgs.sh ...` |
| nvcc 12 (the CUDA toolkit) on `PATH` | the one LichtFeld is built with |
| a C++20 compiler, GCC 10 or newer | |
| network access | optgs.cpp downloads its Slang compiler when it configures |
| python3 | optional: the script uses it to check that the installed files load |

## What the script does

1. Clones optgs.cpp into `~/.lichtfeld/data/optgs/optgs.cpp` and checks out the commit this LichtFeld is tested with.
   The commit is pinned in the script, because LichtFeld refuses a library of another API version.
2. Builds `liboptgs.so` with the native CUDA kernels, for this machine's GPU (read with `nvidia-smi`).
3. Installs `~/.lichtfeld/data/optgs/liboptgs.so` (a link into the build) and `~/.lichtfeld/data/optgs/model.gguf`
   (a copy of `--model`).
4. Loads both, and checks the library's API version against the one LichtFeld expects.

Running it again updates the checkout and rebuilds what changed. Run it again after pulling a LichtFeld commit that
changes the pinned commit, or after changing the GPU.

| Option | |
|---|---|
| `--model FILE` | the model to install; default `$OPTGS_MODEL`. Without one, an installed model is kept |
| `--ref COMMIT` | another optgs.cpp commit |
| `--repo URL` | another place to clone optgs.cpp from; default `$OPTGS_CPP_REPO`, else GitHub |
| `--dir DIR` | another install folder. LichtFeld does not look there: pass the paths as below |
| `-- ARGS` | passed to optgs.cpp's CMake configure, for example `-- -DCMAKE_CXX_COMPILER=/usr/bin/g++` |

With `LFS_HOME` set, the folder is `$LFS_HOME/data/optgs`, as for LichtFeld's other data.

## Where LichtFeld looks

For the library and for the model, the first of these that is set:

1. the path in the training panel (optgs Library, optgs Model), or `--optgs-library` and `--optgs-model`. The panel
   remembers the files chosen with Browse;
2. `$OPTGS_LIBRARY` and `$OPTGS_MODEL`;
3. the installed files, `<data folder>/optgs/liboptgs.so` and `<data folder>/optgs/model.gguf`. The panel shows
   them as "(from setup_optgs.sh)".

With none of them, the library is searched as `liboptgs.so` on the system loader's path, and a run without a model is
refused.

## The model

`l2s_joint.gguf` is optgs's released L2S checkpoint, converted for optgs.cpp. To convert it yourself, in the optgs
(PyTorch) environment with `pip install gguf`:

```bash
python ~/.lichtfeld/data/optgs/optgs.cpp/tools/convert/convert_optgs_to_gguf.py \
    joint/checkpoints/epoch_7-step_150000.ckpt l2s_joint.gguf
scripts/setup_optgs.sh --model l2s_joint.gguf
```

The model was trained with spherical harmonics of degree 3, which is the only degree the optgs optimizer runs with.

## Building by hand

What the script runs, for a setup it does not fit:

```bash
git clone git@github.com:s-esposito/optgs.cpp.git && cd optgs.cpp
git checkout <the commit named REF in scripts/setup_optgs.sh>
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOPTGS_CUDA=ON -DOPTGS_BUILD_SHARED=ON -DOPTGS_BUILD_TESTS=OFF \
    -DCMAKE_CUDA_ARCHITECTURES=89-real    # 86-real for RTX 30xx, 80-real for A100, 90-real for H100
cmake --build build --target optgs_shared
```

Then pass `--optgs-library optgs.cpp/build/liboptgs.so --optgs-model l2s_joint.gguf`, or set `$OPTGS_LIBRARY` and
`$OPTGS_MODEL`. Leave `liboptgs.so` in its build folder: it loads its Slang compiler from there.

## Problems

| Message | Cause and fix |
|---|---|
| `cannot clone s-esposito/optgs.cpp` | no access to the private repository, or not signed in: step 2 |
| `CMake 3.25 or higher is required` | name a newer CMake with `CMAKE=...` |
| a compile error with a conda environment active | conda's compilers are older than the prebuilt Slang needs: pass the system's, `-- -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++` |
| `has API version N, LichtFeld expects M` | the library and LichtFeld are from different times: run the script again from this checkout |
| `optgs optimizer: no model` | no model installed: run the script with `--model` |
| `optgs optimizer: cannot load '...liboptgs.so'` | the build folder was moved or removed: run the script again |

## Tests

```bash
cmake --build build --target lichtfeld_optgs_library_tests lichtfeld_row_map_tests lichtfeld_adam_without_moments_tests
OPTGS_TEST_LIBRARY=~/.lichtfeld/data/optgs/liboptgs.so OPTGS_TEST_MODEL=~/.lichtfeld/data/optgs/model.gguf \
    build/tests/lichtfeld_optgs_library_tests
```

Without the two variables, the loader's test that needs a real library skips itself.
