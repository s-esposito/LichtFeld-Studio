# Setting up the optgs optimizer

The optgs optimizer (`--optimizer optgs`) steps the Gaussians with a learned model in place of Adam. LichtFeld renders
and computes the gradients; [optgs.cpp](https://github.com/s-esposito/optgs.cpp) takes the step. It needs two files
that LichtFeld does not ship: optgs.cpp's library, `liboptgs.so`, and the optgs model, a `.gguf` file. One script
builds the library and makes the model from optgs's released weights on Hugging Face. Design, settings and results are in [optgs_strategies_plan.md](optgs_strategies_plan.md).

Linux with an NVIDIA GPU only. The setup was tested on Ubuntu 22.04 with an RTX 4090.

## Setup

1. **Build LichtFeld** from this branch, as any LichtFeld checkout (the repository's README). optgs adds no build
   dependency: the library is loaded when a run asks for it.
2. **Run the script:**

   ```bash
   scripts/setup_optgs.sh
   ```

   The first run takes a few minutes, most of it downloading (184 MB of weights, about 1 GB of CPU-only PyTorch for
   the conversion). It ends with `setup_optgs: ready`. While optgs.cpp is a private repository, you need access to it
   and `gh auth login` first.
3. **Train:**

   ```bash
   LichtFeld-Studio -d <dataset> -o <output> --optimizer optgs --strategy mcmc
   ```

   or choose **optgs** under Optimizer in the training panel. The log names the library it loaded:
   `optgs optimizer: .../liboptgs.so (API version 6)`.

## What the script needs

| | |
|---|---|
| git, curl | |
| CMake 3.25 or newer | Ubuntu 22.04's is 3.22: name a newer one with `CMAKE=/path/to/cmake scripts/setup_optgs.sh ...` |
| nvcc 12 (the CUDA toolkit) on `PATH` | the one LichtFeld is built with |
| a C++20 compiler, GCC 10 or newer | |
| network access | GitHub (optgs.cpp), Hugging Face (the weights), PyPI and download.pytorch.org (the converter's environment); optgs.cpp also downloads its Slang compiler when it configures |
| python3 with venv | to make the model (Ubuntu: `sudo apt install python3-venv`); not needed with `--model` |

## What the script does

1. Clones optgs.cpp into `~/.lichtfeld/data/optgs/optgs.cpp` and checks out the commit this LichtFeld is tested with.
   The commit is pinned in the script, because LichtFeld refuses a library of another API version.
2. Builds `liboptgs.so` with the native CUDA kernels, for this machine's GPU (read with `nvidia-smi`).
3. Installs `~/.lichtfeld/data/optgs/liboptgs.so`, a link into the build.
4. Makes `~/.lichtfeld/data/optgs/model.gguf` with optgs.cpp's `tools/convert/get_model.sh`, unless one is installed
   or given with `--model`: see [The model](#the-model).
5. Loads both, and checks the library's API version against the one LichtFeld expects.

Running it again updates the checkout and rebuilds what changed. Run it again after pulling a LichtFeld commit that
changes the pinned commit, or after changing the GPU.

| Option | |
|---|---|
| `--model FILE` | install this model instead of making one; default `$OPTGS_MODEL`. Without either, an installed model is kept, else one is made |
| `--checkpoint NAME` | make the model from this checkpoint, `joint_resplat_v2` (default) or `joint`, replacing an installed one |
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

The model is not distributed as a `.gguf` file. It is made from one of Learn2Splat's released optimizer
checkpoints on Hugging Face ([`autonomousvision/learn2splat`](https://huggingface.co/autonomousvision/learn2splat),
CC-BY-4.0) by optgs.cpp's converter:

| `--checkpoint` | |
|---|---|
| `joint_resplat_v2` (default) | "Learn2Splat (ReSplat-Base)", trained with the released ReSplat-Base initializer for sparse views; on dense views from SfM points it scores as `joint` does |
| `joint` | the paper's checkpoint. The results in [optgs_strategies_plan.md](optgs_strategies_plan.md) were measured with it |

Both have the same architecture and settings. The script runs optgs.cpp's `tools/convert/get_model.sh`, which:

1. downloads the checkpoint at a pinned revision and checks its sha256;
2. makes a CPU-only Python environment with PyTorch and gguf-py, once (set `OPTGS_PYTHON` to use your own Python
   that has torch, gguf, pyyaml and numpy);
3. converts the checkpoint, and compares the result with the reference model's sha256.

Downloads and that environment are kept in `~/.cache/optgs`. No GPU is used. To remake the model, delete
`~/.lichtfeld/data/optgs/model.gguf` and run the script again; `--checkpoint NAME` always remakes it. optgs.cpp's README, section Model, has the details.

The model was trained with spherical harmonics of degree 3, which is the only degree the optgs optimizer runs with.

## Building by hand

What the script runs, for a setup it does not fit:

```bash
git clone https://github.com/s-esposito/optgs.cpp.git && cd optgs.cpp
git checkout <the commit named REF in scripts/setup_optgs.sh>
tools/convert/get_model.sh          # l2s_joint_resplat_v2.gguf
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOPTGS_CUDA=ON -DOPTGS_BUILD_SHARED=ON -DOPTGS_BUILD_TESTS=OFF \
    -DCMAKE_CUDA_ARCHITECTURES=89-real    # 86-real for RTX 30xx, 80-real for A100, 90-real for H100
cmake --build build --target optgs_shared
```

Then pass `--optgs-library optgs.cpp/build/liboptgs.so --optgs-model l2s_joint_resplat_v2.gguf`, or set `$OPTGS_LIBRARY` and
`$OPTGS_MODEL`. Leave `liboptgs.so` in its build folder: it loads its Slang compiler from there.

## Problems

| Message | Cause and fix |
|---|---|
| `cannot clone s-esposito/optgs.cpp` | while the repository is private: no access, or not signed in (`gh auth login`) |
| `cannot make a venv` | install `python3-venv`, or set `OPTGS_PYTHON` to a Python with torch, gguf, pyyaml and numpy |
| `cannot download https://huggingface.co/...` | no network access to Hugging Face; or pass a model with `--model` |
| `CMake 3.25 or higher is required` | name a newer CMake with `CMAKE=...` |
| a compile error with a conda environment active | conda's compilers are older than the prebuilt Slang needs: pass the system's, `-- -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++` |
| `has API version N, LichtFeld expects M` | the library and LichtFeld are from different times: run the script again from this checkout |
| `optgs optimizer: no model` | no model installed: run the script again |
| `optgs optimizer: cannot load '...liboptgs.so'` | the build folder was moved or removed: run the script again |

## Tests

```bash
cmake --build build --target lichtfeld_optgs_library_tests lichtfeld_row_map_tests lichtfeld_adam_without_moments_tests
OPTGS_TEST_LIBRARY=~/.lichtfeld/data/optgs/liboptgs.so OPTGS_TEST_MODEL=~/.lichtfeld/data/optgs/model.gguf \
    build/tests/lichtfeld_optgs_library_tests
```

Without the two variables, the loader's test that needs a real library skips itself.
