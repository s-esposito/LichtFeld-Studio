#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Sets up the optgs optimizer: builds optgs.cpp's liboptgs.so for this machine's GPU, makes the optgs model from the
# released checkpoint on Hugging Face (optgs.cpp's tools/convert/get_model.sh), and installs both where LichtFeld looks
# when no path is given (<user data dir>/optgs). See docs/optgs_setup.md.
set -euo pipefail

# The optgs.cpp commit LichtFeld is tested with. Its OPTGS_API_VERSION must equal kApiVersion in
# src/training/optimizer/optgs_library.hpp: change both together.
REF=fb1f71921d129035db29f4717157a04962416245
REPO=${OPTGS_CPP_REPO:-}
GITHUB_REPO=s-esposito/optgs.cpp
DIR=${LFS_HOME:-$HOME/.lichtfeld}/data/optgs
MODEL=${OPTGS_MODEL:-}
CHECKPOINT=joint_resplat_v2
CMAKE=${CMAKE:-cmake} # 3.25 or newer
CMAKE_ARGS=()

usage() {
    cat <<EOF
Usage: $(basename "$0") [--model FILE.gguf | --checkpoint NAME] [--ref COMMIT] [--repo URL] [--dir DIR] [-- CMAKE_ARGS...]

  --model FILE  install this model (.gguf) instead of making one; default \$OPTGS_MODEL. Without either, a model
                already installed is kept, else one is made from Hugging Face (needs python3, about 1.2 GB once)
  --checkpoint NAME  the Learn2Splat checkpoint to make the model from: joint_resplat_v2 (default) or joint (the
                paper's); replaces an installed model
  --ref COMMIT  the optgs.cpp commit to build (default: ${REF:0:8})
  --repo URL    where to clone optgs.cpp from (default: \$OPTGS_CPP_REPO, else github.com/$GITHUB_REPO)
  --dir DIR     where to install (default: $DIR, where LichtFeld looks)
  CMAKE_ARGS    passed to optgs.cpp's configure, for example -DCMAKE_CXX_COMPILER=/usr/bin/g++

\$CMAKE names the cmake to use (3.25 or newer), if it is not the one on PATH.
EOF
}

while [[ $# -gt 0 ]]; do
    case $1 in
    --model) MODEL=$2 && shift 2 ;;
    --checkpoint) CHECKPOINT=$2 && FORCE_MODEL=1 && shift 2 ;;
    --ref) REF=$2 && shift 2 ;;
    --repo) REPO=$2 && shift 2 ;;
    --dir) DIR=$2 && shift 2 ;;
    --) shift && CMAKE_ARGS=("$@") && break ;;
    -h | --help) usage && exit 0 ;;
    *) usage >&2 && exit 2 ;;
    esac
done

die() {
    echo "setup_optgs: $*" >&2
    exit 1
}
for tool in git "$CMAKE" nvcc; do
    command -v "$tool" >/dev/null || die "$tool not found on PATH"
done
[[ -z $MODEL || -f $MODEL ]] || die "no model at '$MODEL'"

SRC=$DIR/optgs.cpp
mkdir -p "$DIR"
if [[ ! -d $SRC/.git ]]; then
    if [[ -n $REPO ]]; then
        git clone "$REPO" "$SRC" || die "cannot clone $REPO"
    elif command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
        gh repo clone "$GITHUB_REPO" "$SRC" || die "cannot clone $GITHUB_REPO"
    else
        git clone "https://github.com/$GITHUB_REPO.git" "$SRC" ||
            die "cannot clone $GITHUB_REPO (while it is private: ask for access, then sign in with gh auth login)"
    fi
fi
git -C "$SRC" cat-file -e "$REF^{commit}" 2>/dev/null || git -C "$SRC" fetch origin
git -C "$SRC" checkout --quiet --detach "$REF"

# The kernels are compiled for one GPU architecture: this machine's (compute capability 8.9 -> 89-real).
if [[ " ${CMAKE_ARGS[*]} " != *CMAKE_CUDA_ARCHITECTURES* ]]; then
    cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '. ')
    if [[ $cap =~ ^[0-9]+$ ]]; then
        CMAKE_ARGS+=("-DCMAKE_CUDA_ARCHITECTURES=$cap-real")
    else
        echo "setup_optgs: cannot read the GPU's compute capability; building for optgs.cpp's default (RTX 40xx)"
    fi
fi
command -v ninja >/dev/null && [[ ! -f $SRC/build/CMakeCache.txt ]] && CMAKE_ARGS+=(-G Ninja)

"$CMAKE" -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release -DOPTGS_CUDA=ON -DOPTGS_BUILD_SHARED=ON \
    -DOPTGS_BUILD_TESTS=OFF "${CMAKE_ARGS[@]}"
"$CMAKE" --build "$SRC/build" --target optgs_shared --parallel

# A link, not a copy: the library finds its Slang compiler through its build tree.
ln -sfn "$SRC/build/liboptgs.so" "$DIR/liboptgs.so"
if [[ -n $MODEL ]]; then
    cp "$MODEL" "$DIR/model.gguf"
elif [[ ! -f $DIR/model.gguf || -n ${FORCE_MODEL:-} ]]; then
    "$SRC/tools/convert/get_model.sh" --checkpoint "$CHECKPOINT" "$DIR/model.gguf.part" ||
        die "cannot make the model (see above); or pass one with --model FILE.gguf"
    mv "$DIR/model.gguf.part" "$DIR/model.gguf"
fi

# Load what was installed, as LichtFeld will: the API version it expects, and the model.
EXPECTED=$(sed -n 's/.*kApiVersion = \([0-9]*\);.*/\1/p' \
    "$(dirname "$0")/../src/training/optimizer/optgs_library.hpp")
if command -v python3 >/dev/null; then
    python3 - "$DIR/liboptgs.so" "$EXPECTED" "$DIR/model.gguf" <<'EOF' || die "the installed files do not load"
import ctypes, os, sys
lib = ctypes.CDLL(sys.argv[1])
if (version := lib.optgs_api_version()) != int(sys.argv[2]):
    sys.exit(f"setup_optgs: liboptgs.so has API version {version}, this LichtFeld expects {sys.argv[2]}")
if os.path.isfile(sys.argv[3]):
    lib.optgs_status_str.restype = ctypes.c_char_p
    model = ctypes.c_void_p()
    if status := lib.optgs_model_load(sys.argv[3].encode(), ctypes.byref(model)):
        sys.exit(f"setup_optgs: the model does not load: {lib.optgs_status_str(status).decode()}")
EOF
fi

echo "setup_optgs: installed $DIR/liboptgs.so (optgs.cpp ${REF:0:8}, API version $EXPECTED)"
echo "setup_optgs: installed $DIR/model.gguf"
echo "setup_optgs: ready. Train with: LichtFeld-Studio -d <dataset> -o <output> --optimizer optgs"
