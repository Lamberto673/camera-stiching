#!/usr/bin/env bash
# Run uav_stitch from any shell. The program is built inside WSL Ubuntu
# (build-wsl/), so from Git Bash / MSYS on Windows this forwards to WSL.
#   bash scripts/uav.sh --mode watch --in data/incoming --version V3 --sift-features 2000
# Any other tool in build-wsl/ works too:  bash scripts/uav.sh --tool benchmark_gemm
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TOOL=uav_stitch
if [ "$1" = "--tool" ]; then TOOL="$2"; shift 2; fi

case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    # Windows shell: hand over to WSL, starting in the project folder.
    export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'   # keep arguments untouched
    WINROOT="$(cd "$ROOT" && pwd -W)"
    exec wsl.exe -d "${UAV_WSL_DISTRO:-Ubuntu}" --cd "$WINROOT" -- "./build-wsl/$TOOL" "$@"
    ;;
  *)
    cd "$ROOT" && exec "./build-wsl/$TOOL" "$@"
    ;;
esac
