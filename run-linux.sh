#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$ROOT"

SETUP=0
CHECK=0
OFFLINE=0
while [ $# -gt 0 ]; do
    case "$1" in
        --setup) SETUP=1; shift ;;
        --check) CHECK=1; shift ;;
        --offline) OFFLINE=1; shift ;;
        --help|-h)
            echo "usage: run-linux.sh [--setup] [--check] [--offline] [exocat arguments...]"
            exit 0
            ;;
        --*)
            echo "unknown launcher flag: $1" >&2
            exit 2
            ;;
        *) break ;;
    esac
done

if [ "$(uname -s)" != "Linux" ]; then
    echo "run-linux.sh is for Linux; use run-macos.command on macOS." >&2
    exit 1
fi
case "$(uname -m)" in
    x86_64|amd64) UV_TARGET="x86_64-unknown-linux-gnu" ;;
    aarch64|arm64) UV_TARGET="aarch64-unknown-linux-gnu" ;;
    *)
        echo "Unsupported Linux architecture: $(uname -m)" >&2
        exit 1
        ;;
esac

UV_DIR="$ROOT/runtime/uv"
UV_BIN="$UV_DIR/uv"
UV_URL="https://github.com/astral-sh/uv/releases/latest/download/uv-${UV_TARGET}.tar.gz"
MAIN_ENV="$ROOT/runtime/main"
EXPORT_ENV="$ROOT/runtime/export"
EXPORT_PROJECT="$ROOT/envs/export-torch2.7.1"

export UV_CACHE_DIR="$ROOT/runtime/cache"
export UV_PYTHON_INSTALL_DIR="$ROOT/runtime/python"
export UV_PYTHON_PREFERENCE="${UV_PYTHON_PREFERENCE:-only-managed}"

OFFLINE_FLAG=""
if [ "$OFFLINE" = "1" ]; then
    OFFLINE_FLAG="--offline"
fi

run_sync() {
    project_dir="$1"
    env_dir="$2"
    (
        cd "$project_dir"
        UV_PROJECT_ENVIRONMENT="$env_dir" "$UV_BIN" sync --frozen --no-dev $OFFLINE_FLAG
    )
}

check_environments() {
    if [ ! -x "$UV_BIN" ]; then
        echo "check failed: uv is not installed in runtime/uv" >&2
        return 1
    fi
    if ! (
        cd "$ROOT"
        UV_PROJECT_ENVIRONMENT="$MAIN_ENV" "$UV_BIN" sync --check --frozen --no-dev $OFFLINE_FLAG
    ); then
        echo "check failed: main environment does not match uv.lock" >&2
        return 1
    fi
    if ! (
        cd "$EXPORT_PROJECT"
        UV_PROJECT_ENVIRONMENT="$EXPORT_ENV" "$UV_BIN" sync --check --frozen --no-dev $OFFLINE_FLAG
    ); then
        echo "check failed: export environment does not match uv.lock" >&2
        return 1
    fi
    if ! UV_PROJECT_ENVIRONMENT="$MAIN_ENV" "$UV_BIN" run --no-sync $OFFLINE_FLAG --project "$ROOT" \
        python -c "import exocat, torch, OpenImageIO" >/dev/null 2>&1; then
        echo "check failed: main environment cannot import exocat, torch and OpenImageIO" >&2
        return 1
    fi
    if ! UV_PROJECT_ENVIRONMENT="$EXPORT_ENV" "$UV_BIN" run --no-sync $OFFLINE_FLAG --project "$EXPORT_PROJECT" \
        python -c "import torch; assert torch.__version__.split('+')[0] == '2.7.1'" >/dev/null 2>&1; then
        echo "check failed: export environment is not torch 2.7.1" >&2
        return 1
    fi
    if [ ! -d "$ROOT/_work" ]; then
        echo "check failed: _work folder is missing; run --setup first" >&2
        return 1
    fi
    echo "exocat environment ok"
    return 0
}

if [ "$CHECK" = "1" ]; then
    check_environments
    exit $?
fi

if [ ! -x "$UV_BIN" ]; then
    if [ "$OFFLINE" = "1" ]; then
        echo "offline mode: uv is not installed in runtime/uv" >&2
        exit 1
    fi
    mkdir -p "$UV_DIR"
    TMP_DIR=$(mktemp -d "$ROOT/runtime/uv/.tmp.XXXXXX")
    cleanup() {
        if [ -n "${TMP_DIR:-}" ] && [ -d "$TMP_DIR" ]; then
            rm -rf "$TMP_DIR"
        fi
    }
    trap cleanup EXIT INT TERM
    echo "downloading uv..." >&2
    if ! curl -fsSL "$UV_URL" | tar -xz -C "$TMP_DIR"; then
        echo "failed to download uv from $UV_URL" >&2
        exit 1
    fi
    UV_FOUND=$(find "$TMP_DIR" -type f -name uv | head -n 1)
    if [ -z "$UV_FOUND" ]; then
        echo "downloaded uv archive did not contain the uv binary" >&2
        exit 1
    fi
    mv "$UV_FOUND" "$UV_BIN"
    chmod +x "$UV_BIN"
    cleanup
    TMP_DIR=""
    trap - EXIT INT TERM
fi

if ! "$UV_BIN" python install 3.13 --no-bin --no-registry $OFFLINE_FLAG; then
    if [ "$OFFLINE" = "1" ]; then
        echo "offline mode: Python 3.13 is not installed in runtime/python; run once without --offline" >&2
    fi
    exit 1
fi

if ! run_sync "$ROOT" "$MAIN_ENV"; then
    if [ "$OFFLINE" = "1" ]; then
        echo "offline mode: the main environment is incomplete; run once without --offline" >&2
    fi
    exit 1
fi

if ! run_sync "$EXPORT_PROJECT" "$EXPORT_ENV"; then
    if [ "$OFFLINE" = "1" ]; then
        echo "offline mode: the export environment is incomplete; run once without --offline" >&2
    fi
    exit 1
fi

mkdir -p "$ROOT/_work"

if [ "$SETUP" = "1" ]; then
    echo "exocat environment ready"
    exit 0
fi

exec env UV_PROJECT_ENVIRONMENT="$MAIN_ENV" "$UV_BIN" run --no-sync $OFFLINE_FLAG --project "$ROOT" exocat "$@"
