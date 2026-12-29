#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$ROOT"

SETUP=0
CHECK=0
OFFLINE=0
ASSUME_YES=0
while [ $# -gt 0 ]; do
    case "$1" in
        --setup) SETUP=1; shift ;;
        --check) CHECK=1; shift ;;
        --offline) OFFLINE=1; shift ;;
        --yes) ASSUME_YES=1; shift ;;
        --help|-h)
            echo "usage: run-linux.sh [--setup] [--check] [--offline] [--yes] [exocat arguments...]"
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
    x86_64|amd64)
        UV_TARGET="x86_64-unknown-linux-gnu"
        DOWNLOAD_SIZE_MB=6300
        DISK_SPACE_GB=25
        ;;
    aarch64|arm64)
        UV_TARGET="aarch64-unknown-linux-gnu"
        DOWNLOAD_SIZE_MB=3600
        DISK_SPACE_GB=15
        ;;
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

STTY_SAVED=""
TMP_DIR=""
CR=$(printf '\r')
ANSWER=0

restore_stty() {
    if [ -n "$STTY_SAVED" ]; then
        stty "$STTY_SAVED" 2>/dev/null || true
        STTY_SAVED=""
    fi
}

cleanup() {
    if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
        rm -rf "$TMP_DIR"
    fi
    TMP_DIR=""
}

trap 'restore_stty; cleanup' EXIT
trap 'restore_stty; cleanup; exit 130' INT
trap 'restore_stty; cleanup; exit 143' TERM

run_sync() {
    project_dir="$1"
    env_dir="$2"
    (
        cd "$project_dir"
        UV_PROJECT_ENVIRONMENT="$env_dir" "$UV_BIN" sync --frozen --no-dev $OFFLINE_FLAG
    )
}

environment_ready() {
    [ -x "$UV_BIN" ] || return 1
    (
        cd "$ROOT"
        UV_PROJECT_ENVIRONMENT="$MAIN_ENV" "$UV_BIN" sync --check --frozen --no-dev $OFFLINE_FLAG >/dev/null 2>&1
    ) || return 1
    (
        cd "$EXPORT_PROJECT"
        UV_PROJECT_ENVIRONMENT="$EXPORT_ENV" "$UV_BIN" sync --check --frozen --no-dev $OFFLINE_FLAG >/dev/null 2>&1
    ) || return 1
    UV_PROJECT_ENVIRONMENT="$MAIN_ENV" "$UV_BIN" run --no-sync $OFFLINE_FLAG --project "$ROOT" \
        python -c "import exocat, torch, OpenImageIO" >/dev/null 2>&1 || return 1
    UV_PROJECT_ENVIRONMENT="$EXPORT_ENV" "$UV_BIN" run --no-sync $OFFLINE_FLAG --project "$EXPORT_PROJECT" \
        python -c "import torch; assert torch.__version__.split('+')[0] == '2.7.1'" >/dev/null 2>&1 || return 1
    return 0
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

format_download_size() {
    awk -v mb="$DOWNLOAD_SIZE_MB" 'BEGIN { printf "~%.1f GB", mb / 1000 }'
}

format_available_kb() {
    awk -v kb="$1" 'BEGIN { printf "~%.1f GB", kb / 1048576 }'
}

read_free_kb() {
    value=$(df -Pk "$ROOT" 2>/dev/null | awk 'NR==2 { print $4 }') || return 1
    case "${value:-}" in
        ''|*[!0-9]*) return 1 ;;
    esac
    echo "$value"
}

print_insufficient_space() {
    {
        printf '\n'
        printf 'Not enough free disk space for the ExoCat runtime environment.\n\n'
        printf 'Install location: %s\n' "$ROOT/runtime"
        printf 'Required:         ~%s GB\n' "$DISK_SPACE_GB"
        printf 'Free space:       %s\n' "$1"
        printf '\nFree up space and run the launcher again.\n'
    } >&2
}

require_free_space() {
    free_kb=$(read_free_kb || true)
    [ -n "$free_kb" ] || return 0
    free_label=$(format_available_kb "$free_kb")
    required_kb=$((DISK_SPACE_GB * 1024 * 1024))
    if [ "$free_kb" -lt "$required_kb" ]; then
        print_insufficient_space "$free_label"
        return 1
    fi
    return 0
}

runtime_partial() {
    [ -e "$UV_DIR" ] || [ -e "$UV_PYTHON_INSTALL_DIR" ] || [ -e "$MAIN_ENV" ] || [ -e "$EXPORT_ENV" ] || [ -e "$UV_CACHE_DIR" ]
}

read_answer() {
    STTY_SAVED=$(stty -g)
    stty -echo -icanon -icrnl min 1 time 0
    ANSWER=1
    while :; do
        first=$(dd bs=1 count=1 2>/dev/null || true)
        if [ -z "$first" ]; then
            ANSWER=0
            break
        fi
        code=$(printf '%s' "$first" | od -An -tu1 | tr -d ' \n')
        ch="$first"
        if [ "${code:-0}" -ge 128 ] 2>/dev/null; then
            second=$(dd bs=1 count=1 2>/dev/null || true)
            ch="$first$second"
        fi
        case "$ch" in
            y|Y|н|Н) ANSWER=1; break ;;
            n|N|т|Т) ANSWER=0; break ;;
            "$CR") ANSWER=1; break ;;
        esac
    done
    restore_stty
    printf '\n'
    return 0
}

if [ "$CHECK" = "1" ]; then
    check_environments
    exit $?
fi

if environment_ready; then
    mkdir -p "$ROOT/_work"
else
    if [ "$OFFLINE" = "0" ]; then
        if [ "$SETUP" = "0" ] && [ "$ASSUME_YES" = "0" ]; then
            if [ ! -t 0 ]; then
                echo "ExoCat runtime environment is not installed." >&2
                echo "Run the launcher with --setup to install it, or --yes to install and start." >&2
                exit 1
            fi
            free_kb=$(read_free_kb || true)
            free_label="unknown"
            if [ -n "$free_kb" ]; then
                free_label=$(format_available_kb "$free_kb")
                required_kb=$((DISK_SPACE_GB * 1024 * 1024))
                if [ "$free_kb" -lt "$required_kb" ]; then
                    print_insufficient_space "$free_label"
                    exit 1
                fi
            fi
            headline="ExoCat runtime environment will be installed."
            download_text=$(format_download_size)
            if runtime_partial; then
                headline="ExoCat runtime environment will be installed or repaired."
                download_text="at most $download_text"
            fi
            printf '\n'
            printf '%s\n\n' "$headline"
            printf 'Install location: %s\n' "$ROOT/runtime"
            printf 'Download:         %s\n' "$download_text"
            printf 'Disk space:       ~%s GB\n' "$DISK_SPACE_GB"
            printf 'Free space:       %s\n' "$free_label"
            printf '\n'
            printf 'The launcher downloads uv, Python 3.13 and packages for the main\n'
            printf 'and export environments, then clears the download cache. Internet access is required.\n'
            printf '\n'
            printf 'Install now? [Y/N] '
            read_answer
            if [ "$ANSWER" = "0" ]; then
                echo "Installation cancelled. ExoCat was not started." >&2
                echo "Run the launcher again or use --setup to install the environment." >&2
                exit 0
            fi
        else
            require_free_space || exit 1
        fi
    fi

    if [ ! -x "$UV_BIN" ]; then
        if [ "$OFFLINE" = "1" ]; then
            echo "offline mode: uv is not installed in runtime/uv" >&2
            exit 1
        fi
        mkdir -p "$UV_DIR"
        TMP_DIR=$(mktemp -d "$ROOT/runtime/uv/.tmp.XXXXXX")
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

    if ! environment_ready; then
        echo "installation failed: the runtime environment is not ready" >&2
        exit 1
    fi
    if ! "$UV_BIN" cache clean >/dev/null 2>&1; then
        echo "warning: failed to clear the uv cache" >&2
    fi
    mkdir -p "$ROOT/_work"
fi

if [ "$SETUP" = "1" ]; then
    echo "exocat environment ready"
    exit 0
fi

exec env UV_PROJECT_ENVIRONMENT="$MAIN_ENV" "$UV_BIN" run --no-sync $OFFLINE_FLAG --project "$ROOT" exocat "$@"
