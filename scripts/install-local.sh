#!/bin/sh
set -eu

PYTHON_VERSION=3.14.10
voice_local=0
dry_run=0

show_usage() {
    cat <<'USAGE'
Usage: scripts/install-local.sh [options]

Install this checkout of Free Claude Code into the global uv tool environment.

Options:
  --voice-local  Include local Whisper transcription support.
  --dry-run      Print the install command without changing the installation.
  --help         Show this help text.
USAGE
}

fail() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --voice-local)
            voice_local=1
            ;;
        --dry-run)
            dry_run=1
            ;;
        --help|-h)
            show_usage
            exit 0
            ;;
        *)
            show_usage >&2
            fail "unknown option: $1"
            ;;
    esac
    shift
done

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH='' cd -- "$script_dir/.." && pwd)
[ -f "$repo_root/pyproject.toml" ] || fail "Could not find pyproject.toml in $repo_root."

if [ "$voice_local" -eq 1 ]; then
    package="${repo_root}[voice_local]"
else
    package=$repo_root
fi

if [ "$dry_run" -eq 1 ]; then
    printf '+ uv tool install --force --python %s %s\n' "$PYTHON_VERSION" "$package"
    exit 0
fi

command -v uv >/dev/null 2>&1 || fail "uv is required. Install uv, then rerun this script."

running=$(
    ps -A -o pid= -o args= 2>/dev/null |
        awk '
            BEGIN {
                count = split("fcc-desktop fcc-server fcc-claude fcc-codex fcc-pi fcc-opencode fcc-cline fcc-hermes fcc-dsh fcc-grok fcc-muse fcc-aider fcc-agy fcc-doctor fcc-update", commands, " ")
            }
            {
                process_id = $1
                $1 = ""
                sub(/^[[:space:]]+/, "")
                for (i = 1; i <= count; i++) {
                    pattern = "(^|/)" commands[i] "([[:space:]]|$)"
                    if ($0 ~ pattern) {
                        print commands[i] " (PID " process_id ")"
                        next
                    }
                }
            }
        '
) || true
if [ -n "$running" ]; then
    printf 'Free Claude Code processes are still running:\n%s\n' "$running" >&2
    fail "Stop FCC and its launchers before replacing the global installation."
fi

uv tool install --force --python "$PYTHON_VERSION" "$package"
uv tool update-shell

tool_bin=$(uv tool dir --bin)
[ -x "$tool_bin/fcc-server" ] || fail "FCC installation did not create $tool_bin/fcc-server."
"$tool_bin/fcc-server" --version
printf '\nInstalled this checkout globally. Start FCC with: fcc-server\n'
