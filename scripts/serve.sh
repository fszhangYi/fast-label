#!/usr/bin/env bash
# Thin wrapper → ../start_web.sh (rs-detect-aligned entrypoint)
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/start_web.sh" "$@"
