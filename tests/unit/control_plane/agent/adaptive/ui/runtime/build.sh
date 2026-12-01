#!/usr/bin/env bash
# Build the reference render runtime into $1 (default ./runtime.js).
# Needs an adaptive-frontend checkout with node_modules (react, react-dom, sucrase, esbuild).
set -e
FE="${ADAPTIVE_FRONTEND_DIR:-/path/to/workspace/adaptive-frontend}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HERE/runtime.js}"
NODE_PATH="$FE/node_modules" "$FE/node_modules/.bin/esbuild" "$HERE/entry.jsx" --bundle --format=iife \
  --minify --define:process.env.NODE_ENV=\"production\" --loader:.jsx=jsx --outfile="$OUT" --log-level=warning
