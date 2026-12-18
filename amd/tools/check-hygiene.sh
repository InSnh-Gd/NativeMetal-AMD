#!/usr/bin/env bash
# Garnet-aligned public-repository hygiene and architectural guardrail gate for NativeMetal-AMD (amd/).
set -euo pipefail

TARGET=${1:-$(git rev-parse --show-toplevel)}
SCRIPT_REL="amd/tools/check-hygiene.sh"
MAX_CPP_LINES=3500

echo "=== 1. Local home-directory path scan (amd/) ==="
home_hits=$(git -C "$TARGET" grep -nE '(/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/)' \
  -- 'amd/' 'AGENTS.md' ':!*.patch' ':!amd/tests/*' ":!$SCRIPT_REL" 2>/dev/null \
  | grep -Ev '/Users/Shared/|/Users/runner/|/home/runner/' || true)
if [ -n "$home_hits" ]; then
  printf '%s\n' "$home_hits"
  echo "FAIL: hardcoded personal home-directory path found in tracked amd/ files" >&2
  exit 1
fi
echo "PASS: no personal home-directory paths (0 hits)"

echo "=== 2. RFC 1918 private IPv4 address scan (amd/) ==="
rfc1918_re='(^|[^0-9.])(10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3}|192\.168\.[0-9]{1,3}\.[0-9]{1,3})([^0-9.]|$)'
if git -C "$TARGET" grep -nE "$rfc1918_re" -- 'amd/' 'AGENTS.md' ':!*.patch' ":!$SCRIPT_REL"; then
  echo "FAIL: RFC 1918 private IPv4 literal found in tracked amd/ files" >&2
  exit 1
fi
echo "PASS: no RFC 1918 private IPv4 literals (0 hits)"

echo "=== 3. Hardcoded Homebrew prefix & legacy C64_* scan ==="
if git -C "$TARGET" grep -nE '(/[o]pt/homebrew|C64_[A-Z0-9_]+)' -- 'amd/' ':!*.patch' ":!$SCRIPT_REL"; then
  echo "FAIL: hardcoded Homebrew prefix or legacy C64_* symbol found" >&2
  exit 1
fi
echo "PASS: no hardcoded Homebrew prefixes or legacy C64_* symbols (0 hits)"

echo "=== 4. Zero-SPIR-V / zero-libvtn / zero-libLLVM compiler boundary scan ==="
forbidden_hits=$(git -C "$TARGET" grep -nE '(0x07230203|0x03022307|spirv_to_nir|libvtn|llvm/IR/|libLLVM)' \
  -- 'amd/compiler/' ':!*.md' ":!$SCRIPT_REL" 2>/dev/null \
  | grep -Ev '^[^:]+:[0-9]+:[[:space:]]*(//|/\*|\*)' || true)
if [ -n "$forbidden_hits" ]; then
  printf '%s\n' "$forbidden_hits"
  echo "FAIL: forbidden SPIR-V / libvtn / libLLVM reference found in amd/compiler/" >&2
  exit 1
fi
echo "PASS: amd/compiler/ has zero SPIR-V, libvtn, or libLLVM references"

echo "=== 5. Modular file-size ceiling scan (<= ${MAX_CPP_LINES} lines per amd/compiler/*.cpp) ==="
oversized=0
while IFS= read -r rel; do
  [ -n "$rel" ] && [ -f "$TARGET/$rel" ] || continue
  lines=$(wc -l < "$TARGET/$rel")
  if [ "$lines" -gt "$MAX_CPP_LINES" ]; then
    echo "FAIL: $rel has $lines lines (limit: $MAX_CPP_LINES)" >&2
    oversized=1
  fi
done < <(git -C "$TARGET" ls-files -- 'amd/compiler/*.cpp' 'amd/compiler/**/*.cpp')
if [ "$oversized" -ne 0 ]; then
  exit 1
fi
echo "PASS: every tracked amd/compiler/ .cpp unit is <= ${MAX_CPP_LINES} lines"

echo "=== 6. Shell syntax validation (bash -n) ==="
sh_checked=0
while IFS= read -r rel; do
  [ -n "$rel" ] && [ -f "$TARGET/$rel" ] || continue
  bash -n "$TARGET/$rel"
  sh_checked=$((sh_checked + 1))
done < <(git -C "$TARGET" ls-files -- 'amd/*.sh' 'amd/**/*.sh')
echo "PASS: bash -n clean across $sh_checked tracked shell script(s)"
