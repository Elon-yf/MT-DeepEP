#!/usr/bin/env bash
set -euo pipefail
repo_root=$(git rev-parse --show-toplevel)
archive_dir="$repo_root/contrib/probeep-sijiqing-20261224/goal-inheritance/raw-replay-archive"
archive="$repo_root/goal-inheritance-20261230-v2.tar.zst"
cat "$archive_dir"/goal-inheritance-20261230-v2.tar.zst.part-* > "$archive"
test "$(stat -c %s "$archive")" = 330401573
test "$(sha256sum "$archive" | awk '{print $1}')" = 381964b599c3c93565a673d4fd6f47dbe9ac44846bfebf62711f01ca13cb8582
tar --zstd -xf "$archive" -C "$repo_root"
printf 'restored: %s\n' "$repo_root/goal-inheritance-20261230/sources/04-qwen4-replay"
