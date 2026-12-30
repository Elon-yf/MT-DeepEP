# Qwen4 原始回放 GitHub 归档

这是约2.2GB Qwen4 原始回放的完整压缩归档。由于 GitHub 单个文件不能超过100MB，归档被切成4个分片上传；不是只上传说明文件。

分片按文件名顺序拼接：

```text
goal-inheritance-20261230-v2.tar.zst.part-000  83,886,080 bytes
goal-inheritance-20261230-v2.tar.zst.part-001  83,886,080 bytes
goal-inheritance-20261230-v2.tar.zst.part-002  83,886,080 bytes
goal-inheritance-20261230-v2.tar.zst.part-003  78,743,333 bytes
```

分片总大小为 `330,401,573` 字节。重组归档 SHA256 为：

```text
381964b599c3c93565a673d4fd6f47dbe9ac44846bfebf62711f01ca13cb8582
```

分片 SHA256 见 [`SHA256SUMS.parts`](SHA256SUMS.parts)。

## Clone 后重组

从 clone 根目录执行：

```bash
repo_root=$(git rev-parse --show-toplevel)
archive_dir="$repo_root/contrib/probeep-sijiqing-20261224/goal-inheritance/raw-replay-archive"
archive="$repo_root/goal-inheritance-20261230-v2.tar.zst"
cat "$archive_dir"/goal-inheritance-20261230-v2.tar.zst.part-* > "$archive"
test "$(stat -c %s "$archive")" = 330401573
test "$(sha256sum "$archive" | awk '{print $1}')" = 381964b599c3c93565a673d4fd6f47dbe9ac44846bfebf62711f01ca13cb8582
tar --zstd -xf "$archive" -C "$repo_root"
```

解包后根目录是 `goal-inheritance-20261230/`，Qwen4 原始回放入口是：

```text
goal-inheritance-20261230/sources/04-qwen4-replay/
```

完整解包根目录核对为 `2,285,339,345` 字节、`17,421` 个文件；其中 `sources/04-qwen4-replay/` 原始回放子树为 `2,196,699,819` 字节、`16,152` 个文件，包括完整 `skew` 原件和 `m64-probe-20261222` 诊断数据。

## 四季青22状态

同一归档尚未成功写入 `worker31022 / 10.121.31.22`。22目标目录是：

```text
/data/10.121.37.13/yf-moe/lab/goal-inheritance-20261230/
```

目前该目录只有两个0字节失败残留；GitHub分片是当前可直接取得的完整副本。不要把22上的0字节`.partial`当成归档。
