# 22镜像实时核验（2026-12-24）

本轮通过四季青受控SSH核验22身份：`mccuseradmin / worker31022 / 10.121.31.22`。

Docker只读检查结果：

- Image ID：`sha256:c7a6ba7357fcfa12b30a3e7b78d17d739d30d3115591bff2d10276e99b208732`
- Docker报告大小：`39779315381` bytes
- RootFS layers：`55`
- Created：`2026-07-17T21:23:05.436825381+08:00`
- RootFS层列表摘要：`ad4dcc5dd1eda7f991ee7127eae684ecb742a28b3b96a848621ae7b9aaeffb07`
- 当前22上存在多个长期运行容器；本轮只读检查，没有停止或重启容器。

结论：固定镜像已在22上存在，Image ID和55层与交接记录一致；不需要重复传输39.96GB归档。本文件和原始终端回执`image22-live-facts.txt`已同步到本地并纳入待提交证据目录。
