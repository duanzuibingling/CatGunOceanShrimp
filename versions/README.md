# 各提交版本的源代码快照

本目录按平台提交版本号归档源代码，便于复验。只放源码/构建说明，**不包含**镜像 tar、数据、权重、token、平台回执或证据日志。

| 版本 | 平台 submission | 模型 | 源码目录 | 说明 |
|---:|---|---|---|---|
| 16 | `f6829a94…` | Qwen3.5-4B | 仓库根目录 `app/` | final2b；本目录 `v16/` 只有指针 |
| 18 | `9e8bb0ce…` | Qwen3.5-4B | `v18/` | B 1200ep raw |
| 19 | `0217e903…` | Qwen3.5-4B | `v19/` | B sqrt 600ep |
| 20 | `ef6e728f…` | Qwen3.8-27B | `v20/` | B sqrt + A logit4 |
| 21 | `cc1af359…` | Qwen3.8-27B | `v21/` | 正式 rare3x-sqrt；C 300 树 |
| 22 | `a987df7b…` | Qwen3.8-27B | `v22/` | H3 A 增强镜像；外部 npz 不在仓库 |
| 23 | `04a2c121…` | Qwen3.5-4B | `v23/` | 同 H3 archive；preflight 失败 |
| 24 | `8f52420f…` | Qwen3.5-4B | `v24/` | ABC DevKit v4 |
| 25 | `82a54d10…` | Qwen3.5-4B | `v25/` | ABC v4r1 |
| 26 | `fe5ac417…` | Qwen3.5-4B | `v26/` | ABC v4r3 |
| 27 | `04b00b8e…` | Qwen3.5-4B | `v27/` | ABC v4r4 |
| 28 | `c3e1b37d…` | Qwen3.5-4B | `v28/` | fusion v21A/v16B/C09；正式版本 |
| 29 | `9b0963b0…` | Qwen3.5-4B | `v29/` | ABC r07（AB 原版 + C 修复） |
| 30 | `8dfcbd4b…` | Qwen3.5-4B | `v30/` | C hostwait S01 |
| 31 | `cc318723…` | Qwen3.8-27B | `v31/` | 与 v28 同源码，27B 版本 |

## 重要边界

- `v21` 是**平台正式版** rare3x-sqrt 的源码，不是本地同名 `work/v21` 的 A logit4 实验臂。
- `v22/v23` 的 `a_external_h3.npz` 是外部数据，未放入仓库；只保留读取它的 `a_external_payload.py` 和 README，避免把数据当源码分发。
- `v25-v27` 的 `offline-source.zip` 已去掉 `context/wheels/` 三个大 wheel，只保留源码、Dockerfile、requirements/lock。
- 各版本对应的镜像 tar 和平台 archive 不在此仓库；tar 路径见 `SOURCES.md`。
- 这是源码归档，不代表平台分数、合规结论或可提交资格。
