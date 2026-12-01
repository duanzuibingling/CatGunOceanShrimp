# ABC r07｜指定 A/B 原版 + C 修复

交付文件：`release/ABC-v21A-v16B-Cfix-r07-linux-amd64.tar`。只提交此 TAR。不是上一次以 acp21 为基底的 ABC-C-r06；输入归档和已有提交件均未覆盖。

| 用途 | 身份 |
|---|---|
| A/B 唯一来源 | `D:\竞赛1\fusion-v21A-v16B-C09-20261130-r06\release\ABC-v21A-v16B-R4C09-linux-amd64.tar`，SHA-256 `39da13a27aeca1279d28379bad98b3e0dd454c5325648b51e9f6abdac9244be5` |
| C 来源 | 已签出 `ABC-C-r06-linux-amd64.tar`，SHA-256 `f2b7a72c9f735f1dd0eac598b8400a9bbe4253798648cfd508b4d15676edb0b5`。只移入 C 需要的七个模块，按独立命名空间重定位导入，不引入 acp21 的 A/B；C CLI 看门狗在 C 路由启用。 |
| 新 TAR | 394,898,432 字节，SHA-256 `8ee70af953537e228d94e7ed45811e4d38760ccbf157baf446f932cd03e3a440` |
| 新镜像 | `abc-local:abbase-cfix-20261130-r07`，ID `sha256:021ff08aad19ae6e8b9a2945e04ef3da33a0b214213390b6e508b3c224061d43` |

**“只换 C”的实现：** 原版所有 A/B worker、数值计算、依赖、预测和选模均来自指定底包。原共享 `contest_submission.py` 按字节另存为同目录下的 `contest_submission_ab.py`；默认模块仅用于分流。训练由 SDK 的 dataset_key 决定；预测优先用 SDK 上下文，没有上下文的回归任务只按挂载 checkpoint 的真实 profile 区分 B/C。没有复制 acp21 的 A worker。原 `/app/harness.py`、模型声明的预测命令和 `contest_harness 1.0.2` 不变。构建上下文只有源码，不包含本地训练样本、回执或权重。

**A/B 实测：** 从最终 TAR 加载后，原底包和新包在相同的官方首轮父件、公开数据和模型票下分别真实训练 A、B；再用同一获选父件分别模拟第 10 轮续训。四组实验产出的 checkpoint 字节、完整验证指标、模型票和最终选件均匹配。A 末轮为 6 epochs（非 acp21 的 12 epochs）。A（1,244 行）、B（1,679 行）完整验证输入上，分别在官方模型及 R10 新候选、显式 SDK 上下文及无上下文下检查，预测与指定底包相同。详情：`evidence/ab-real/comparison.json`、`evidence/ab-predictions.json`。

**C 实测：** 新 TAR 的 8 次真实拟合，0.5 核、4 GiB、60 秒（短路径 55 秒），同一公开 R4 release。在每轮拟合完成、候选冻结后才释放验证。8/8 均按时提交候选，6 次晋升，2 次按规则留父。官方父件首轮 9.969 秒；R4guard → C06 在 37.281 秒发出候选、38.687 秒完成整轮，全量 23,049 行公开 RMSE 48.328833 → 46.505977。截断到 9,000 行拒绝晋升；R10 因真实候选劣于父件留父。38 项既有 C 回归在独立 C 命名空间通过；真实预测入口另在 23,049 行复核父/候 RMSE。原始汇总：`evidence/c-real-summary.json`、`evidence/c-r7-predictions.json`、`evidence/unit.txt`。

这是本地镜像验收，不是完整线上十轮回放。评估使用真实 SDK 和本地模拟的 PROMOTE，不承诺平台预算、网关投票、隐藏分数或平台审核结论。未上传，未改在位件。
