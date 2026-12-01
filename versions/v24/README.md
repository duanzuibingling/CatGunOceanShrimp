# ABC DevKit v4 提交候选 · 构建源

`app/` 为镜像内完整应用源码清单；平台 SDK wheel 与依赖按锁文件安装，不在此源码 ZIP 内分发。此 ZIP 不是镜像上传物。

- 开发者包 SHA-256：`dcbf491a0b05b55ebe6dc79a8e1f00804c6a30654462a794729e75276b3e0aec`
- R4 归档 SHA-256：`70c14c9a693683f9ed714c4f15dcba27834cbd1a01f783c40b090a15139b79bc`
- `app/contest_submission.py` 是线上 SDK 适配器；`app/harness.py` 是未改动的 SDK 启动模板。
- `app/methods/` 中原插件未改。`app/official/` 只含官方起点的基线读取与模型代码；不含 `checkpoint.npz` 或训练数据。
- `wheels/` 应放入 `wheel-hashes.json` 列出的 4 个 wheel 与 `libgomp1_14.2.0-19_amd64.deb`（SHA-256：`72b7a1a33c48f3195efeb044111b34ae684b1e640bb6495c832443b798601cd5`）。竞赛 SDK wheel 从团队已获授权的 SDK 渠道取得；其它 Python wheel 为 PyPI 对应的 Linux x86_64 发布物，Debian 包来自 trixie。
- 基础镜像按 `Dockerfile` 中的 digest 固定；先在本地准备该镜像，再运行下面命令。

```powershell
 docker build --platform linux/amd64 --pull=false --network=none -t abc-teammate:devkit-v4-submit-20261129 .
 docker image save --platform linux/amd64 -o ABC-devkit-v4-harness-20261129.tar abc-teammate:devkit-v4-submit-20261129
```
