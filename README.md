# DeepSpeed for Hygon

## 开源声明

本仓库基于官方 DeepSpeed 项目，包含海光（Hygon）维护的定制修改。

- 上游项目：DeepSpeed
- 上游仓库：[deepspeedai/DeepSpeed](https://github.com/deepspeedai/DeepSpeed)
- 上游分支：master
- 上游版本：v0.20.3
- 上游提交：[`9ffa2e8db06b404ff9e4d110656aacb6c6f405b4`](https://github.com/deepspeedai/DeepSpeed/commit/9ffa2e8db06b404ff9e4d110656aacb6c6f405b4)
- 上游 README 原文：[README_ORIGIN.md](README_ORIGIN.md)
- DeepSpeed 主项目许可证：Apache-2.0，完整条款见 [LICENSE](LICENSE)
- 第三方来源和许可证：[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

`README_ORIGIN.md` 保留上游 README 参考副本，供来源对照。
本仓库保留 DeepSpeed 原有的版权声明、许可条款和免责声明；第三方组件适用各自的许可证。

Modified by Hygon Information Technology Co., Ltd.
Copyright (c) 2026 Hygon Information Technology Co., Ltd.

## 修改范围

本仓库的修改包括 HCU/DTK 平台适配、构建和依赖配置、算子与内核适配，
以及 DeepSpeed 加速器、通信、ZeRO、推理、编译和相关测试的适配调整。
这些内容包含 Hygon 新增、上游移植和第三方集成，具体贡献见 THIRD_PARTY_NOTICES.md，
不表示上述第三方项目或全部实现由 Hygon 原创。

## 版本与配套

当前 master 是开发源码，版本号不代表已经发布的 HCU 安装包或已验证的软硬件配套。
安装包的 Python、DTK、驱动和硬件配套以对应发行说明为准。

HCU 环境和相关资料可在[开发者平台](https://developer.sourcefind.cn/)查询。
相关公开项目见 [HYGON-AI/Deepspeed-das](https://github.com/HYGON-AI/Deepspeed-das)。

## 安装和源码构建

使用已发布 wheel 时，选择与发行说明及 Python 环境匹配的文件：

```bash
python -m pip install /path/to/deepspeed-<version>-<python>-<platform>.whl
```

源码构建的环境要求和选项见 [docs/build.md](docs/build.md)、
[CONTRIBUTING.md](CONTRIBUTING.md) 及仓库当前构建配置。

HCU 构建使用已安装的 DTK：加载 DTK 环境（例如 `source /opt/dtk/env.sh`），
按 [docs/build.md](docs/build.md) 安装依赖，并使用相应的 `DS_BUILD_*`
开关通过 `setup.py` 或 `pip wheel` 构建。外置运行库和可选依赖的来源见第三方清单，
不能据本说明推断开发版本已完成构建、功能或性能验证。

安装完成后可检查版本：

```bash
python -c "import deepspeed; print(deepspeed.__version__)"
```

## 相关链接

- [DeepSpeed 官方文档](https://www.deepspeed.ai/)
- [DeepSpeed 上游 master](https://github.com/deepspeedai/DeepSpeed/tree/master)
- [Hygon 开发者平台](https://developer.sourcefind.cn/)
- [光源社区](https://sourcefind.cn/)

## HCU build and wheel entry points

After preparing the Python/compiler environment and installing DTK, build the
package from source using the steps in [docs/build.md](docs/build.md). For HCU,
load the installed DTK environment (for example, `source /opt/dtk/env.sh`), install
the requirements, and run `setup.py` with the desired `DS_BUILD_*` options.
Python packages such as PyTorch and other dependencies must match the release
notes for the target DTK version.

DTK runtime libraries remain external; load the installed DTK environment when
running the wheel. Third-party runtime libraries and optional dependencies
follow the published HCU distribution policy. Their versions and redistribution
materials must match the delivered packages.
