# pruned_sandbox 双架构离线交付

历史交付版本 20261111，应用源码 pruned_sandbox/orange_sandbox，提交 d90c9b6。
本目录于 2026-11-12 整理入库；修改后的工具须重新验证再生成交付包，不能沿用历史包的 PASSED。包含独立 Warning 意图、原生视频带宽自适应、独立 Web viewer，以及正式 sword 检测模型。
镜像自带 Whisper large-v3、Qwen2.5-0.5B-Instruct、sword.pt 和原始 YOLO-World 权重；默认使用 sword.pt 中已训练的文本特征，无需下载 CLIP。

## 选择包

- linux-amd64：x86_64 NVIDIA GPU 服务器；本机 RTX 5090 可进行 CUDA 验证。
- linux-arm64：GB10 / ARM64 NVIDIA GPU 服务器。沿用云端 CUDA 13.0.1、PyTorch 2.10.0+cu130 基础；CTranslate2 4.8.3 CUDA 后端按 Blackwell sm_120/PTX 编译。其他型号 ARM64 GPU 需要核对算力兼容性。不能用于 JetPack 5.1.1 的 Orin Nano/NX。

GPU 主机需满足 CUDA 13 驱动要求，并安装 NVIDIA Container Toolkit、Docker（API >= 1.48）和支持 gpus 的 Docker Compose。
仅镜像导入、服务依赖和模型数据是离线的；核心网、机器狗和浏览器仍需通过现场网络互通。

## 导入和启动

以下均在目标主机执行：

```bash
sha256sum -c pruned-sandbox-20261111-linux-<架构>.tar.gz.sha256
tar -xzf pruned-sandbox-20261111-linux-<架构>.tar.gz
cd pruned-sandbox-20261111-linux-<架构>
./bin/load.sh
cp sandbox.env.example sandbox.env
```

编辑 sandbox.env：VIDEO_PUBLIC_IP 必须是目标机实际网卡上、且狗能访问的地址；管理令牌应与核心网计算服务配置一致。示例中均为空，不携带现役环境地址或令牌。
本包独立部署 ASR/意图/视频服务，不包括核心网、Studio 或机器人控制端；无需把它的版本号改成核心网 0.4.4。

先确认目标主机的 9004、28501、28502 端口空闲，再启动：

```bash
./bin/start.sh
# x86_64 WSL2 使用 ./bin/start.sh --wsl
curl --noproxy '*' -fsS http://127.0.0.1:9004/health
curl --noproxy '*' -fsS http://127.0.0.1:28501/healthz
curl --noproxy '*' -fsS http://127.0.0.1:28502/healthz
```

Compose 使用 host 网络；9005 和 8011 是内部环回服务，也需避免端口冲突。模型已在镜像内，不应再挂载空模型目录覆盖它们。日志存储在命名卷。
启动脚本只用本地镜像，缺失时失败，不下载、不构建。现有同端口实例应按现场管理流程停止后再切换，保留其镜像/配置便于回退。

## 验证及回退

validation/ 中记录本次真实执行的检查。两种架构均需核对源码/模型 SHA256、pip check、关键库导入、意图/视频测试、五个健康端点。
ARM64 经本机 QEMU 验证不等于 GB10 GPU 硬件验收；真实 GPU 推理及完整核心网—狗—眼镜 WebRTC 链路需现场确认。实际验证结果以 validation/results.json 为准。
独立镜像测试不连接机器狗，不发送运动命令。

停止本包的实例可在包目录执行（保留日志卷）：

```bash
export SANDBOX_IMAGE=$(cat images.txt)
export SANDBOX_PLATFORM=$(cat PLATFORM)
docker compose --env-file sandbox.env -f compose.yml down
```

回退时恢复旧实例的原配置和镜像并按原流程启动；不要删除模型或日志卷。

## 构建来源与复现

沿用华为云 free6gc-system/deployments/cluster/package.sh 的交付约定：PLATFORM、VERSION、images.txt、镜像 inspect、逐文件 SHA256SUMS 和显式 docker save --platform。
云端 0.4.4 ARM 发布记录见 reference/；不会修改云端发布包或本机正在运行的容器。

本次是基于固定依赖镜像构建新服务层和模型层，不是重新从 PyPI 解析一套新依赖。MANIFEST.json 记录每种基础镜像 ID、源码提交、模型哈希和最终镜像 ID，validation/requirements-resolved.txt 记录实际安装版本。
sources/pruned_sandbox.tar.gz 保存构建源码；Dockerfile/辅助脚本位于 sources/release-tools/。基础 ARM CUDA 交叉编译资料保存在 reference/，本次构建在本机完成。
重新构建需要对应平台基础镜像，不能把 x86 基础镜像简单改标签变成 ARM。正式包用独立架构标签，避免同名标签互相覆盖。

## 维护者构建入口

这组脚本固定服务于 20261111 发布，不是自动准备依赖/模型的通用发布器。
仓库只保存源码。历史完整发布工作区位于构建机
`/home/huawei/orange/releases/pruned-sandbox/20261111/`，不随 Git 分发。
不要直接在历史目录重跑打包；在新的目录准备以下结构：

```text
RELEASE_ROOT/
  work/context/              # 审核后的干净应用源码快照
    deploy/release/          # 本次实际使用的发布工具
    services/, tests/, requirements.txt, Dockerfile, docker-compose.yml, ...
    models/                 # ASR、Qwen、sword 和 YOLO-World 的独立离线产物
    release-meta/source.json
    release-meta/files.json
  work/test-wheels/          # pytest、pytest-asyncio 及全部传递依赖的离线 wheels
  reference/                # 已审核可交付的基础镜像/云端构建资料；不含凭据
```

`source.json` 至少包含真实的 `repository`、`branch`、`commit`、`version`；不要未经核对写入
`source_matches_running_container=true`。`files.json` 是对象：镜像内绝对路径映射到 SHA256。
例如 `/app/services/intent/classifier.py` 对应 context 中 `services/intent/classifier.py`，
`/models/...` 对应 context 中模型文件；还应覆盖 `/app/requirements.txt`、入口脚本、supervisor 配置等实际复制文件。
上下文应从指定 Git 提交导出，再加入已审核的发布工具与模型；不要复制含 `.git`、现场配置、身份、日志、镜像的整个工作目录。
打包器会归档除 models/release-meta 外的上下文；上下文中的额外文件也会进入交付包，必须先审核。

本地预先加载正确平台的基础镜像（及其完整依赖），确认 ID 与来源记录一致：

- amd64：`pruned-sandbox:20261105-web-preview`
- arm64：`pruned_sandbox:54e0301-arm64-models`

`package.py` 固定记录以上基础标签；构建时使用相同镜像，构建至导出期间不要重指这些标签。
ARM64 在 amd64 构建机执行验证还需已配置 QEMU/binfmt。
验证网络须由维护者预先创建为内部网络，以支持测试互通且禁止外网访问：

```bash
docker network create --internal pruned-release-validation-20261111
# RELEASE_ROOT 必须指向准备好的新工作区，以下以 amd64 为例：
./deploy/release/build-image.sh amd64 "$RELEASE_ROOT/work/context" pruned-sandbox:20261105-web-preview
./deploy/release/validate-image.sh amd64 "$RELEASE_ROOT/work"
python3 deploy/release/package.py --arch amd64 --release-root "$RELEASE_ROOT"
```

构建需 buildx；导出需 `pigz`、Docker API >= 1.48；amd64 验证还需真实 NVIDIA GPU。
不要启用 `python -O` 或 `PYTHONOPTIMIZE`，发布验收依赖断言，脚本会拒绝优化模式。
本地工具回归可运行 `python3 -m unittest discover -s deploy/release/tests -v`，不启动真实容器。

## 不纳入 Git 的产物

`migration/` 的历史镜像和交付目录、`runs/` 的训练输出继续单独保留。
发布包、权重、现场配置和诊断证据不属于本目录的源码提交；获取这些产物后仍需单独核对校验清单。
