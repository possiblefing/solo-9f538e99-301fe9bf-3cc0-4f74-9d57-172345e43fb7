# 完工报告：产线 INT8 缺陷分类器两层激活量化校准 API

日期：2026-12-05　工作目录：`/workspace`　分支：`main`（初始空归档提交之上新增全部工程文件）

## 一、任务要求与交付对照

| 需求 | 交付位置 | 实测结论 |
|---|---|---|
| FastAPI + NumPy 校准 API | `app/main.py`、`app/model.py` | 服务启动正常，`/docs` 200，OpenAPI 3.1 含 11 个路径 |
| 内置两层线性模型 + 校准样本 | `app/model.py`（种子 20261205，8→6→3；内置 4 条样本） | `GET /calibration/model`、`/calibration/samples` 回显正确 |
| 设定首层裁剪阈值、逐轮推进 | `PUT /calibration/threshold` + `POST /calibration/rounds/advance` | 未设阈值推进返回 409；逐轮回执完整 |
| 首层尺度 T/127；裁剪→对称 INT8(-127~127)→反量化作为二层输入 | `app/model.py: quantize_layer1()` | 量化码全程在 [-127,127]；反量化值为尺度整数倍；尺度与独立公式一致 |
| 二层尺度 = 全批输出最大绝对值 / 127 | `app/model.py: layer2_scale()` + 会话运行最大值 | T=12 实测 s2=0.2632092289，与独立重算一致（误差 <1e-10） |
| 改阈值→旧二层统计作废、已发布参数立即撤下 | `CalibrationSession.set_threshold()`（epoch 重置 + `published_params=None` + 审计事件） | 场景 B 实测 `withdrawn=true`，`/params` 立即 `available=false, params=null` |
| 按新阈值算齐全批才能取两层尺度 | `_publish_if_complete_locked()` 完成 4/4 才发布 | 第 1 轮后 `available=false`；新 epoch 第 2 轮（全局第 3 次推进）才 `true` |
| 单样本跑一层计 1 次；每轮计算上限；跨轮首层浮点输出条数上限 | `advance()` 三阶段调度 + `compute_budget`/`retain_limit` | 精确复现 6 次/轮、留存 2 条轨迹；48 组 B×R 组合不变量全过 |
| 回包显示参数能否取用、本轮实算次数、留存条数 | 回执字段 `params_available` / `computations_this_round` / `retained_count` | 49 项 HTTP 断言逐字段核对通过 |
| Docker Compose 启动 | `Dockerfile`、`docker-compose.yml` | compose v2.39.1 `config` 校验通过；**本沙箱无 Docker 守护进程/无 root，未能实际 `up --build`**（见第五节待补） |
| /docs 四样本、6 计算/轮、留 2 条；两轮间改阈值；参数可取后改阈值 | `scripts/selfcheck.py` 完整复刻场景 A/B/C | HTTP 49 项断言全过，转录见 `selfcheck-output.txt` |
| 完工核对改动、自测、写明实现/结果/待补 | 本报告 + `git status` 核对 | 离线 109 项 + HTTP 49 项全绿 |

## 二、实现内容

### 2.1 工程结构

```
app/
  __init__.py        包版本
  model.py           固定种子两层线性模型、4 条校准样本、INT8 量化与两层尺度数学
  calibration.py     线程安全校准会话：配置/阈值/epoch、轮次调度、记账、发布撤下、审计
  schemas.py         Pydantic v2 请求模型与范围校验（生成 /docs 入参文档）
  main.py            FastAPI 路由、中文 OpenAPI 描述、CalibrationError→JSON 异常处理
scripts/
  selfcheck.py       纯 stdlib urllib 的 HTTP 端到端场景自测（内含独立 NumPy 公式核对）
tests/
  test_calibration.py  零依赖离线断言测试（直接驱动会话，109 项断言）
Dockerfile           python:3.11-slim + 固定版本依赖 + healthcheck + 单 worker uvicorn
docker-compose.yml   服务 calibration-api，8000:8000，healthcheck，固定项目名
requirements.txt     实测版本：numpy==2.4.6 / fastapi==0.165.1 / uvicorn[standard]==0.55.0
.dockerignore .gitignore README.md REPORT.md selfcheck-output.txt selfcheck-transcript.txt
```

### 2.2 核心状态机

- **epoch（阈值版本）**：首次 `PUT threshold` 记 `threshold_set`（epoch=1）；之后每次改阈值
  产生 `threshold_changed`，epoch+1，清空 `carry`（跨轮留存的首层浮点向量）、`done`、
  `max_abs_y2`、`epoch_round`，并把 `published_params` 置空（若原本已发布则
  `withdrawn=true` 并写审计）。相同阈值重复提交为 no-op（`changed=false`，状态不变）。
- **轮次调度（确定性三阶段，回包 `breakdown` 可审计）**：
  1. 上轮留存的首层浮点输出按 FIFO 跑二层（每条计 1）；
  2. 未跑首层样本按编号跑首层；计划条数 `k=min(待首层数, 剩余预算 b, floor((b+R)/2))`，
     该式保证轮末未跑二层的首层输出 ≤ `retain_limit`；
  3. 本轮新首层输出按 FIFO 用剩余预算跑二层；余下的首层浮点输出进入跨轮留存。
- **发布闸门**：当前 epoch 下 4 条样本全部 `done` 才计算
  `scale_layer1=T/127`、`scale_layer2=max_abs_y2/127` 并发布；之后再推进返回 0 实算、
  保持可用。`GET /calibration/params` 永远返回信封 `{available, epoch, threshold, params}`，
  未算齐或被撤下时 `params=null`（/docs 中轮询即可观察“何时能取到”）。
- **记账**：每次 NumPy 单样本单层前向 +1；回执同时给 `l1_computations`、`l2_computations`、
  `budget_remaining`、`retained_samples`、`completed_samples`、`pending_samples`。
- **并发**：会话内 `threading.RLock`；Compose 固定单 worker，状态只在进程内存。

### 2.3 题目演示参数下的精确轨迹（N=4, B=6, R=2）

同一阈值一个 epoch 总计算量恒为 8（每样本首层、二层各一次，留存的浮点输出跨轮复用、
不重算）。调度轨迹：

| 推进次序（全局） | epoch/轮 | 阈值 | 实算 | 首层/二层 | 留存 | 完成 | 参数 |
|---|---|---|---|---|---|---|---|
| advance #1 | e1 r1 | 6.0 | **6** | 4 / 2 | **2**（样本 2,3 的首层浮点） | [0,1] | 不可用 |
| 改阈值 | e1→e2 | 6.0→**12.0** | — | — | 清零 | 清零 | 旧统计作废；此前未发布 `withdrawn=false` |
| advance #2 | e2 r1 | 12.0 | **6** | 4 / 2 | **2** [2,3] | [0,1] | 不可用 |
| advance #3 | e2 r2 | 12.0 | **2** | 0 / 2（drain 留存） | **0** | [0,1,2,3] | **✅ 首次可取** |
| 改阈值 | e2→e3 | 12.0→**9.0** | — | — | 清零 | 清零 | **已发布参数立即撤下 `withdrawn=true`** |
| advance #4–5 | e3 r1+r2 | 9.0 | 6 + 2 | 4+2 / 2+2 | 2→0 | 4/4 | 重新发布 T=9 尺度 |
| advance #6 | e3 r3 | 9.0 | 0 | — | 0 | 4/4 | 仍可用（幂等） |

## 三、实测结果（均为本机真实运行输出）

### 3.1 离线测试 `python3 tests/test_calibration.py`

```
断言 109 项，失败 0 项
全部通过 ✅
```

覆盖：题目精确 6/2 轨迹与尺度数值；两轮间改阈值作废/重置/重算；参数已发布后改阈值
立即撤下与重发布；**B=1..12 × R=1..4 共 48 组参数组合**下“每轮实算 ≤ B、轮末留存
≤ R、每 epoch 总实算恒为 8、最终尺度与全批参考一致”的不变量；入参校验（阈值/预算/
留存越界 → CalibrationError 422）；reset 语义；INT8 区间 [-127,127] 与反量化整数倍。

### 3.2 HTTP 端到端 `python3 scripts/selfcheck.py http://127.0.0.1:8000`

对 `uvicorn app.main:app`（最终代码，Python 3.11 + 固定版本依赖）真实发请求：

```
HTTP 自测断言 49 项，失败 0 项
全部通过 ✅   （selfcheck-summary.json: {"checks": 49, "failures": [], "ok": true}）
```

- `GET /docs` 返回 Swagger UI（200，含 swagger 资源）；`/openapi.json` 正常生成
  中文标题与全部请求模型；服务日志无 Traceback / 500。
- 场景 A（两轮间改阈值 6→12）：首轮回执
  `computations_this_round=6, l1=4, l2=2, retained_count=2, retained_samples=[2,3],
  params_available=false`；改阈值回包 `changed=true, epoch=2, withdrawn=false`，
  随后 `/state` 完成/留存/统计全清零、`/params` 为 `available=false, params=null`；
  新阈值两次推进后（6 留存 2 → 2 留存 0）`params_available=true`。
- 场景 B（T=12 已发布后改 T=9）：改阈值回包 `withdrawn=true, params_available=false`，
  `/params` 立即撤下；`/history` 审计含 `threshold_changed + params_withdrawn=true`；
  再经 6+2 两轮拿到 T=9 新参数；算齐后再推进实算 0 且仍可用。
- 场景 C：`POST /reset {"threshold":4.0}` 并重放（advance 请求体携带 6/2 覆盖配置），
  同样 6+2 算齐。
- 校验：阈值 -1 → 422；`compute_budget=0` → 422；`retain_limit=99999` → 422。
- `/calibration/state` 可见 2 条留存的 6 维首层浮点向量（样本 3 实测为
  `[-4.5827, 2.5998, -3.1292, 1.3702, -15.0254, -4.5275]`，绝对最大值 15.0254；
  样本 2 绝对最大值 8.2731）。

### 3.3 实测尺度（API 发布值与脚本内独立公式交叉核对一致）

| 阈值 T | scale_layer1 = T/127 | 全批 max\|y₂\| | scale_layer2 = max/127 |
|---|---|---|---|
| 4.0 | 0.031496062992 | 19.7123163385 | **0.155215089280** |
| 6.0 | 0.047244094488 | 27.2749283667 | **0.214763215486** |
| 9.0 | 0.070866141732 | 33.2496009508 | **0.261807881503** |
| 12.0 | 0.094488188976 | 33.4275720746 | **0.263209228934** |

改阈值后 scale_layer1 随 T 线性变化；scale_layer2 因首层裁剪/量化输入改变而变化
（如 T=9→12 时 s2 由 0.26181 升至 0.26321），证明“改阈值→旧二层统计作废→按新阈值
重算”的链路真实生效。完整逐请求转录见 `selfcheck-output.txt`（175 行）与
`selfcheck-transcript.txt`（172 行）。

### 3.4 Docker Compose 核对

- 沙箱初始无 `docker`/`podman`/`buildah` 等任何容器运行时、无 `/var/run/docker.sock`、
  无 root/sudo；因此无法在本环境真正执行 `docker compose up --build`
  （实测报错：`Cannot connect to the Docker daemon at unix:///var/run/docker.sock`）。
- 作为替代核验：下载官方 Docker Compose v2.39.1 独立二进制，执行
  `docker-compose -f docker-compose.yml config` 成功渲染——服务、build context
  (`/workspace`)、Dockerfile、`8000:8000`、healthcheck、restart、项目名均正确；
  `config -q` 静默校验通过。
- 镜像内依赖与本机实测通过的版本完全一致（requirements 固定为本次安装并验证的
  numpy 2.4.6 / fastapi 0.165.1 / uvicorn 0.55.0，均有 cp311 manylinux wheel）；
  应用已用同一 Python 3.11 与同一依赖栈以 uvicorn 实际运行并通过全部自测。

复现命令（有 Docker 的机器）：

```bash
cd /workspace
docker compose up --build          # 然后浏览器打开 http://localhost:8000/docs
# 容器内跑自测（镜像已 COPY scripts）：
docker compose exec calibration-api python /app/scripts/selfcheck.py http://127.0.0.1:8000
```

本机无 Docker 时：

```bash
pip install -r requirements.txt
python3 tests/test_calibration.py
uvicorn app.main:app --host 0.0.0.0 --port 8000 &
python3 scripts/selfcheck.py http://127.0.0.1:8000
```

## 四、改动核对

- 新增文件：`app/__init__.py`、`app/model.py`、`app/calibration.py`、`app/schemas.py`、
  `app/main.py`、`scripts/selfcheck.py`、`tests/test_calibration.py`、
  `Dockerfile`、`docker-compose.yml`、`.dockerignore`、`.gitignore`、
  `requirements.txt`、`README.md`、`REPORT.md`，以及自测产物
  `selfcheck-output.txt`、`selfcheck-transcript.txt`、`selfcheck-summary.json`。
- `python3 -m compileall app scripts tests` 通过；`git status` 工作区仅新增上述文件，
  未改动初始归档提交；未执行 git commit（按约定仅在用户要求时提交）。
- 测试期间启动的本地 uvicorn 为临时验证进程，验证结束后已停止，端口 8000 已释放。

## 五、待补事项 / 已知限制

1. **Docker 实际构建与 `compose up` 未在本沙箱执行**（环境无容器守护进程且无 root）；
   Compose 语法/配置已用官方 v2.39.1 校验，依赖版本已在原生 Python 3.11 实测。
   建议在有 Docker 的环境执行一次 `docker compose up --build` 并跑容器内 selfcheck 做最终签收。
2. 校准状态为**单进程内存态**，无持久化、无鉴权、无多副本；已通过 Compose 固定
   `--workers 1` 规避状态分裂。若产线需要多人/多实例，应加 Redis/DB 会话与令牌鉴权。
3. 轮次调度采用与题目参数匹配的**确定性留存感知波次策略**（README 第 2 节有公式与
   轨迹）；若后续样本数变化或需要“指定单样本单层”的细粒度驱动，可再加
   `POST /calibration/step` 端点与显式任务队列。
4. 量化舍入使用 `np.rint`（ties-to-even）；若部署推理工具要求 round-half-up/round-half-away，
   需在 `quantize_layer1` 对齐舍入规则后重跑尺度基线。
5. 目前测试为零依赖断言脚本（直接 `python3` 运行）；如需接入 CI，可补 `pytest` 与
   `httpx` TestClient 用例（本机未安装 pytest）。
6. 模型权重为固定种子的演示权重，用于校准流程验证；接入真实缺陷分类器时，只需替换
   `app/model.py` 中 `build_model()` 的权重与 `CALIBRATION_X`（保持两层线性接口即可，
   调度/记账/API 无需改动）。
