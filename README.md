# 产线 INT8 缺陷分类器 · 两层激活量化校准 API

用 **FastAPI + NumPy** 实现的校准服务：为产线部署的**两层线性 INT8 缺陷分类器**
计算两层激活量化尺度，支持“设定首层裁剪阈值 → 逐轮推进（带每轮计算预算与跨轮
首层输出留存上限）→ 全批算齐后发布尺度 → 改阈值立即作废并撤下”的完整流程。

- 交互式文档：启动后访问 <http://localhost:8000/docs>
- 健康检查：<http://localhost:8000/health>
- 内置模型：固定随机种子 `20261205` 的两层线性网络（输入 8 维特征 → 隐层 6 →
  3 类缺陷 `scratch/dent/crack`），内置 **4 条校准样本**，无需任何外部数据或模型文件。

---

## 1. 校准数学（严格按需求）

对每条校准样本 \(x\)：

```
h  = W1 · x + b1                 # 首层浮点输出（单样本单层 = 1 次计算）
c  = clip(h, -T, T)              # T：部署人员设定的首层裁剪阈值
s1 = T / 127                     # 首层尺度（阈值除以 127）
q  = round(c / s1)，并裁剪到 [-127, 127]   # 对称 INT8（不用 -128）
hq = q · s1                      # 反量化结果，作为二层输入
y  = W2 · hq + b2                # 二层浮点输出
s2 = max_i | y_i | / 127         # 二层尺度：全批输出最大绝对值除以 127
```

只有当前阈值下 **4 条样本的二层全部算完**，才发布：

```json
{ "scale_layer1": "T / 127", "scale_layer2": "max|二层全批输出| / 127" }
```

修改阈值会开启新的 epoch：清空跨轮留存、完成集合与二层最大绝对值统计，
并**立即撤下已发布参数**（`GET /calibration/params` 的 `available` 变 `false`、
`params` 变 `null`）。旧阈值的尺度不会再被任何接口返回。

## 2. 逐轮调度与记账

记账单位：**一条样本跑一层 = 1 次计算**（首层前向、二层前向各计 1）。

每个轮次 `POST /calibration/rounds/advance` 在预算 `compute_budget`（每轮计算次数
上限，演示值 6）内执行，轮末跨轮留存的首层**浮点**输出条数不超过
`retain_limit`（演示值 2）。调度分三阶段（确定性，可在回包 `breakdown` 中核对）：

1. **留存 drain**：上一轮留下的首层浮点输出按 FIFO 跑二层；
2. **首层波次**：未跑首层的样本按编号顺序跑首层。计划条数
   `k = min(待首层数, 剩余预算 b, floor((b + R - 既有留存) / 2))`，保证轮末留存 ≤ R；
3. **同轮二层**：本轮新算的首层输出按 FIFO 用剩余预算跑二层；没轮到的首层浮点
   输出进入跨轮留存。

### 2.1 中途收紧上限（两种用法都支持）

已留存若干条首层输出时，可以把 `compute_budget` 与 `retain_limit` **同时调低**：

- **用法 A（先改配置再推进）**：`PUT /calibration/config {"compute_budget":1,"retain_limit":1}`，
  再 `POST /calibration/rounds/advance {}`；
- **用法 B（推进时附带新上限）**：`POST /calibration/rounds/advance
  {"compute_budget":1,"retain_limit":1}`。

两种用法语义一致：新上限在**本轮内**生效，轮次成功后写入配置供后续轮次沿用。若
上一轮留存超过新 `retain_limit`，本轮先按 FIFO 排空（受本轮预算限制），仍超额的
首层输出**直接丢弃**，对应样本回到待重算集合；其首层之后的重新执行如实计入那一轮的
`computations_this_round`（`breakdown.discarded_over_limit` 记录丢弃条数）。已完成样本
与当前阈值下的二层最大绝对值统计**继续有效**，不会因收紧而回退。收紧后可继续推进，
直到四条样本在当前阈值下算齐才发布两层尺度。

例如 N=4、先 `B=4/R=4` 跑一轮（实算 4、留存 4），再同时降到 1：

| 轮次 | 本轮实算 | 首层 | 二层 | 丢弃 | 轮末留存 | 已完成 | 参数 |
|---|---|---|---|---|---|---|---|
| 预热（1/1 之前） | 4 | 4 | 0 | 0 | 4 | 0 | 不可用 |
| 收紧轮 | **1** | 0 | 1（drain s0） | **2**（s2,s3 超额） | **1**（s1） | 1 | 不可用 |
| 之后每轮 | 1 | 0 或 1 | 0 或 1 | 0 | 0 或 1 | 递增 | 4/4 时发布 |

### 2.2 轮次原子性与查询可见性

- `advance` 在会话状态的**私有副本**上计算，成功后才一次性提交（进度、二层统计、
  轮次记录、随请求的新上限一起提交）。任何一步抛错/校验失败都不会留下半轮计算，
  因此不会出现“二层多算了一条但轮次记录里没有这笔计算”。请求里的非法上限在校验阶段
  就被拒绝（422），既不生效也不改状态。
- 推进期间，`GET /calibration/state`、`/params`、`/config` 只能读到**已提交**的结果
  （会话锁保证查询要么在轮次开始前、要么在整套提交之后读取）。
- 未设阈值时推进返回 409，随请求附带的上限同样不写入配置。

题目演示参数（N=4、B=6、R=2）下，**同一阈值的两轮轨迹**为：

| 轮次 | 本轮实算 | 首层 | 二层 | 留存条数 | 已完成样本 | 参数 |
|---|---|---|---|---|---|---|
| 第 1 轮 | **6** | 4（s0–s3） | 2（s0,s1） | **2**（s2,s3 的首层浮点） | [0,1] | 不可取用 |
| 第 2 轮 | **2** | 0 | 2（留存的 s2,s3） | **0** | [0,1,2,3] | **可取用** |

整个 epoch 每条样本恰好跑一次首层、一次二层，总计算次数恒为 \(2N=8\)，
留存的首层浮点输出是阈值无关的原始 `h`，跨轮复用不重复计算。

回包三个必显字段：

- `params_available`：参数能否取用；
- `computations_this_round`：本轮实算次数；
- `retained_count`：当前留存的首层浮点输出条数。

## 3. Docker Compose 启动

```bash
# 在项目根目录（含 docker-compose.yml / Dockerfile）
docker compose up --build
# 或后台运行
docker compose up --build -d
docker compose logs -f calibration-api
```

启动后：

- API：<http://localhost:8000>
- Swagger UI：<http://localhost:8000/docs>
- ReDoc：<http://localhost:8000/redoc>
- 健康检查：容器内 `python -c urllib /health`，compose 已配置 healthcheck；
  端口映射 `8000:8000`。

> 服务状态保存在进程内存中，Compose 启动命令固定 `--workers 1`，不要水平扩多副本。

停止：`docker compose down`。

## 4. 从 /docs 复现题目场景（手工点击步骤）

打开 <http://localhost:8000/docs>，依次：

### 4.1 配置上限

`PUT /calibration/config` → Try it out，body：

```json
{ "compute_budget": 6, "retain_limit": 2 }
```

### 4.2 设定首个阈值并推进第一轮

`PUT /calibration/threshold`，body：`{ "threshold": 6.0 }`。

然后调用 `POST /calibration/rounds/advance`（body 留 `{}` 即可）。
预期回包关键字段：

```json
{
  "round": 1, "epoch": 1, "threshold": 6.0,
  "computations_this_round": 6,
  "l1_computations": 4, "l2_computations": 2,
  "retained_count": 2, "retained_samples": [2, 3],
  "completed_samples": [0, 1],
  "params_available": false
}
```

此时 `GET /calibration/params` 返回 `available: false`。

### 4.3 在两轮之间改阈值（关键观察点）

再次 `PUT /calibration/threshold`，body 改为 `{ "threshold": 12.0 }`：

```json
{ "changed": true, "old_threshold": 6.0, "new_threshold": 12.0,
  "epoch": 2, "params_available": false, "withdrawn": false,
  "message": "……旧二层统计作废……需按新阈值算齐全批 4 条样本……" }
```

- `GET /calibration/state`：完成/留存全部清零，`max_abs_layer2_output = null`；
- `GET /calibration/params`：`available=false, params=null`（旧统计作废）。

### 4.4 按新阈值逐轮推进，观察何时取到新参数

- 第 1 次 `POST /rounds/advance`（新 epoch 第 1 轮）：仍是 `computations_this_round=6`、
  `retained_count=2`、`params_available=false`；
- 第 2 次 `POST /rounds/advance`：`computations_this_round=2`（仅二层，drain 留存）、
  `retained_count=0`、**`params_available=true`** —— 此刻新参数首次可取。

`GET /calibration/params` 得到 T=12 的尺度（实测值见 `REPORT.md`）：

```json
{ "scale_layer1": 0.09448818897637795,
  "scale_layer2": 0.26320922893413223,
  "max_abs_layer2_output": 33.427572074634796 }
```

### 4.5 参数已可取时再改阈值

保持 T=12 已发布状态，再调 `PUT /calibration/threshold`，body `{ "threshold": 9.0 }`：

```json
{ "changed": true, "withdrawn": true, "params_available": false, "epoch": 3 }
```

`GET /calibration/params` 立刻变为 `available=false, params=null`
（已发布参数立即撤下）；`GET /calibration/history` 的事件流里有
`threshold_changed` 且 `params_withdrawn=true`。再推进两轮（6 + 2）后，
T=9 的新尺度发布：`scale_layer1=0.0708661417`、`scale_layer2≈0.2618078815`。

### 4.6 中途把两个上限都降到 1（本次修复的场景）

在同一阈值下先跑一轮 `B=4/R=4`（4 次首层、留存 4 条），然后任选一种入口：

- 用法 A：`PUT /calibration/config`，body `{ "compute_budget": 1, "retain_limit": 1 }`，
  再 `POST /calibration/rounds/advance`（body `{}`）；
- 用法 B：`POST /calibration/rounds/advance`，body
  `{ "compute_budget": 1, "retain_limit": 1 }`。

预期收紧轮回包关键字段（实测两种入口结果一致）：

```json
{
  "computations_this_round": 1, "l1_computations": 0, "l2_computations": 1,
  "retained_count": 1, "retained_samples": [3],
  "completed_samples": [0], "pending_samples": [1, 2],
  "params_available": false,
  "breakdown": {"discarded_over_limit": 2}
}
```

之后每轮实算 ≤ 1、轮末留存 ≤ 1，继续推进到 `params_available=true`（4/4 算齐）。
`GET /calibration/config` 与 `GET /calibration/state` 的 `config` 都回显 `1/1`。
若在收紧轮传入非法值（如 `retain_limit: 0`），返回 422；进度、尺度、轮次记录原样，
`/config` 也不会变成非法值。

### 4.7 辅助观察接口

- `GET /calibration/samples`：4 条内置样本与 8 个特征名；
- `GET /calibration/model`：模型结构（8→6→3、种子、类别名）；
- `GET /calibration/state`：每样本状态、留存的首层浮点向量、运行最大绝对值、最近事件；
- `GET /calibration/history`：每轮回执与阈值变更/发布/撤下审计；
- `POST /calibration/reset`：清空进度（可带 `{"threshold": 4.0}` 同时换阈值；
  带阈值时即使与当前相同也会无条件清空并作废已发布参数）。

## 5. 本地运行（不用 Docker 时）

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
# 或：python3 -m uvicorn app.main:app --app-dir . --host 127.0.0.1 --port 8000
```

自测：

```bash
python3 tests/test_calibration.py     # 163 项离线断言（状态机/数学/不变量/收紧与原子性）
# 先启动服务，再跑 HTTP 端到端：
python3 scripts/selfcheck.py http://127.0.0.1:8000
```

`scripts/selfcheck.py` 会完整跑第 4 节的场景 A–G，并把转录写入
`selfcheck-transcript.txt`、汇总写入 `selfcheck-summary.json`。

## 6. 目录结构

```
.
├── app/
│   ├── __init__.py
│   ├── model.py         # 内置两层线性模型、4 条样本、INT8 量化/尺度数学
│   ├── calibration.py   # 会话状态机、轮次调度、记账、发布/撤下、审计
│   ├── schemas.py       # Pydantic 入参模型（OpenAPI 文档）
│   └── main.py          # FastAPI 路由与异常处理
├── scripts/
│   └── selfcheck.py     # HTTP 端到端场景自测（纯标准库发请求 + NumPy 独立核对）
├── tests/
│   └── test_calibration.py  # 离线单元/属性测试（163 项断言）
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── requirements.txt
├── selfcheck-output.txt     # 最近一次 HTTP 自测完整输出（实测证据）
├── selfcheck-transcript.txt # selfcheck 生成的逐请求转录
├── REPORT.md                # 实现内容 / 实测结果 / 待补事项
└── README.md
```

## 7. 接口一览

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/` | 服务信息与快速开始 |
| GET | `/health` | 健康检查 |
| GET | `/calibration/model` | 内置模型结构 |
| GET | `/calibration/samples` | 4 条校准样本 |
| GET/PUT | `/calibration/config` | 读取/设置 `compute_budget`、`retain_limit` |
| PUT | `/calibration/threshold` | 设定/修改裁剪阈值（改即作废+撤下） |
| POST | `/calibration/rounds/advance` | 推进一轮，返回三项关键回执 |
| GET | `/calibration/state` | 完整状态与留存浮点向量 |
| GET | `/calibration/params` | 取用两层尺度（未算齐 `available=false`） |
| GET | `/calibration/history` | 轮次记录与审计事件 |
| POST | `/calibration/reset` | 重置进度（可顺带换阈值） |

## 8. 设计边界与说明

- 校准状态为**单进程内存态**：重启即回到初始会话（模型与样本由固定种子重建，结果可复现）。
- 阈值只影响首层量化与二层输入；跨轮留存的是**阈值无关的首层浮点输出**，
  因此同一 epoch 内跨轮复用不会引入不一致；阈值变更则整 epoch 重置，避免新旧统计混用。
- 量化采用 `np.rint`（银行家舍入）后裁剪到 `[-127,127]`，与题目规定的对称区间一致；
  尺度用浮点 `T/127` 与 `max|y|/127` 直接给出（部署侧可据此写入量化参数）。
- 计算次数只统计 NumPy 层前向（单样本单层），不统计 API/序列化开销。
