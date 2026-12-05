"""FastAPI 校准 API 入口。

启动（本地）：
    uvicorn app.main:app --host 0.0.0.0 --port 8000
启动（Docker Compose）：
    docker compose up --build

交互式文档：http://localhost:8000/docs
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse

from .calibration import SESSION, CalibrationError
from .schemas import AdvanceIn, ConfigIn, ResetIn, ThresholdIn

API_TITLE = "产线 INT8 缺陷分类器 · 两层激活量化校准 API"
API_VERSION = "1.0.0"

app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=(
        "为产线部署的两层线性 INT8 缺陷分类器校准激活量化尺度。\n\n"
        "**校准流程**\n"
        "1. `PUT /calibration/threshold` 设定首层裁剪阈值 T（首层尺度 = T/127）。\n"
        "2. `PUT /calibration/config` 设定每轮计算次数上限（单样本跑一层计 1 次）"
        "与跨轮首层浮点输出留存条数上限。\n"
        "3. 反复 `POST /calibration/rounds/advance` 逐轮推进；回包查看 "
        "`params_available`（参数能否取用）、`computations_this_round`（本轮实算次数）、"
        "`retained_count`（留存条数）。\n"
        "4. 当前阈值下四条内置样本全部算完后，`GET /calibration/params` 可取两层尺度："
        "`scale_layer1 = T/127`，`scale_layer2 = max|二层全批输出|/127`。\n"
        "5. 改阈值会立即作废旧二层统计并撤下已发布参数，必须按新阈值算齐全批才能再次取用。\n\n"
        "**推荐演示参数**：4 条内置样本、每轮 6 次计算、最多留存 2 条首层输出；"
        "首轮轨迹为 4 次首层 + 2 次二层（实算 6、留存 2），次轮 2 次二层即算齐。"
    ),
)


@app.exception_handler(CalibrationError)
async def calibration_error_handler(_request: Request, exc: CalibrationError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"status": exc.status_code, "code": exc.code, "message": exc.message}},
    )


@app.get("/", tags=["meta"], summary="服务入口与导航")
def root() -> dict:
    return {
        "service": "defect-int8-activation-calibration",
        "version": API_VERSION,
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/health",
        "quick_start": [
            "PUT /calibration/config  {\"compute_budget\": 6, \"retain_limit\": 2}",
            "PUT /calibration/threshold  {\"threshold\": 6.0}",
            "POST /calibration/rounds/advance  (重复调用直到 params_available=true)",
            "GET /calibration/params",
        ],
    }


@app.get("/health", tags=["meta"], summary="健康检查（供 Docker healthcheck）")
def health() -> dict:
    return {
        "status": "ok",
        "service": "defect-int8-activation-calibration",
        "version": API_VERSION,
        "sample_count": SESSION.n_samples,
        "threshold_set": SESSION.threshold is not None,
        "params_available": SESSION.published_params is not None,
    }


@app.get("/calibration/model", tags=["calibration"], summary="查看内置两层线性模型结构")
def get_model() -> dict:
    snap = SESSION.state_snapshot()["model"]
    return snap


@app.get("/calibration/samples", tags=["calibration"], summary="查看内置的四条校准样本")
def get_samples() -> dict:
    return SESSION.samples_payload()


@app.get("/calibration/config", tags=["calibration"], summary="读取轮次计算/留存上限配置")
def get_config() -> dict:
    return SESSION.config_dict()


@app.put("/calibration/config", tags=["calibration"], summary="设置每轮计算次数上限与首层输出留存上限")
def put_config(body: ConfigIn) -> dict:
    return SESSION.update_config(body.compute_budget, body.retain_limit)


@app.put("/calibration/threshold", tags=["calibration"], summary="设定/修改首层裁剪阈值（改阈值即作废并撤下参数）")
def put_threshold(body: ThresholdIn) -> dict:
    return SESSION.set_threshold(body.threshold)


@app.post("/calibration/rounds/advance", tags=["calibration"], summary="推进一轮校准（按预算与留存上限调度）")
def advance_round(body: AdvanceIn | None = None) -> dict:
    if body is None:
        return SESSION.advance()
    return SESSION.advance(body.compute_budget, body.retain_limit)


@app.get("/calibration/state", tags=["calibration"], summary="查看完整校准状态（进度/留存/统计/事件）")
def get_state() -> dict:
    return SESSION.state_snapshot()


@app.get("/calibration/params", tags=["calibration"], summary="取用两层量化尺度（未算齐时 available=false）")
def get_params() -> dict:
    return SESSION.params_envelope()


@app.get("/calibration/history", tags=["calibration"], summary="查看轮次回执与阈值变更/发布/撤下审计事件")
def get_history() -> dict:
    return SESSION.history_payload()


@app.post("/calibration/reset", tags=["calibration"], summary="重置校准进度（可顺带设定新阈值）")
def post_reset(body: ResetIn | None = None) -> dict:
    if body is None:
        return SESSION.reset()
    return SESSION.reset(body.threshold)


@app.get("/docs-redirect", include_in_schema=False)
def docs_redirect() -> RedirectResponse:
    return RedirectResponse(url="/docs")
