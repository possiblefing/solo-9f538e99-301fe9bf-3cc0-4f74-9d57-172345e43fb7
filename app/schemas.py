"""请求/响应数据模型（仅用于 OpenAPI 文档与入参校验）。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ConfigIn(BaseModel):
    compute_budget: int | None = Field(
        default=None,
        ge=1,
        le=1024,
        description="每轮计算次数上限：单条样本跑一层计 1 次。演示场景填 6。",
        examples=[6],
    )
    retain_limit: int | None = Field(
        default=None,
        ge=1,
        le=128,
        description="留到下一轮的首层浮点输出条数上限。演示场景填 2。",
        examples=[2],
    )


class ThresholdIn(BaseModel):
    threshold: float = Field(
        gt=0,
        le=1_000_000,
        description="首层裁剪阈值 T（正数）。首层尺度 scale_layer1 = T / 127。",
        examples=[6.0],
    )


class AdvanceIn(BaseModel):
    compute_budget: int | None = Field(
        default=None,
        ge=1,
        le=1024,
        description=(
            "可选：随本轮推进更新每轮计算次数上限；不传则沿用已提交配置。"
            "该值仅在轮次成功提交后生效；轮次失败（如入参非法、未设阈值）时既不生效，"
            "也不影响进度/尺度/轮次记录。"
        ),
        examples=[1],
    )
    retain_limit: int | None = Field(
        default=None,
        ge=1,
        le=128,
        description=(
            "可选：随本轮推进更新首层输出留存条数上限；不传则沿用已提交配置。"
            "若上一轮留存超过新上限，本轮会先 FIFO 排空/丢弃超额首层输出，"
            "被丢弃样本之后重算并计入实际次数。轮次失败时该值不生效。"
        ),
        examples=[1],
    )


class ResetIn(BaseModel):
    threshold: float | None = Field(
        default=None,
        gt=0,
        le=1_000_000,
        description="可选：重置时同时设定的新阈值；不传则保留当前阈值并清空进度。",
        examples=[12.0],
    )


class ErrorOut(BaseModel):
    error: dict[str, Any] = Field(..., description="错误详情：code / message / status")
