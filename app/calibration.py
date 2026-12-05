"""校准会话：阈值版本（epoch）、逐轮计算预算、首层浮点输出留存与参数发布状态。

核心记账约定（与需求一一对应）：

* 「单样本跑一层计一次」：对一条校准样本执行一次首层前向或一次二层前向，
  ``computations`` 加 1。
* 每轮有计算次数上限 ``compute_budget``：一轮内最多执行这么多次层前向。
* 跨轮留存的首层**浮点**输出（阈值无关的 ``h = X W1^T + b1``）条数受
  ``retain_limit`` 约束；下一轮先对留存输出跑二层。
* 改首层阈值 -> 新建 epoch：清空留存、完成集合与二层统计，撤回已发布参数。
* 只有当前阈值下四条样本的二层全部算完，才发布 ``scale_layer1=T/127`` 与
  ``scale_layer2=max|y|/127``。

轮次调度策略（确定性，便于 /docs 手工复现与自测断言）：

每轮按三个阶段执行，共享本轮预算 B：

1. **留存 drain**：把上一轮留下的首层浮点输出按 FIFO 跑二层（每条计 1 次），
   完成的样本移出留存、并入全批最大绝对值统计。
2. **首层波次**：对尚未跑首层的样本按编号顺序执行首层（每条计 1 次）。
   本轮计划的首层条数 k 是“留存感知”的：设阶段 1 后剩余预算 b，
   则取 ``k = min(待首层数, b, floor((b + R) / 2))``，R 为留存上限。
   该式保证：首层波次后用剩余预算跑二层，轮末仍未跑二层的首层输出
   （即留到下轮的条数）不超过 R。
3. **同轮二层**：对本轮新算的首层输出按 FIFO 用剩余预算跑二层；
   未及跑二层的首层浮点输出进入跨轮留存（条数 <= R）。

题目演示参数 N=4、B=6、R=2 下，单阈值的两轮轨迹恰为：

* 第 1 轮：4 次首层 + 2 次二层 = 6 次实算；s0/s1 完成，s2/s3 的首层浮点
  输出留存（``retained_count=2``）；参数不可取用。
* 第 2 轮：对留存的 s2/s3 跑 2 次二层 = 2 次实算；全批完成，
  ``retained_count=0``，两层尺度发布、参数可取用。
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .model import INT8_MAX, INT8_MIN, CALIBRATION_X, TwoLayerLinearModel, build_model, quantize_layer1

DEFAULT_COMPUTE_BUDGET = 6
DEFAULT_RETAIN_LIMIT = 2
MAX_BUDGET = 1024
MAX_RETAIN = 128


class CalibrationError(Exception):
    """带 HTTP 状态码的校准业务错误。"""

    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def validate_budget(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CalibrationError(422, "invalid_budget", "每轮计算次数上限必须是整数")
    if not (1 <= value <= MAX_BUDGET):
        raise CalibrationError(422, "invalid_budget", f"每轮计算次数上限需在 1..{MAX_BUDGET} 之间")
    return value


def validate_retain(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CalibrationError(422, "invalid_retain", "首层输出留存条数上限必须是整数")
    if not (1 <= value <= MAX_RETAIN):
        raise CalibrationError(422, "invalid_retain", f"留存条数上限需在 1..{MAX_RETAIN} 之间")
    return value


def validate_threshold(value: float) -> float:
    try:
        t = float(value)
    except (TypeError, ValueError):
        raise CalibrationError(422, "invalid_threshold", "裁剪阈值必须是数值")
    if not np.isfinite(t) or t <= 0 or t > 1e6:
        raise CalibrationError(422, "invalid_threshold", "裁剪阈值必须是 0 < T <= 1000000 的有限数值")
    return t


@dataclass
class RoundRecord:
    """一轮推进的审计记录（可 JSON 序列化）。"""

    round: int
    global_round: int
    epoch: int
    timestamp: str
    threshold: float | None
    compute_budget: int
    retain_limit: int
    computations_this_round: int
    l1_computations: int
    l2_computations: int
    budget_remaining: int
    retained_count: int
    retained_samples: list[int]
    completed_count: int
    completed_samples: list[int]
    pending_samples: list[int]
    params_available: bool
    max_abs_layer2: float | None
    breakdown: dict[str, Any] = field(default_factory=dict)
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class CalibrationSession:
    """单进程内存中的校准会话（FastAPI 单 worker 使用，线程安全）。"""

    def __init__(self, model: TwoLayerLinearModel | None = None, x: np.ndarray | None = None):
        self.model: TwoLayerLinearModel = model or build_model()
        self.x: np.ndarray = CALIBRATION_X if x is None else np.asarray(x, dtype=np.float64)
        self.n_samples = int(self.x.shape[0])

        self.lock = threading.RLock()

        # 部署配置（可通过 /calibration/config 修改，对后续轮次生效）
        self.compute_budget: int = DEFAULT_COMPUTE_BUDGET
        self.retain_limit: int = DEFAULT_RETAIN_LIMIT

        # 阈值版本状态
        self.threshold: float | None = None
        self.epoch: int = 0  # 首次设定阈值后变为 1；每次改阈值/重置 +1

        # 当前 epoch 的进度
        self.carry: "OrderedDict[int, np.ndarray]" = OrderedDict()  # 跨轮留存的首层浮点输出
        self.done: set[int] = set()  # 二层已完成的样本
        self.max_abs_y2: float | None = None  # 当前 epoch 全批二层输出最大绝对值的运行值
        self.published_params: dict[str, Any] | None = None  # 已发布的两层尺度

        # 轮次与审计
        self.epoch_round: int = 0
        self.global_round_seq: int = 0
        self.history: list[RoundRecord] = []
        self.events: list[dict[str, Any]] = []

        self._event(
            "session_created",
            message="校准会话已创建，内置两层线性模型与 %d 条校准样本" % self.n_samples,
            model_seed=self.model.seed,
        )

    # ------------------------------------------------------------------ utils
    def _event(self, kind: str, **payload: Any) -> dict[str, Any]:
        evt = {"seq": len(self.events) + 1, "time": _now_iso(), "kind": kind, **payload}
        self.events.append(evt)
        if len(self.events) > 200:
            self.events.pop(0)
        return evt

    def config_dict(self) -> dict[str, Any]:
        return {
            "compute_budget": self.compute_budget,
            "retain_limit": self.retain_limit,
            "ranges": {"compute_budget": [1, MAX_BUDGET], "retain_limit": [1, MAX_RETAIN]},
        }

    # ------------------------------------------------------------- config API
    def update_config(self, compute_budget: int | None = None, retain_limit: int | None = None) -> dict[str, Any]:
        with self.lock:
            if compute_budget is not None:
                self.compute_budget = validate_budget(compute_budget)
            if retain_limit is not None:
                self.retain_limit = validate_retain(retain_limit)
            self._event(
                "config_updated",
                compute_budget=self.compute_budget,
                retain_limit=self.retain_limit,
                message="每轮计算上限/留存条数上限已更新，对后续轮次生效（不影响已算结果）",
            )
            return self.config_dict()

    # ---------------------------------------------------------- threshold API
    def set_threshold(self, threshold: float) -> dict[str, Any]:
        t = validate_threshold(threshold)
        with self.lock:
            old_t = self.threshold
            if old_t is not None and float(old_t) == t:
                return {
                    "changed": False,
                    "threshold": t,
                    "epoch": self.epoch,
                    "params_available": self.published_params is not None,
                    "withdrawn": False,
                    "message": "新阈值与当前阈值相同，校准进度与已发布参数保持不变",
                    "config": self.config_dict(),
                }

            withdrawn_params = self.published_params is not None
            old_epoch = self.epoch
            first_set = old_t is None
            self.threshold = t
            self.epoch = 1 if first_set else old_epoch + 1
            self._reset_progress_locked()
            self.published_params = None

            if first_set:
                msg = (
                    "首层裁剪阈值已设定为 %s：首层尺度 scale_layer1 = %s/127 = %.10g；"
                    "请逐轮推进，按该阈值算齐全批 %d 条样本后即可取用两层尺度"
                    % (t, t, t / INT8_MAX, self.n_samples)
                )
                evt = self._event("threshold_set", threshold=t, epoch=self.epoch, message=msg)
            elif withdrawn_params:
                msg = (
                    "首层裁剪阈值由 %s 改为 %s：旧二层统计随即作废，已发布参数已立即撤下；"
                    "需按新阈值算齐全批 %d 条样本才能重新取用两层尺度"
                    % (old_t, t, self.n_samples)
                )
                evt = self._event(
                    "threshold_changed",
                    old_threshold=old_t,
                    new_threshold=t,
                    old_epoch=old_epoch,
                    new_epoch=self.epoch,
                    params_withdrawn=True,
                    message=msg,
                )
            else:
                msg = (
                    "首层裁剪阈值由 %s 改为 %s：旧二层统计已作废（此前参数尚未发布），"
                    "校准进度已清空；需按新阈值算齐全批 %d 条样本才能取用两层尺度"
                    % (old_t, t, self.n_samples)
                )
                evt = self._event(
                    "threshold_changed",
                    old_threshold=old_t,
                    new_threshold=t,
                    old_epoch=old_epoch,
                    new_epoch=self.epoch,
                    params_withdrawn=False,
                    message=msg,
                )
            return {
                "changed": True,
                "threshold": t,
                "old_threshold": old_t,
                "epoch": self.epoch,
                "old_epoch": old_epoch,
                "params_available": False,
                "withdrawn": withdrawn_params,
                "event": evt,
                "message": evt["message"],
                "config": self.config_dict(),
            }

    def reset(self, threshold: float | None = None) -> dict[str, Any]:
        """重置当前校准进度。可顺带设定新阈值（语义：无条件清空进度）。

        注意：``reset`` 的名称与语义要求“重置”，因此即使传入的阈值与当前相同，
        也照常清空进度并作废已发布参数（不同于 ``set_threshold`` 的同值 no-op）。
        """
        with self.lock:
            withdrawn = self.published_params is not None
            if threshold is not None:
                t = validate_threshold(threshold)
                old_epoch = self.epoch
                first_set = self.threshold is None
                self.threshold = t
                self.epoch = 1 if first_set else old_epoch + 1
                self._reset_progress_locked()
                self.published_params = None
                evt = self._event(
                    "calibration_reset",
                    old_epoch=old_epoch,
                    new_epoch=self.epoch,
                    threshold=t,
                    params_withdrawn=withdrawn,
                    message="校准进度已重置并设定阈值 %s（旧统计与已发布参数已清除）" % t,
                )
                return {
                    "reset": True,
                    "changed": True,
                    "epoch": self.epoch,
                    "threshold": t,
                    "params_available": False,
                    "withdrawn": withdrawn,
                    "event": evt,
                    "message": evt["message"],
                    "config": self.config_dict(),
                }

            old_epoch = self.epoch
            self.epoch += 1
            self._reset_progress_locked()
            self.published_params = None
            evt = self._event(
                "calibration_reset",
                old_epoch=old_epoch,
                new_epoch=self.epoch,
                threshold=self.threshold,
                params_withdrawn=withdrawn,
                message="校准进度已重置（阈值保留），旧统计与已发布参数已清除",
            )
            return {
                "reset": True,
                "epoch": self.epoch,
                "threshold": self.threshold,
                "params_available": False,
                "withdrawn": withdrawn,
                "event": evt,
                "message": evt["message"],
                "config": self.config_dict(),
            }

    def _reset_progress_locked(self) -> None:
        self.carry.clear()
        self.done.clear()
        self.max_abs_y2 = None
        self.epoch_round = 0

    # ------------------------------------------------------------- params API
    def params_envelope(self) -> dict[str, Any]:
        with self.lock:
            return {
                "available": self.published_params is not None,
                "epoch": self.epoch,
                "threshold": self.threshold,
                "params": self.published_params,
                "message": (
                    "当前阈值下全批已算完，两层尺度可取用"
                    if self.published_params is not None
                    else "参数暂不可取用：需在当前阈值下算齐全批 %d 条样本（改阈值会清空进度并撤下已发布参数）"
                    % self.n_samples
                ),
            }

    # ------------------------------------------------------------ state API
    def state_snapshot(self) -> dict[str, Any]:
        with self.lock:
            retained_detail = []
            for i, h in self.carry.items():
                retained_detail.append(
                    {
                        "sample_id": i,
                        "layer1_float": [round(float(v), 10) for v in np.asarray(h).tolist()],
                        "layer1_abs_max": float(np.abs(h).max()),
                    }
                )
            completed = sorted(self.done)
            retained_ids = list(self.carry.keys())
            pending = [i for i in range(self.n_samples) if i not in self.done and i not in self.carry]
            last = self.history[-1].to_dict() if self.history else None
            return {
                "service": "defect-int8-activation-calibration",
                "model": {
                    "type": "two_layer_linear",
                    "seed": self.model.seed,
                    "input_dim": self.model.input_dim,
                    "hidden_dim": self.model.hidden_dim,
                    "output_dim": self.model.output_dim,
                    "feature_names": list(self.model.feature_names),
                    "class_names": list(self.model.class_names),
                },
                "sample_count": self.n_samples,
                "threshold": self.threshold,
                "epoch": self.epoch,
                "config": self.config_dict(),
                "progress": {
                    "completed_samples": completed,
                    "retained_samples": retained_ids,
                    "pending_samples": pending,
                    "completed_count": len(completed),
                    "retained_count": len(retained_ids),
                    "pending_count": len(pending),
                },
                "retained_layer1_float": retained_detail,
                "max_abs_layer2_output": self.max_abs_y2,
                "params_available": self.published_params is not None,
                "params": self.published_params,
                "last_round": last,
                "recent_events": list(reversed(self.events[-10:])),
            }

    def samples_payload(self) -> dict[str, Any]:
        return {
            "sample_count": self.n_samples,
            "feature_names": list(self.model.feature_names),
            "samples": [
                {"sample_id": i, "features": [float(v) for v in row]}
                for i, row in enumerate(self.x)
            ],
        }

    def history_payload(self) -> dict[str, Any]:
        with self.lock:
            return {
                "round_count": len(self.history),
                "rounds": [r.to_dict() for r in self.history],
                "events": list(reversed(self.events)),
            }

    # ------------------------------------------------------------- round run
    def advance(
        self,
        compute_budget: int | None = None,
        retain_limit: int | None = None,
    ) -> dict[str, Any]:
        """推进一轮校准，返回轮次回执（含三项必显字段）。

        事务语义：本轮在 ``carry``/``done``/``max_abs_y2`` 的**私有副本**上执行，
        全部成功后才一次性提交（进度、尺度、轮次记录、以及随请求附带的新上限）。
        任何失败都不会留下半轮计算：不会出现“二层多算了一条但轮次记录里没有”。

        收紧上限：若上一轮留存条数超过本轮新 ``retain_limit``，先在本轮预算内
        FIFO 排空留存，仍超额的部分直接丢弃（对应样本回到待首层集合，之后重算
        并如实计入那一轮实算次数）；规划式同时计入既有留存，保证轮末留存 ≤ 上限。
        """
        with self.lock:
            if self.threshold is None:
                raise CalibrationError(
                    409,
                    "threshold_not_set",
                    "尚未设定首层裁剪阈值：请先调用 PUT /calibration/threshold 设定 T，再逐轮推进",
                )
            # 先校验、后变更：非法入参不会写入任何配置/状态。
            new_budget = None if compute_budget is None else validate_budget(compute_budget)
            new_retain = None if retain_limit is None else validate_retain(retain_limit)
            B = self.compute_budget if new_budget is None else new_budget
            R = self.retain_limit if new_retain is None else new_retain
            T = self.threshold

            # 已发布：本轮不再重复计算，只回执当前可取用状态。
            if self.published_params is not None:
                next_epoch_round = self.epoch_round + 1
                next_global_round = self.global_round_seq + 1
                rec = RoundRecord(
                    round=next_epoch_round,
                    global_round=next_global_round,
                    epoch=self.epoch,
                    timestamp=_now_iso(),
                    threshold=T,
                    compute_budget=B,
                    retain_limit=R,
                    computations_this_round=0,
                    l1_computations=0,
                    l2_computations=0,
                    budget_remaining=B,
                    retained_count=len(self.carry),
                    retained_samples=list(self.carry.keys()),
                    completed_count=len(self.done),
                    completed_samples=sorted(self.done),
                    pending_samples=[],
                    params_available=True,
                    max_abs_layer2=self.max_abs_y2,
                    breakdown={"reason": "batch_already_complete"},
                    message="当前阈值下全批已算完，两层参数已可取用；若改阈值，旧参数会立即撤下并需重新校准",
                )
                self._commit_config_locked(new_budget, new_retain)
                self.epoch_round = next_epoch_round
                self.global_round_seq = next_global_round
                self.history.append(rec)
                if len(self.history) > 200:
                    self.history.pop(0)
                return self._round_response(rec)

            # ---- 以下全部在私有副本上执行，异常时 self 不受影响 ----
            carry: "OrderedDict[int, np.ndarray]" = OrderedDict(self.carry)
            done: set[int] = set(self.done)
            max_abs_y2 = self.max_abs_y2
            used = 0
            l1_runs = 0
            l2_runs = 0
            phase_a_drained = 0
            phase_b_acquired = 0
            phase_c_fresh_l2 = 0
            planner_k = 0
            discarded = 0

            def run_layer2(sample_id: int, h_float: np.ndarray) -> None:
                nonlocal max_abs_y2
                h_dequant, _s1, _q = quantize_layer1(h_float, T)
                y = self.model.layer2_float(h_dequant)  # 单样本二层 = 1 次计算
                sample_max = float(np.abs(y).max())
                max_abs_y2 = sample_max if max_abs_y2 is None else max(max_abs_y2, sample_max)
                done.add(sample_id)

            # 阶段 1：留存的首层浮点输出优先跑二层（FIFO，受本轮预算约束）
            for sid in list(carry.keys()):
                if used >= B:
                    break
                run_layer2(sid, carry.pop(sid))
                used += 1
                l2_runs += 1
                phase_a_drained += 1

            # 收紧留存上限：预算内排空后仍超额的首层输出直接丢弃，
            # 对应样本回到待首层集合（之后重算，计入实际计算次数）。
            while len(carry) > R:
                carry.popitem(last=False)
                discarded += 1

            # 阶段 2+3：新样本的首层波次与同轮二层
            pending = [i for i in range(self.n_samples) if i not in done and i not in carry]
            if used < B and pending:
                b_rem = B - used
                # 留存感知的首层条数上限：同时计入阶段 1 后仍留存的条数，
                # 保证“既有留存 + 本轮新增留存” <= R。
                k_max = min(len(pending), b_rem, (b_rem + R - len(carry)) // 2)
                k_max = max(0, k_max)
                planner_k = k_max
                fresh: "OrderedDict[int, np.ndarray]" = OrderedDict()
                for sid in pending[:k_max]:
                    h = self.model.layer1_float(self.x[sid])  # 单样本单层 = 1 次计算
                    fresh[sid] = h
                    used += 1
                    l1_runs += 1
                    phase_b_acquired += 1

                b_after_l1 = B - used
                l2_now = min(len(fresh), b_after_l1)
                fresh_items = list(fresh.items())
                for sid, h in fresh_items[:l2_now]:
                    run_layer2(sid, h)
                    used += 1
                    l2_runs += 1
                    phase_c_fresh_l2 += 1

                # 未及二层的首层浮点输出留到下轮（规划保证条数 <= R）
                for sid, h in fresh_items[l2_now:]:
                    carry[sid] = h

            if len(carry) > R:  # 规划不变量兜底：宁可丢弃也不留半轮 500
                while len(carry) > R:
                    carry.popitem(last=False)
                    discarded += 1
            if used > B:  # 记账自检
                raise CalibrationError(500, "budget_violation", "调度器内部错误：本轮实算超过预算")

            published_now = len(done) == self.n_samples
            new_params = self._make_params_locked(done if published_now else None, max_abs_y2, T) if published_now else None

            next_epoch_round = self.epoch_round + 1
            next_global_round = self.global_round_seq + 1
            retained_ids = list(carry.keys())
            completed_ids = sorted(done)
            pending_ids = [i for i in range(self.n_samples) if i not in done and i not in carry]

            if published_now:
                msg = (
                    "本轮实算 %d 次（首层 %d、二层 %d）；全批 %d 条样本已按阈值 %s 算齐，"
                    "两层尺度已发布，参数现在可取用"
                    % (used, l1_runs, l2_runs, self.n_samples, T)
                )
            elif retained_ids:
                msg = (
                    "本轮实算 %d 次（首层 %d、二层 %d）；%d 条首层浮点输出留存至下轮（上限 %d），"
                    "已完成 %d/%d 条，参数暂不可取用"
                    % (used, l1_runs, l2_runs, len(retained_ids), R, len(completed_ids), self.n_samples)
                )
            else:
                msg = (
                    "本轮实算 %d 次（首层 %d、二层 %d）；已完成 %d/%d 条，无跨轮留存，"
                    "参数暂不可取用"
                    % (used, l1_runs, l2_runs, len(completed_ids), self.n_samples)
                )
            if discarded:
                msg += "；因留存上限收紧，丢弃了 %d 条超额首层输出，相关样本将重算" % discarded

            rec = RoundRecord(
                round=next_epoch_round,
                global_round=next_global_round,
                epoch=self.epoch,
                timestamp=_now_iso(),
                threshold=T,
                compute_budget=B,
                retain_limit=R,
                computations_this_round=used,
                l1_computations=l1_runs,
                l2_computations=l2_runs,
                budget_remaining=B - used,
                retained_count=len(retained_ids),
                retained_samples=retained_ids,
                completed_count=len(completed_ids),
                completed_samples=completed_ids,
                pending_samples=pending_ids,
                params_available=published_now,
                max_abs_layer2=max_abs_y2,
                breakdown={
                    "phase_a_drained_carried_l2": phase_a_drained,
                    "phase_b_layer1_acquired": phase_b_acquired,
                    "phase_c_same_round_layer2": phase_c_fresh_l2,
                    "planned_layer1_count": planner_k,
                    "discarded_over_limit": discarded,
                    "retention_cap": R,
                    "compute_budget": B,
                },
                message=msg,
            )

            # ---- 一次性提交：只有走到这里才改变会话可见状态 ----
            self.carry = carry
            self.done = done
            self.max_abs_y2 = max_abs_y2
            self._commit_config_locked(new_budget, new_retain)
            self.epoch_round = next_epoch_round
            self.global_round_seq = next_global_round
            self.published_params = new_params
            self.history.append(rec)
            if len(self.history) > 200:
                self.history.pop(0)
            if published_now:
                self._record_publish_event_locked()
            return self._round_response(rec)

    def _commit_config_locked(self, new_budget: int | None, new_retain: int | None) -> None:
        """提交随推进请求附带的上限（仅在轮次成功时调用）。"""
        if new_budget is None and new_retain is None:
            return
        if new_budget is not None:
            self.compute_budget = new_budget
        if new_retain is not None:
            self.retain_limit = new_retain
        self._event(
            "config_updated",
            compute_budget=self.compute_budget,
            retain_limit=self.retain_limit,
            source="rounds/advance",
            message="每轮计算上限/留存条数上限已随本轮推进更新，对后续轮次生效",
        )

    # ------------------------------------------------------------- internals
    def _make_params_locked(self, complete: set[int] | None, max_abs_y2: float | None, threshold: float) -> dict[str, Any] | None:
        """仅当全批算齐时构造待发布参数（纯函数，不修改会话状态）。"""
        if complete is None or len(complete) != self.n_samples:
            return None
        s1 = float(threshold) / INT8_MAX
        s2 = float(max_abs_y2) / INT8_MAX
        return {
            "threshold": float(threshold),
            "scale_layer1": s1,
            "scale_layer2": s2,
            "quantization_scheme": "symmetric_int8",
            "int8_range": [INT8_MIN, INT8_MAX],
            "scale_formula": {
                "layer1": "threshold / 127",
                "layer2": "max(abs(layer2_full_batch_output)) / 127",
            },
            "max_abs_layer2_output": float(max_abs_y2),
            "calibration_sample_count": self.n_samples,
            "epoch": self.epoch,
            "published_at": _now_iso(),
        }

    def _record_publish_event_locked(self) -> None:
        p = self.published_params or {}
        self._event(
            "params_published",
            epoch=self.epoch,
            threshold=p.get("threshold"),
            scale_layer1=p.get("scale_layer1"),
            scale_layer2=p.get("scale_layer2"),
            message="按当前阈值算齐全批，两层激活量化尺度已发布并可取用",
        )

    def _round_response(self, rec: RoundRecord) -> dict[str, Any]:
        d = rec.to_dict()
        d["service"] = "defect-int8-activation-calibration"
        d["params"] = self.published_params
        return d


# 进程级单例会话（FastAPI 依赖注入之外的简单全局持有）
SESSION = CalibrationSession()
