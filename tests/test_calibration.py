"""校准会话的离线自测（不依赖 HTTP / Docker）。

运行：
    python3 tests/test_calibration.py
退出码 0 表示全部断言通过。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.calibration import CalibrationError, CalibrationSession  # noqa: E402
from app.model import (  # noqa: E402
    CALIBRATION_X,
    INT8_MAX,
    build_model,
    full_calibration_reference,
    quantize_layer1,
)

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    if cond:
        print(f"  PASS  {name}")
    else:
        FAILURES.append(f"{name} {detail}")
        print(f"  FAIL  {name}  {detail}")


def expect_error(name: str, fn, status: int, code: str | None = None) -> None:
    global CHECKS
    CHECKS += 1
    try:
        fn()
    except CalibrationError as e:
        ok = e.status_code == status and (code is None or e.code == code)
        print(f"  {'PASS' if ok else 'FAIL'}  {name} (got {e.status_code}/{e.code}, msg={e.message})")
        if not ok:
            FAILURES.append(name)
        return
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL  {name}  未抛 CalibrationError，而是 {type(e).__name__}: {e}")
        FAILURES.append(name)
    else:
        print(f"  FAIL  {name}  预期报错但没有")
        FAILURES.append(name)


def independent_scale2(threshold: float) -> tuple[float, float]:
    """用与 app 相同的模型常量独立重算一遍，防止接线/公式写错。"""
    m = build_model()
    h = CALIBRATION_X @ m.w1.T + m.b1
    s1 = threshold / INT8_MAX
    c = np.clip(h, -threshold, threshold)
    q = np.clip(np.rint(c / s1), -127, 127)
    hq = q * s1
    y = hq @ m.w2.T + m.b2
    return s1, float(np.abs(y).max() / INT8_MAX)


def test_exact_demo_trace() -> None:
    print("\n[1] 题目演示参数 N=4 / budget=6 / retain=2 的两轮轨迹")
    s = CalibrationSession()
    s.update_config(compute_budget=6, retain_limit=2)
    expect_error("未设阈值直接推进 -> 409", lambda: s.advance(), 409, "threshold_not_set")

    r = s.set_threshold(6.0)
    check("首次设阈值 epoch=1", r["epoch"] == 1 and r["changed"] is True)

    r1 = s.advance()
    check("第1轮实算次数=6", r1["computations_this_round"] == 6, str(r1["computations_this_round"]))
    check("第1轮首层次数=4", r1["l1_computations"] == 4, str(r1["l1_computations"]))
    check("第1轮二层次数=2", r1["l2_computations"] == 2, str(r1["l2_computations"]))
    check("第1轮留存条数=2", r1["retained_count"] == 2, str(r1["retained_count"]))
    check("第1轮留存样本=[2,3]", r1["retained_samples"] == [2, 3], str(r1["retained_samples"]))
    check("第1轮完成样本=[0,1]", r1["completed_samples"] == [0, 1], str(r1["completed_samples"]))
    check("第1轮参数不可用", r1["params_available"] is False)
    check("每轮实算不超预算", r1["computations_this_round"] <= 6)

    env = s.params_envelope()
    check("params 信封 available=false 且无 params", env["available"] is False and env["params"] is None)

    r2 = s.advance()
    check("第2轮实算次数=2", r2["computations_this_round"] == 2, str(r2["computations_this_round"]))
    check("第2轮只有二层=2", r2["l2_computations"] == 2 and r2["l1_computations"] == 0)
    check("第2轮留存=0", r2["retained_count"] == 0)
    check("第2轮完成 4/4", r2["completed_count"] == 4 and r2["completed_samples"] == [0, 1, 2, 3])
    check("第2轮参数可用", r2["params_available"] is True)

    p = s.params_envelope()["params"]
    ref = full_calibration_reference(build_model(), CALIBRATION_X, 6.0)
    s1_ind, s2_ind = independent_scale2(6.0)
    check("scale_layer1 = 6/127", abs(p["scale_layer1"] - 6.0 / 127) < 1e-15)
    check("scale_layer1 与独立重算一致", abs(p["scale_layer1"] - s1_ind) < 1e-15)
    check("scale_layer2 与全批参考一致", abs(p["scale_layer2"] - ref["scale_layer2"]) < 1e-12,
          f"{p['scale_layer2']} vs {ref['scale_layer2']}")
    check("scale_layer2 与独立重算一致", abs(p["scale_layer2"] - s2_ind) < 1e-12)
    check("max_abs_layer2 已记录", abs(p["max_abs_layer2_output"] - ref["max_abs_layer2"]) < 1e-10)


def test_threshold_change_between_rounds() -> None:
    print("\n[2] 两轮之间改阈值：旧统计作废、进度清空、按新阈值重新算齐")
    s = CalibrationSession()
    s.update_config(6, 2)
    s.set_threshold(6.0)
    r1 = s.advance()
    check("改前第1轮留存2", r1["retained_count"] == 2 and r1["params_available"] is False)

    ch = s.set_threshold(12.0)
    check("阈值变更 changed=true", ch["changed"] is True)
    check("尚未发布过参数 -> withdrawn=false", ch["withdrawn"] is False)
    check("epoch 递增到 2", ch["epoch"] == 2)
    snap = s.state_snapshot()
    check("改阈值后留存清空", snap["progress"]["retained_count"] == 0)
    check("改阈值后完成集合清空", snap["progress"]["completed_count"] == 0)
    check("改阈值后二层统计清空", snap["max_abs_layer2_output"] is None)
    check("改阈值后参数不可用", snap["params_available"] is False and snap["params"] is None)
    check("params 端点不再给出旧尺度", s.params_envelope()["params"] is None)

    r2 = s.advance()
    check("新阈值第1轮仍为 6/留存2",
          r2["computations_this_round"] == 6 and r2["retained_count"] == 2,
          f"{r2['computations_this_round']}/{r2['retained_count']}")
    check("新阈值第1轮参数不可用", r2["params_available"] is False)
    r3 = s.advance()
    check("新阈值第2轮 2 次算齐", r3["computations_this_round"] == 2 and r3["params_available"] is True)

    p6 = full_calibration_reference(build_model(), CALIBRATION_X, 6.0)["scale_layer2"]
    p12 = s.params_envelope()["params"]
    ref12 = full_calibration_reference(build_model(), CALIBRATION_X, 12.0)
    check("新 scale1=12/127", abs(p12["scale_layer1"] - 12.0 / 127) < 1e-15)
    check("新 scale2 对应 T=12 参考", abs(p12["scale_layer2"] - ref12["scale_layer2"]) < 1e-12)
    check("新旧阈值 scale2 确实不同（阈值影响量化输入）", abs(p12["scale_layer2"] - p6) > 1e-6)

    kinds = [e["kind"] for e in s.history_payload()["events"]]
    check("审计含 threshold_changed 与 params_published",
          "threshold_changed" in kinds and "params_published" in kinds, str(kinds))


def test_change_after_published_withdraws() -> None:
    print("\n[3] 参数已可取用时改阈值：立即撤下，再算齐得到新参数")
    s = CalibrationSession()
    s.update_config(6, 2)
    s.set_threshold(12.0)
    s.advance()
    rp = s.advance()
    check("T=12 两轮后发布", rp["params_available"] is True)
    old_params = s.params_envelope()["params"]
    check("旧参数 scale1=12/127", abs(old_params["scale_layer1"] - 12 / 127) < 1e-15)

    ch = s.set_threshold(9.0)
    check("已发布状态下改阈值 withdrawn=true", ch["withdrawn"] is True)
    check("改后立刻 params_available=false", ch["params_available"] is False)
    env = s.params_envelope()
    check("params 端点立即撤下（params=null）", env["available"] is False and env["params"] is None)

    r1 = s.advance()
    r2 = s.advance()
    check("T=9 重算第1轮 6/留存2", r1["computations_this_round"] == 6 and r1["retained_count"] == 2)
    check("T=9 重算第2轮算齐", r2["computations_this_round"] == 2 and r2["params_available"] is True)
    p9 = s.params_envelope()["params"]
    ref9 = full_calibration_reference(build_model(), CALIBRATION_X, 9.0)
    check("新 scale1=9/127", abs(p9["scale_layer1"] - 9 / 127) < 1e-15)
    check("新 scale2 与 T=9 参考一致", abs(p9["scale_layer2"] - ref9["scale_layer2"]) < 1e-12)
    check("撤下事件记录 params_withdrawn=True",
          any(e["kind"] == "threshold_changed" and e.get("params_withdrawn") is True
              for e in s.history_payload()["events"]))

    # 已发布后再推进：0 实算且保持可用
    r0 = s.advance()
    check("算齐后再推进实算=0 且仍可用", r0["computations_this_round"] == 0 and r0["params_available"] is True)


def test_budget_retention_invariants() -> None:
    print("\n[4] 多组预算/留存上限下的不变量（每轮<=预算、留存<=R、整 epoch 总计算=8）")
    for B in range(1, 13):
        for R in (1, 2, 3, 4):
            s = CalibrationSession()
            s.update_config(B, R)
            s.set_threshold(7.5)
            total = 0
            rounds = 0
            for _ in range(20):
                r = s.advance()
                rounds += 1
                total += r["computations_this_round"]
                assert r["computations_this_round"] <= B, (B, R, r["computations_this_round"])
                assert r["retained_count"] <= R, (B, R, r["retained_count"])
                if r["params_available"]:
                    break
            check(f"B={B} R={R}: {rounds} 轮后算齐，总实算={total}",
                  r["params_available"] and total == 2 * s.n_samples,
                  f"available={r['params_available']} total={total}")
            p = s.params_envelope()["params"]
            ref = full_calibration_reference(build_model(), CALIBRATION_X, 7.5)
            assert abs(p["scale_layer2"] - ref["scale_layer2"]) < 1e-12


def test_validation_and_reset() -> None:
    print("\n[5] 入参校验与 reset")
    s = CalibrationSession()
    expect_error("阈值=0 -> 422", lambda: s.set_threshold(0.0), 422, "invalid_threshold")
    expect_error("阈值=-3 -> 422", lambda: s.set_threshold(-3.0), 422, "invalid_threshold")
    expect_error("预算=0 -> 422", lambda: s.update_config(0, 2), 422, "invalid_budget")
    expect_error("留存=0 -> 422", lambda: s.update_config(6, 0), 422, "invalid_retain")
    s.set_threshold(5.0)
    s.advance()
    r = s.reset()
    check("reset 后 epoch+1 且进度清空", r["epoch"] == 2 and r["params_available"] is False)
    snap = s.state_snapshot()
    check("reset 保留阈值", snap["threshold"] == 5.0)
    check("reset 后无留存无完成",
          snap["progress"]["retained_count"] == 0 and snap["progress"]["completed_count"] == 0)
    r = s.reset(threshold=8.0)
    check("reset 附带新阈值生效", r["threshold"] == 8.0 and r["epoch"] == 3)


def test_quantization_range() -> None:
    print("\n[6] 量化区间与尺度公式")
    m = build_model()
    h = m.layer1_float(CALIBRATION_X)
    hq, s1, q = quantize_layer1(h, 6.0)
    check("尺度 T/127", abs(s1 - 6.0 / 127) < 1e-15)
    check("量化码全部在 [-127,127]", int(q.min()) >= -127 and int(q.max()) <= 127,
          f"[{q.min()},{q.max()}]")
    check("反量化值是尺度整数倍", np.allclose(hq / s1, np.round(hq / s1)))
    # 大阈值（无裁剪）时量化仍严格对称
    hq2, s12, q2 = quantize_layer1(h, 100.0)
    check("大阈值下最大码 <=127", int(np.abs(q2).max()) <= 127)
    check("大阈值尺度=100/127", abs(s12 - 100 / 127) < 1e-15)


def main() -> int:
    print("=" * 78)
    print("两层 INT8 校准会话离线自测")
    print("=" * 78)
    test_exact_demo_trace()
    test_threshold_change_between_rounds()
    test_change_after_published_withdraws()
    test_budget_retention_invariants()
    test_validation_and_reset()
    test_quantization_range()
    print("\n" + "=" * 78)
    print(f"断言 {CHECKS} 项，失败 {len(FAILURES)} 项")
    if FAILURES:
        print("失败项：")
        for f in FAILURES:
            print(" -", f)
        return 1
    print("全部通过 ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
