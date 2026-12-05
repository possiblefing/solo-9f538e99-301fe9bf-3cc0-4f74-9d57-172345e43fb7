#!/usr/bin/env python3
"""端到端 HTTP 自测：模拟从 /docs 手工操作的完整场景。

场景（题目指定参数）：
  * 内置 4 条校准样本；
  * 每轮计算上限 6 次（单样本跑一层计 1 次）；
  * 跨轮首层浮点输出最多留存 2 条；
  * 场景 A：第 1 轮后、第 2 轮前改阈值，观察新参数何时可取；
  * 场景 B：参数已可取用时再改阈值，验证立即撤下与重新校准；
  * 场景 C：reset 并以新阈值重放。

只依赖标准库 urllib 发 HTTP；尺度核对复用项目内 app.model 的同一套模型常量，
并在脚本内再写一遍独立公式交叉验证。

用法：
    python3 scripts/selfcheck.py [base_url]
默认 base_url=http://127.0.0.1:8000
退出码 0 = 全部检查通过。
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from app.model import CALIBRATION_X, build_model  # noqa: E402

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
TIMEOUT = 10

CHECKS = 0
FAILURES: list[str] = []
TRANSCRIPT: list[str] = []


def log(line: str = "") -> None:
    print(line)
    TRANSCRIPT.append(line)


def check(name: str, cond: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    if cond:
        log(f"  ✅ {name}")
    else:
        FAILURES.append(f"{name} :: {detail}")
        log(f"  ❌ {name}  {detail}")


def call(method: str, path: str, body: dict | None = None, expect_status: int = 200):
    url = BASE + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            raw = resp.read().decode("utf-8")
            status = resp.status
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        status = e.code
    try:
        payload = json.loads(raw) if raw else None
    except json.JSONDecodeError:
        payload = {"_raw": raw}
    tag = f"{method} {path}"
    if body is not None:
        tag += f"  body={json.dumps(body, ensure_ascii=False)}"
    log(f"\n→ {tag}\n  ← HTTP {status} {json.dumps(payload, ensure_ascii=False)[:1200]}")
    if status != expect_status:
        check(f"HTTP {path} 状态码 {expect_status}", False, f"实际 {status}")
    return status, payload


def wait_health(timeout_s: float = 40.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    return False


def independent_scales(threshold: float) -> tuple[float, float]:
    """脚本内独立实现一遍量化与二层尺度公式（模型权重取自 app.model 常量）。"""
    m = build_model()
    h = CALIBRATION_X @ m.w1.T + m.b1
    s1 = threshold / 127.0
    clipped = np.clip(h, -threshold, threshold)
    q = np.clip(np.rint(clipped / s1), -127, 127).astype(np.int64)
    hq = q.astype(np.float64) * s1
    y = hq @ m.w2.T + m.b2
    return s1, float(np.abs(y).max() / 127.0)


def assert_scales(payload_params: dict, threshold: float, label: str) -> None:
    s1_ref, s2_ref = independent_scales(threshold)
    check(f"{label}: scale_layer1 == T/127 ({threshold}/127={s1_ref:.10f})",
          abs(payload_params["scale_layer1"] - s1_ref) < 1e-12,
          f"api={payload_params['scale_layer1']}")
    check(f"{label}: scale_layer2 == 全批max|y|/127 (ref={s2_ref:.10f})",
          abs(payload_params["scale_layer2"] - s2_ref) < 1e-10,
          f"api={payload_params['scale_layer2']}")
    check(f"{label}: 量化区间声明为 [-127,127] 对称 INT8",
          payload_params["int8_range"] == [-127, 127]
          and payload_params["quantization_scheme"] == "symmetric_int8")


def main() -> int:
    log("=" * 90)
    log(f"端到端 HTTP 自测  base={BASE}  time={time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 90)
    if not wait_health():
        log("❌ 服务健康检查超时，退出")
        return 2
    log("✅ /health 就绪")

    # 0) 文档与样本
    with urllib.request.urlopen(BASE + "/docs", timeout=TIMEOUT) as r:
        docs_html = r.read().decode("utf-8", errors="replace")
    check("GET /docs 返回 Swagger UI", r.status == 200 and "swagger" in docs_html.lower())
    _, samples = call("GET", "/calibration/samples")
    check("内置样本恰为 4 条", samples.get("sample_count") == 4, str(samples.get("sample_count")))
    check("每条样本 8 个特征", all(len(s["features"]) == 8 for s in samples["samples"]))

    # 幂等：先 reset 到干净状态（保留/清空阈值无关紧要，下面会显式设阈值）
    call("POST", "/calibration/reset", {})

    # =============================================================== 场景 A
    log("\n" + "#" * 90)
    log("# 场景 A：4 样本 / 每轮 6 次 / 留存 2；第 1 轮与第 2 轮之间改阈值")
    log("#" * 90)
    call("PUT", "/calibration/config", {"compute_budget": 6, "retain_limit": 2})
    _, cfg = call("GET", "/calibration/config")
    check("配置回显 budget=6 retain=2",
          cfg["compute_budget"] == 6 and cfg["retain_limit"] == 2, str(cfg))

    call("PUT", "/calibration/threshold", {"threshold": 6.0})
    _, r1 = call("POST", "/calibration/rounds/advance", {})
    check("A-第1轮 computations_this_round=6", r1.get("computations_this_round") == 6,
          str(r1.get("computations_this_round")))
    check("A-第1轮 l1=4 / l2=2", r1.get("l1_computations") == 4 and r1.get("l2_computations") == 2,
          f"l1={r1.get('l1_computations')} l2={r1.get('l2_computations')}")
    check("A-第1轮 retained_count=2", r1.get("retained_count") == 2, str(r1.get("retained_count")))
    check("A-第1轮 retained_samples=[2,3]", r1.get("retained_samples") == [2, 3],
          str(r1.get("retained_samples")))
    check("A-第1轮 params_available=false", r1.get("params_available") is False)
    check("A-回包含 message 中文说明", bool(r1.get("message")))

    _, p0 = call("GET", "/calibration/params")
    check("A-未算齐时 /params available=false 且无参数",
          p0["available"] is False and p0["params"] is None)

    log("\n----- 在两轮之间修改阈值 6.0 -> 12.0 -----")
    _, tc = call("PUT", "/calibration/threshold", {"threshold": 12.0})
    check("A-改阈值 changed=true", tc.get("changed") is True)
    check("A-此前未发布，withdrawn=false", tc.get("withdrawn") is False, str(tc.get("withdrawn")))
    check("A-epoch 变为 2", tc.get("epoch") == 2)

    _, p_after_change = call("GET", "/calibration/params")
    check("A-改阈值后 /params 立即不可取用且无旧尺度",
          p_after_change["available"] is False and p_after_change["params"] is None)
    _, st = call("GET", "/calibration/state")
    check("A-改阈值后进度清零（完成0/留存0）",
          st["progress"]["completed_count"] == 0 and st["progress"]["retained_count"] == 0,
          str(st["progress"]))
    check("A-改阈值后二层统计清空", st.get("max_abs_layer2_output") is None)

    _, r2 = call("POST", "/calibration/rounds/advance", {})
    check("A-新阈值第1轮仍实算6/留存2",
          r2.get("computations_this_round") == 6 and r2.get("retained_count") == 2,
          f"{r2.get('computations_this_round')}/{r2.get('retained_count')}")
    check("A-新阈值第1轮仍不可取参数", r2.get("params_available") is False)

    _, p_mid = call("GET", "/calibration/params")
    check("A-第2次推进后仍未算齐", p_mid["available"] is False)

    _, r3 = call("POST", "/calibration/rounds/advance", {})
    check("A-新阈值第2轮实算=2（仅二层）",
          r3.get("computations_this_round") == 2 and r3.get("l2_computations") == 2
          and r3.get("l1_computations") == 0,
          f"calc={r3.get('computations_this_round')}")
    check("A-第2轮留存清零", r3.get("retained_count") == 0)
    check("A-★此时新参数首次可取 params_available=true", r3.get("params_available") is True)

    _, p12 = call("GET", "/calibration/params")
    check("A-/params available=true", p12["available"] is True and p12["params"] is not None)
    assert_scales(p12["params"], 12.0, "A-T=12 新参数")

    # =============================================================== 场景 B
    log("\n" + "#" * 90)
    log("# 场景 B：参数已可取用时改阈值 12.0 -> 9.0，验证立即撤下")
    log("#" * 90)
    _, before = call("GET", "/calibration/params")
    check("B-改前参数确实可取（T=12）", before["available"] is True)

    _, tc2 = call("PUT", "/calibration/threshold", {"threshold": 9.0})
    check("B-改阈值 changed=true", tc2.get("changed") is True)
    check("B-已发布参数被撤回 withdrawn=true", tc2.get("withdrawn") is True, str(tc2.get("withdrawn")))
    check("B-回包 params_available=false", tc2.get("params_available") is False)

    _, p_wd = call("GET", "/calibration/params")
    check("B-/params 立即撤下（available=false, params=null）",
          p_wd["available"] is False and p_wd["params"] is None)

    _, hist = call("GET", "/calibration/history")
    ev_kinds = [(e["kind"], e.get("params_withdrawn")) for e in hist["events"]]
    check("B-审计记录 threshold_changed(params_withdrawn=true)",
          ("threshold_changed", True) in ev_kinds, str(ev_kinds[:6]))

    _, rb1 = call("POST", "/calibration/rounds/advance", {})
    check("B-重算第1轮 6/留存2",
          rb1.get("computations_this_round") == 6 and rb1.get("retained_count") == 2)
    _, rb2 = call("POST", "/calibration/rounds/advance", {})
    check("B-重算第2轮 2 次后可取",
          rb2.get("computations_this_round") == 2 and rb2.get("params_available") is True)
    _, p9 = call("GET", "/calibration/params")
    assert_scales(p9["params"], 9.0, "B-T=9 新参数")

    _, r_idle = call("POST", "/calibration/rounds/advance", {})
    check("B-算齐后再推进：实算0且参数仍可用",
          r_idle.get("computations_this_round") == 0 and r_idle.get("params_available") is True)

    # =============================================================== 场景 C
    log("\n" + "#" * 90)
    log("# 场景 C：POST /calibration/reset 附带新阈值 4.0 重放")
    log("#" * 90)
    _, rs = call("POST", "/calibration/reset", {"threshold": 4.0})
    check("C-reset 带阈值生效", rs.get("threshold") == 4.0 and rs.get("params_available") is False)
    _, rc1 = call("POST", "/calibration/rounds/advance", {"compute_budget": 6, "retain_limit": 2})
    check("C-第1轮 6/留存2（请求体覆盖 caps）",
          rc1.get("computations_this_round") == 6 and rc1.get("retained_count") == 2)
    _, rc2 = call("POST", "/calibration/rounds/advance", {})
    check("C-第2轮算齐", rc2.get("params_available") is True and rc2.get("computations_this_round") == 2)
    _, p4 = call("GET", "/calibration/params")
    assert_scales(p4["params"], 4.0, "C-T=4 参数")

    # =============================================================== 校验类
    log("\n" + "#" * 90)
    log("# 入参校验（HTTP 层 422）")
    log("#" * 90)
    st_bad, err_bad = call("PUT", "/calibration/threshold", {"threshold": -1.0}, expect_status=422)
    check("阈值负数 -> 422", st_bad == 422 and "threshold" in json.dumps(err_bad).lower())
    st_bad2, err_bad2 = call("PUT", "/calibration/config", {"compute_budget": 0}, expect_status=422)
    check("预算 0 -> 422", st_bad2 == 422)
    st_bad3, err_bad3 = call("POST", "/calibration/rounds/advance",
                              {"retain_limit": 99999}, expect_status=422)
    check("留存上限超范围 -> 422", st_bad3 == 422)

    # 留存浮点输出可见性
    call("PUT", "/calibration/threshold", {"threshold": 6.0})
    call("POST", "/calibration/rounds/advance", {})
    _, st2 = call("GET", "/calibration/state")
    ret = st2.get("retained_layer1_float", [])
    check("state 暴露 2 条留存首层浮点向量（每条 6 维）",
          len(ret) == 2 and all(len(v["layer1_float"]) == 6 for v in ret),
          f"retained={len(ret)}")

    # 汇总
    log("\n" + "=" * 90)
    log(f"HTTP 自测断言 {CHECKS} 项，失败 {len(FAILURES)} 项")
    if FAILURES:
        log("失败明细：")
        for f in FAILURES:
            log("  - " + f)
    else:
        log("全部通过 ✅")
    log("=" * 90)

    out = ROOT / "selfcheck-transcript.txt"
    out.write_text("\n".join(TRANSCRIPT) + "\n", encoding="utf-8")
    summary = ROOT / "selfcheck-summary.json"
    summary.write_text(json.dumps(
        {"base": BASE, "checks": CHECKS, "failures": FAILURES, "ok": not FAILURES,
         "time": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\n[transcript] {out}\n[summary]   {summary}")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    raise SystemExit(main())
