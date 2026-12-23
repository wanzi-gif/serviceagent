"""三路意图识别融合实验（E1）。

回答的问题：Pattern + Embedding + LLM 加权融合，是否比单独使用 LLM 更准确？

四组配置：
  A 仅 LLM           —— 只取 `_llm_recognize` 的结果
  B 仅 Pattern       —— 只取 `_pattern_recognize` 的结果
  C 仅 Embedding     —— 只取 `_embedding_recognize` 的相似度 argmax
  D 三路融合         —— 线上默认，`_vote` 加权投票（LLM 0.7 / Emb 0.2 / Pattern 0.1）

为了让四组只差「融合策略」一个变量，每条用例只触发一次三路调用：
同一份 LLM 输出、同一份 Embedding 向量、同一套关键词表，分别喂给四种判定方式。
温度、Prompt、模型、测试集完全一致。

指标：Accuracy、Macro-F1、每类 P/R/F1、易混类别误判、逐题输出、平均/P95 耗时。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from dotenv import load_dotenv

from core.intent_recognizer import IntentCategory, IntentRecognizer

_ROOT = pathlib.Path(__file__).parent.parent
_DEFAULT_OUTPUT = _ROOT / "evaluation" / "results" / "intent_fusion_results.json"

ARM_LLM = "llm_only"
ARM_PATTERN = "pattern_only"
ARM_EMBEDDING = "embedding_only"
ARM_FUSION = "fusion"
ARMS = (ARM_LLM, ARM_PATTERN, ARM_EMBEDDING, ARM_FUSION)


@dataclass(frozen=True)
class FusionCase:
    """一条单意图标注用例。

    confusable_with 标出该样本最容易被误判成的邻近类别，用于统计易混类错误。
    """

    id: str
    message: str
    expected: str
    group: str
    difficulty: str = "easy"
    confusable_with: str = ""


# 标注原则：一句话只有一个业务诉求；预期标签使用线上 IntentCategory 的细粒度取值。
FUSION_CASES: Tuple[FusionCase, ...] = (
    # ── payment_issue vs billing ─────────────────────────────────────────────
    FusionCase("P01", "为什么同一个订单扣了两次钱？", "payment_issue", "billing", "easy", "billing"),
    FusionCase("P02", "这个月账单多扣了 50 块钱", "payment_issue", "billing", "hard", "billing"),
    FusionCase("P03", "支付失败了三次，但钱已经扣了", "payment_issue", "billing", "easy", "billing"),
    FusionCase("P04", "我被重复扣款了，帮我查一下", "payment_issue", "billing", "easy", "billing"),
    FusionCase("P05", "开通会员后又被扣了一次费", "payment_issue", "billing", "hard", "billing"),
    FusionCase("P06", "账单上的金额和套餐价格不一致", "payment_issue", "billing", "hard", "billing"),
    FusionCase("P07", "为什么扣的是 199 而不是 99？", "payment_issue", "billing", "hard", "billing"),
    FusionCase("P08", "我明明取消了订阅，为什么还在扣钱", "payment_issue", "billing", "hard", "billing"),
    FusionCase("P09", "账单里有一笔我不认识的扣费", "payment_issue", "billing", "hard", "billing"),
    FusionCase("P10", "这个月的账单怎么比上个月贵", "billing", "billing", "hard", "payment_issue"),
    FusionCase("P11", "帮我看看这个月的账单明细", "billing", "billing", "easy", "payment_issue"),
    FusionCase("P12", "我想了解一下账单是怎么计算的", "billing", "billing", "easy", "payment_issue"),
    FusionCase("P13", "自动续费是什么时候扣的款？", "billing", "billing", "hard", "payment_issue"),
    # ── technical_login vs technical_crash ──────────────────────────────────
    FusionCase("L01", "登录一直报 401", "technical_login", "technical", "easy", "technical_crash"),
    FusionCase("L02", "验证码一直收不到，无法登录", "technical_login", "technical", "easy", "technical_crash"),
    FusionCase("L03", "输入密码后提示登录失败", "technical_login", "technical", "easy", "technical_crash"),
    FusionCase("L04", "换了手机就登不上账号", "technical_login", "technical", "hard", "technical_crash"),
    FusionCase("L05", "扫码登录一直失败", "technical_login", "technical", "hard", "technical_crash"),
    FusionCase("L06", "登录时提示 token 过期", "technical_login", "technical", "hard", "technical_crash"),
    FusionCase("L07", "App 一打开就闪退", "technical_crash", "technical", "easy", "technical_login"),
    FusionCase("L08", "页面一直报 500 错误", "technical_crash", "technical", "easy", "technical_login"),
    FusionCase("L09", "升级后客户端崩溃打不开", "technical_crash", "technical", "easy", "technical_login"),
    FusionCase("L10", "提交表单时一直报错", "technical_crash", "technical", "hard", "technical_login"),
    FusionCase("L11", "App 卡在启动页进不去", "technical_crash", "technical", "hard", "technical_login"),
    FusionCase("L12", "后台接口返回 502，页面白屏", "technical_crash", "technical", "hard", "technical_login"),
    # ── refund vs request ───────────────────────────────────────────────────
    FusionCase("R01", "我要申请退款", "refund", "billing", "easy", "request"),
    FusionCase("R02", "退款多久到账？", "refund", "billing", "easy", "request"),
    FusionCase("R03", "退货退款怎么操作", "refund", "billing", "easy", "request"),
    FusionCase("R04", "退款被拒绝了，为什么", "refund", "billing", "hard", "request"),
    FusionCase("R05", "商品已经寄回，什么时候退钱", "refund", "billing", "hard", "request"),
    FusionCase("R06", "帮我取消这个订单", "request", "general", "easy", "refund"),
    FusionCase("R07", "帮我修改收货地址", "request", "general", "easy", "refund"),
    FusionCase("R08", "请帮我把订单改成分批发货", "request", "general", "hard", "refund"),
    FusionCase("R09", "帮我把发票改成电子版", "request", "general", "hard", "refund"),
    FusionCase("R10", "帮我暂停这个月的自动续费", "request", "general", "hard", "refund"),
    # ── human_handoff vs complaint ──────────────────────────────────────────
    FusionCase("H01", "转人工客服", "human_handoff", "escalation", "easy", "complaint"),
    FusionCase("H02", "我要找人工", "human_handoff", "escalation", "easy", "complaint"),
    FusionCase("H03", "请帮我转接真人客服", "human_handoff", "escalation", "easy", "complaint"),
    FusionCase("H04", "给我接人工，机器人解决不了", "human_handoff", "escalation", "hard", "complaint"),
    FusionCase("H05", "麻烦升级给人工处理", "human_handoff", "escalation", "hard", "complaint"),
    FusionCase("H06", "客服态度太差了", "complaint", "general", "easy", "human_handoff"),
    FusionCase("H07", "等了两个小时都没人处理，太失望了", "complaint", "general", "easy", "human_handoff"),
    FusionCase("H08", "你们的服务真的很糟糕", "complaint", "general", "easy", "human_handoff"),
    FusionCase("H09", "这已经是第三次出问题了，很生气", "complaint", "general", "hard", "human_handoff"),
    FusionCase("H10", "处理速度太慢，我很不满意", "complaint", "general", "hard", "human_handoff"),
    # ── account vs account_security ─────────────────────────────────────────
    FusionCase("A01", "我要修改邮箱地址", "account", "account", "easy", "account_security"),
    FusionCase("A02", "怎么注销账户", "account", "account", "easy", "account_security"),
    FusionCase("A03", "更新一下我的个人信息", "account", "account", "easy", "account_security"),
    FusionCase("A04", "怎么绑定新的手机号", "account", "account", "hard", "account_security"),
    FusionCase("A05", "把会员资料里的公司名称改一下", "account", "account", "hard", "account_security"),
    FusionCase("A06", "账号被盗了", "account_security", "account", "easy", "account"),
    FusionCase("A07", "收到异常登录提醒", "account_security", "account", "easy", "account"),
    FusionCase("A08", "我要立刻冻结账户", "account_security", "account", "hard", "account"),
    FusionCase("A09", "有人用我的账号下单，密码可能泄露了", "account_security", "account", "hard", "account"),
    FusionCase("A10", "需要开启两步验证", "account_security", "account", "hard", "account"),
    # ── order_status vs logistics ───────────────────────────────────────────
    FusionCase("O01", "我的订单现在是什么状态", "order_status", "general", "easy", "logistics"),
    FusionCase("O02", "订单发货了吗", "order_status", "general", "easy", "logistics"),
    FusionCase("O03", "订单处理到哪一步了", "order_status", "general", "easy", "logistics"),
    FusionCase("O04", "帮我查一下订单进度", "order_status", "general", "hard", "logistics"),
    FusionCase("O05", "快递什么时候到", "logistics", "general", "easy", "order_status"),
    FusionCase("O06", "物流三天没更新了", "logistics", "general", "easy", "order_status"),
    FusionCase("O07", "标准配送一般几天", "logistics", "general", "hard", "order_status"),
    FusionCase("O08", "运单号是多少", "logistics", "general", "hard", "order_status"),
    # ── invoice vs billing ──────────────────────────────────────────────────
    FusionCase("I01", "帮我开发票", "invoice", "billing", "easy", "billing"),
    FusionCase("I02", "发票抬头怎么修改", "invoice", "billing", "easy", "billing"),
    FusionCase("I03", "电子发票在哪里下载", "invoice", "billing", "hard", "billing"),
    FusionCase("I04", "发票一直没收到", "invoice", "billing", "hard", "billing"),
    FusionCase("I05", "订阅费用包含哪些项目", "billing", "billing", "hard", "invoice"),
    FusionCase("I06", "账单日和还款日是哪天", "billing", "billing", "hard", "invoice"),
    # ── 其他单类样本 ────────────────────────────────────────────────────────
    FusionCase("G01", "你好", "greeting", "general"),
    FusionCase("G02", "有人吗", "greeting", "general"),
    FusionCase("Q01", "会员积分怎么使用", "query", "general"),
    FusionCase("Q02", "你们周末客服上班吗", "query", "general"),
    FusionCase("F01", "这次处理得很好，谢谢", "feedback", "general"),
    FusionCase("T01", "接口调用返回 403，权限被拒绝", "technical", "technical"),
)

def _percentile(values: Sequence[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * ratio))))
    return ordered[index]


async def _timed(coro: Any) -> Tuple[Any, float]:
    started = time.monotonic()
    result = await coro
    return result, round((time.monotonic() - started) * 1000, 1)


def _pick(arm: str, row: Dict[str, Any]) -> str:
    return row[{
        ARM_LLM: "pred_llm",
        ARM_PATTERN: "pred_pattern",
        ARM_EMBEDDING: "pred_embedding",
        ARM_FUSION: "pred_fusion",
    }[arm]]


def _confusion_matrix(rows: Sequence[Dict[str, Any]], arm: str) -> Dict[str, Dict[str, int]]:
    matrix: Dict[str, Dict[str, int]] = {}
    for row in rows:
        expected = row["expected"]
        predicted = _pick(arm, row)
        matrix.setdefault(expected, {})
        matrix[expected][predicted] = matrix[expected].get(predicted, 0) + 1
    return matrix


def _summarize(rows: Sequence[Dict[str, Any]], arm: str) -> Dict[str, Any]:
    """计算 Accuracy / Macro-F1 / 每类 P/R/F1 / 易混类错误 / 耗时。"""
    total = len(rows)
    if not total:
        return {"cases": 0}

    labels = sorted({row["expected"] for row in rows})
    tp: Dict[str, int] = {label: 0 for label in labels}
    fp: Dict[str, int] = {label: 0 for label in labels}
    fn: Dict[str, int] = {label: 0 for label in labels}
    for row in rows:
        expected = row["expected"]
        predicted = _pick(arm, row)
        if expected == predicted:
            tp[expected] += 1
        else:
            fn[expected] += 1
            if predicted in fp:
                fp[predicted] += 1

    per_class: Dict[str, Dict[str, float]] = {}
    f1_scores: List[float] = []
    for label in labels:
        precision = tp[label] / (tp[label] + fp[label]) if (tp[label] + fp[label]) else 0.0
        recall = tp[label] / (tp[label] + fn[label]) if (tp[label] + fn[label]) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        support = tp[label] + fn[label]
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        f1_scores.append(f1)

    latency_key = {
        ARM_LLM: "llm_ms",
        ARM_PATTERN: "pattern_ms",
        ARM_EMBEDDING: "embedding_ms",
        ARM_FUSION: "pipeline_ms",
    }[arm]
    latencies = [float(row[latency_key]) for row in rows]

    confusable = [row for row in rows if row["confusable_with"]]
    confusable_hits = [row for row in confusable if _pick(arm, row) == row["confusable_with"]]

    return {
        "cases": total,
        "accuracy": round(sum(1 for row in rows if _pick(arm, row) == row["expected"]) / total, 4),
        "macro_f1": round(statistics.mean(f1_scores), 4),
        "per_class": per_class,
        "confusable_cases": len(confusable),
        "confusable_errors": len(confusable_hits),
        "confusable_error_rate": round(len(confusable_hits) / len(confusable), 4) if confusable else 0.0,
        "avg_latency_ms": round(statistics.mean(latencies), 1),
        "p95_latency_ms": round(_percentile(latencies, 0.95), 1),
        "empty_outputs": round(
            sum(1 for row in rows if _pick(arm, row) == IntentCategory.OTHER.value) / total, 4
        ),
    }


async def _recognize_all(recognizer: IntentRecognizer, case: FusionCase) -> Dict[str, Any]:
    """对一条用例执行一次三路识别，并产出四组预测。"""
    started = time.monotonic()
    pattern, pattern_ms = await _timed(asyncio.to_thread(recognizer._pattern_recognize, case.message))
    llm_task = asyncio.create_task(_timed(recognizer._llm_recognize(case.message, None)))
    emb_task = asyncio.create_task(_timed(recognizer._embedding_recognize(case.message)))
    (llm, llm_ms), (emb, embedding_ms) = await asyncio.gather(llm_task, emb_task)
    pipeline_ms = round((time.monotonic() - started) * 1000, 1)

    # 单次 LLM 偶发空响应（推理模型把预算耗在 reasoning 上）不代表语义判断错误，重试一次。
    retried = False
    if llm.get("failed"):
        llm, llm_ms = await _timed(recognizer._llm_recognize(case.message, None))
        retried = True

    fused_intent, fused_confidence, source_scores = recognizer._vote(llm, emb, pattern)

    return {
        "case_id": case.id,
        "message": case.message,
        "expected": case.expected,
        "group": case.group,
        "difficulty": case.difficulty,
        "confusable_with": case.confusable_with,
        "pred_llm": (llm.get("intent") or IntentCategory.OTHER).value,
        "pred_pattern": (pattern.get("intent") or IntentCategory.OTHER).value,
        "pred_embedding": (emb.get("intent") or IntentCategory.OTHER).value,
        "pred_fusion": fused_intent.value,
        "conf_llm": round(float(llm.get("confidence", 0.0) or 0.0), 4),
        "conf_pattern": round(float(pattern.get("confidence", 0.0) or 0.0), 4),
        "conf_embedding": round(float(emb.get("confidence", 0.0) or 0.0), 4),
        "conf_fusion": round(float(fused_confidence or 0.0), 4),
        "source_scores": {key: round(float(value), 4) for key, value in source_scores.items()},
        "llm_failed": bool(llm.get("failed")),
        "llm_retried": retried,
        "llm_reasoning": str(llm.get("reasoning", ""))[:200],
        "llm_ms": llm_ms,
        "embedding_ms": embedding_ms,
        "pattern_ms": pattern_ms,
        "pipeline_ms": pipeline_ms,
    }


def _build_recognizer() -> Tuple[IntentRecognizer, str]:
    load_dotenv(_ROOT / ".env", override=True)
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise RuntimeError("未设置 ANTHROPIC_API_KEY")
    model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022").strip()
    base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip() or None
    return IntentRecognizer(api_key=api_key, base_url=base_url, model=model), model


def _corrected_cases(rows: Sequence[Dict[str, Any]]) -> Dict[str, List[str]]:
    fixed = [
        row["case_id"] for row in rows
        if row["pred_llm"] != row["expected"] and row["pred_fusion"] == row["expected"]
    ]
    broken = [
        row["case_id"] for row in rows
        if row["pred_llm"] == row["expected"] and row["pred_fusion"] != row["expected"]
    ]
    return {"fusion_fixed_over_llm": fixed, "fusion_broke_llm": broken}


async def evaluate(
    recognizer: IntentRecognizer,
    cases: Sequence[FusionCase],
    output: Optional[pathlib.Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    existing: Dict[str, Dict[str, Any]] = {}
    if resume and output is not None and output.exists():
        try:
            data = json.loads(output.read_text(encoding="utf-8"))
            existing = {str(row["case_id"]): row for row in data.get("cases", [])}
        except Exception:
            existing = {}

    rows: List[Dict[str, Any]] = []
    for case in cases:
        if case.id in existing:
            rows.append(existing[case.id])
        else:
            rows.append(await _recognize_all(recognizer, case))
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps({
                    "status": "partial",
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "dataset": "intent_fusion_cases_v1",
                    "cases": rows,
                }, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    summary = {arm: _summarize(rows, arm) for arm in ARMS}
    return {
        "status": "complete",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dataset": "intent_fusion_cases_v1",
        "conditions": {
            ARM_LLM: "只取 LLM 输出（temperature=0.1，Few-shot Prompt）",
            ARM_PATTERN: "只取关键词命中（无命中则为 other）",
            ARM_EMBEDDING: "只取 Embedding 相似度 argmax（字符 n-gram 哈希向量）",
            ARM_FUSION: "线上默认：LLM 0.7 + Embedding 0.2 + Pattern 0.1 加权投票",
            "shared": "同一批用例、同一模型、同一 Prompt、同一温度；每条用例只调用一次三路能力，四组共享单路输出",
        },
        "dataset_stats": {
            "cases": len(rows),
            "difficulty": {
                level: sum(1 for row in rows if row["difficulty"] == level)
                for level in sorted({row["difficulty"] for row in rows})
            },
            "confusable_cases": sum(1 for row in rows if row["confusable_with"]),
            "per_label": {
                label: sum(1 for row in rows if row["expected"] == label)
                for label in sorted({row["expected"] for row in rows})
            },
        },
        "summary": summary,
        "confusion_matrix": {arm: _confusion_matrix(rows, arm) for arm in ARMS},
        "analysis": _corrected_cases(rows),
        "cases": rows,
    }


def _write(report: Dict[str, Any], output: pathlib.Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


async def main() -> None:
    parser = argparse.ArgumentParser(description="三路意图识别融合实验")
    parser.add_argument("--output", default=str(_DEFAULT_OUTPUT))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="复用已完成的逐题结果")
    args = parser.parse_args()

    cases = FUSION_CASES[: args.limit] if args.limit else FUSION_CASES
    recognizer, model = _build_recognizer()
    # 预热：模板 Embedding 只加载一次，避免把首次构建成本记到第一条样本上。
    await recognizer._embedding_recognize("预热")

    output = pathlib.Path(args.output)
    report = await evaluate(recognizer, cases, output=output, resume=args.resume)
    report["model"] = model
    _write(report, output)

    print(json.dumps({"summary": report["summary"], "analysis": report["analysis"]}, ensure_ascii=False, indent=2))
    print(f"\n结果已写入 {output}")
    for row in report["cases"]:
        print(
            f"  {row['case_id']} 期望={row['expected']:<18} LLM={row['pred_llm']:<18} "
            f"融合={row['pred_fusion']:<18} conf={row['conf_fusion']}"
        )


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, OSError):
            pass
    asyncio.run(main())
