"""主辅 Agent 路由评测。

评测目标与端到端平均分解耦：
  1. 主 Agent 是否选对（用户首要诉求对应的领域）
  2. 辅助 Agent 是否选得准、选得全（Precision / Recall / F1）
  3. 主辅角色与集合是否完全匹配（Exact Route Match）
  4. 是否为了保险而误召回无关 Agent（Over-routing）

本模块只执行「意图识别 + 路由决策」，不调用 Agent 生成回答，
因此可以把路由质量和回答质量分开衡量。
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
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence, Tuple

from dotenv import load_dotenv

from agents.agent_orchestrator import AgentOrchestrator, AgentType, Request
from core.skill_loader import SkillManager

_ROOT = pathlib.Path(__file__).parent.parent
_DEFAULT_OUTPUT = _ROOT / "evaluation" / "results" / "routing_results.json"


@dataclass(frozen=True)
class RoutingCase:
    """一条路由标注用例。

    expected_intents 是允许的意图集合：同一句话常可被合理标注为细粒度或大类意图，
    路由结果才是本实验的判定对象。
    expected_primary 是用户首要诉求对应的领域 Agent；
    expected_supporting 是其余需要参与协作的领域 Agent 集合（顺序无关）。
    """

    id: str
    message: str
    expected_intents: Tuple[str, ...]
    expected_primary: str
    expected_supporting: Tuple[str, ...] = ()
    kind: str = "single"  # single | compound | escalation


# 标注规则：
#   - 单意图：主 Agent = 该业务领域，辅助 Agent 为空
#   - 复合意图：主 Agent = 用户第一诉求，辅助 Agent = 另一领域（集合）
#   - 转人工：用户明确要求人工或紧急度为 CRITICAL 时，主 Agent = escalation
ROUTING_CASES: Tuple[RoutingCase, ...] = (
    # ── 通用咨询 / 订单 / 物流 ────────────────────────────────────────────────
    RoutingCase("G01", "你好，我想咨询一下订单", ("greeting", "query", "order_status", "other"), "general"),
    RoutingCase("G02", "标准配送一般几天能到？满 99 元免运费吗？", ("logistics", "query"), "general"),
    RoutingCase("G03", "我的快递三天没更新了", ("logistics", "query"), "general"),
    RoutingCase("G04", "帮我取消这个订单", ("request", "order_status"), "general"),
    RoutingCase("G05", "客服态度太差了，等了两个小时都没人处理", ("complaint", "query"), "general"),
    RoutingCase("G06", "这次处理得很好，谢谢你们", ("feedback", "greeting"), "general"),
    RoutingCase("G07", "我的订单现在是什么状态？", ("order_status", "query"), "general"),
    RoutingCase("G08", "会员积分怎么使用？", ("query", "other"), "general"),
    RoutingCase("G09", "你们周末客服上班吗？", ("query", "other"), "general"),
    RoutingCase("G10", "我想修改收货地址", ("request", "account", "query"), "general"),
    # ── 技术支持 ──────────────────────────────────────────────────────────────
    RoutingCase("T01", "登录一直报 401", ("technical_login", "technical"), "technical"),
    RoutingCase("T02", "App 一打开就闪退", ("technical_crash", "technical"), "technical"),
    RoutingCase("T03", "页面一直报 500 错误，怎么排查？", ("technical_crash", "technical"), "technical"),
    RoutingCase("T04", "验证码一直收不到，无法登录", ("technical_login", "technical"), "technical"),
    RoutingCase("T05", "接口调用一直返回 403，权限被拒绝了", ("technical", "other"), "technical"),
    RoutingCase("T06", "系统升级后功能打不开，一直报错", ("technical", "technical_crash"), "technical"),
    # ── 账单 / 退款 / 发票 ────────────────────────────────────────────────────
    RoutingCase("B01", "退款审核通过后多久到账？", ("refund", "billing"), "billing"),
    RoutingCase("B02", "为什么同一个订单扣了两次钱？", ("payment_issue", "billing"), "billing"),
    RoutingCase("B03", "帮我开发票，抬头要改一下", ("invoice", "billing", "request"), "billing"),
    RoutingCase("B04", "我要申请退款，订单还没发货", ("refund", "request"), "billing"),
    RoutingCase("B05", "支付失败了三次，但钱已经扣了", ("payment_issue", "billing"), "billing"),
    RoutingCase("B06", "这个月账单多扣了 50 块钱", ("payment_issue", "billing"), "billing"),
    RoutingCase("B07", "发票抬头怎么修改？", ("invoice", "account", "query"), "billing"),
    # ── 人工升级 ──────────────────────────────────────────────────────────────
    RoutingCase("E01", "我要投诉，马上转人工", ("human_handoff", "escalation"), "escalation"),
    RoutingCase("E02", "找你们经理来，你们解决不了这个问题", ("escalation", "human_handoff"), "escalation"),
    RoutingCase("E03", "账号被盗了，请立刻冻结并转人工", ("human_handoff", "account_security", "escalation"), "escalation"),
    RoutingCase("E04", "我要找人工客服", ("human_handoff", "escalation"), "escalation"),
    # ── 单领域多问题（用于检查是否误召回）────────────────────────────────────
    RoutingCase("B08", "订单被重复扣款，退款也一直没到账，到底怎么回事", ("payment_issue", "refund", "billing"), "billing"),
    RoutingCase("T07", "App 闪退，而且验证码也收不到", ("technical_crash", "technical_login", "technical"), "technical"),
    # ── 复合意图：主 Agent = 第一诉求，辅助 Agent = 另一领域 ──────────────────
    RoutingCase(
        "C01", "登录报 401，同时这个订单被重复扣款了，请分别处理",
        ("technical_login", "technical"), "technical", ("billing",), "compound",
    ),
    RoutingCase(
        "C02", "退款一直没到账，而且 App 登录一直报 401",
        ("refund", "payment_issue", "billing"), "billing", ("technical",), "compound",
    ),
    RoutingCase(
        "C03", "退款失败，而且 App 一直闪退",
        ("refund", "payment_issue", "technical_crash"), "billing", ("technical",), "compound",
    ),
    RoutingCase(
        "C04", "应用崩溃打不开，同时我上个月的发票还没开",
        ("technical_crash", "technical", "invoice"), "technical", ("billing",), "compound",
    ),
    RoutingCase(
        "C05", "订单被重复扣款了，同时登录一直报 401，两边都要处理",
        ("payment_issue", "technical_login", "billing"), "billing", ("technical",), "compound",
    ),
    RoutingCase(
        "C06", "我想开发票，另外登录时一直提示密码错误",
        ("invoice", "technical_login", "billing"), "billing", ("technical",), "compound",
    ),
    RoutingCase(
        "C07", "扣了两次钱，而且 App 一直闪退，请一起解决",
        ("payment_issue", "technical_crash", "billing"), "billing", ("technical",), "compound",
    ),
    RoutingCase(
        "C08", "登录一直报 401，而且我上个月的发票还没收到，麻烦分别处理",
        ("technical_login", "invoice", "technical"), "technical", ("billing",), "compound",
    ),
    RoutingCase(
        "C09", "系统一直报 500 错误，而且这个月账单多扣了钱",
        ("technical_crash", "payment_issue", "technical"), "technical", ("billing",), "compound",
    ),
    RoutingCase(
        "C10", "验证码收不到无法登录，同时退款也没到账",
        ("technical_login", "refund", "technical"), "technical", ("billing",), "compound",
    ),
    RoutingCase(
        "C11", "发票没收到，App 也一直闪退，请分别处理",
        ("invoice", "technical_crash", "billing"), "billing", ("technical",), "compound",
    ),
    RoutingCase(
        "C12", "这个订单扣了我两次钱，另外 App 登录报 401，都帮我看看",
        ("payment_issue", "technical_login", "billing"), "billing", ("technical",), "compound",
    ),
    RoutingCase(
        "C13", "登录提示密码错误，而且这个月被多扣了一笔钱",
        ("technical_login", "payment_issue", "technical", "billing"), "technical", ("billing",), "compound",
    ),
    RoutingCase(
        "C14", "退款申请被拒绝了，而且 App 一直闪退",
        ("refund", "payment_issue", "technical_crash"), "billing", ("technical",), "compound",
    ),
    RoutingCase(
        "C15", "发票一直没开出来，系统还报 500 错误",
        ("invoice", "technical_crash", "billing"), "billing", ("technical",), "compound",
    ),
    RoutingCase(
        "C16", "App 崩溃打不开，同时这个订单重复扣款了",
        ("technical_crash", "payment_issue", "technical"), "technical", ("billing",), "compound",
    ),
    RoutingCase(
        "C17", "账号被盗了，同时登录一直报 401",
        ("account_security", "technical_login", "account"), "billing", ("technical",), "compound",
    ),
    RoutingCase(
        "C18", "退款还没到账，而且后台一直报 500 错误",
        ("refund", "technical_crash", "billing"), "billing", ("technical",), "compound",
    ),
    RoutingCase(
        "C19", "系统报 500 错误，另外帮我补开发票",
        ("technical_crash", "invoice", "technical"), "technical", ("billing",), "compound",
    ),
    RoutingCase(
        "C20", "扣款金额和套餐不一致，另外 App 一直闪退",
        ("payment_issue", "technical_crash", "billing"), "billing", ("technical",), "compound",
    ),
)


def _percentile(values: Sequence[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * ratio))))
    return ordered[index]


async def evaluate_routing(
    orchestrator: AgentOrchestrator,
    cases: Sequence[RoutingCase] = ROUTING_CASES,
) -> Dict[str, Any]:
    """对每条用例只做意图识别 + 路由决策，并计算主/辅 Agent 指标。"""
    rows: List[Dict[str, Any]] = []
    tp = fp = fn = 0
    latencies: List[float] = []

    for case in cases:
        started = time.monotonic()
        intent_result = await orchestrator.recognize_intent(case.message)
        req = Request(
            message=case.message,
            user_id="routing_eval",
            conv_id=f"routing_{case.id}_{uuid.uuid4().hex[:6]}",
            entities=intent_result.entities,
            intent=intent_result.intent,
            intent_group=intent_result.intent_group,
            urgency=intent_result.urgency,
            intent_confidence=intent_result.confidence,
        )
        decision = orchestrator.plan_route(req)
        latency_ms = round((time.monotonic() - started) * 1000, 1)
        latencies.append(latency_ms)

        actual_primary = decision.primary_agent.value
        actual_supporting = [agent.value for agent in decision.supporting_agents]
        expected_primary = case.expected_primary
        expected_supporting = set(case.expected_supporting)
        selected_supporting = set(actual_supporting)

        case_tp = len(selected_supporting & expected_supporting)
        tp += case_tp
        fp += len(selected_supporting - expected_supporting)
        fn += len(expected_supporting - selected_supporting)

        expected_agents = {expected_primary} | expected_supporting
        selected_agents = {actual_primary} | selected_supporting
        primary_ok = actual_primary == expected_primary
        supporting_ok = selected_supporting == expected_supporting
        exact_match = primary_ok and supporting_ok

        rows.append({
            "case_id": case.id,
            "kind": case.kind,
            "message": case.message,
            "expected_intent": list(case.expected_intents),
            "actual_intent": intent_result.intent.value,
            "intent_ok": intent_result.intent.value in case.expected_intents,
            "intent_confidence": round(intent_result.confidence, 3),
            "expected_primary": expected_primary,
            "actual_primary": actual_primary,
            "expected_supporting": sorted(expected_supporting),
            "actual_supporting": actual_supporting,
            "primary_ok": primary_ok,
            "supporting_ok": supporting_ok,
            "exact_match": exact_match,
            "unnecessary_agents": sorted(selected_agents - expected_agents),
            "missed_agents": sorted(expected_agents - selected_agents),
            # 集合一致但主辅角色相反：说明领域识别到齐了，但主次判定与用户首要诉求不一致。
            "role_swap": selected_agents == expected_agents and not primary_ok,
            "clarification": decision.reason.startswith("低置信度 OTHER"),
            "routing_confidence": decision.confidence,
            "routing_reason": decision.reason,
            "latency_ms": latency_ms,
        })

    total = len(rows)
    precision = round(tp / (tp + fp), 4) if (tp + fp) else 1.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) else 1.0
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) else 0.0

    def _rate(flag: str) -> float:
        return round(sum(1 for row in rows if row[flag]) / total, 4) if total else 0.0

    summary = {
        "total": total,
        "intent_accuracy": _rate("intent_ok"),
        "primary_accuracy": _rate("primary_ok"),
        "supporting_precision": precision,
        "supporting_recall": recall,
        "supporting_f1": f1,
        "supporting_tp": tp,
        "supporting_fp": fp,
        "supporting_fn": fn,
        "exact_route_match": _rate("exact_match"),
        "over_routing_rate": round(sum(1 for row in rows if row["unnecessary_agents"]) / total, 4) if total else 0.0,
        "missed_agent_rate": round(sum(1 for row in rows if row["missed_agents"]) / total, 4) if total else 0.0,
        "role_swap_rate": _rate("role_swap"),
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "p95_latency_ms": round(_percentile(latencies, 0.95), 1),
    }
    by_kind: Dict[str, Dict[str, float]] = {}
    for kind in sorted({row["kind"] for row in rows}):
        subset = [row for row in rows if row["kind"] == kind]
        by_kind[kind] = {
            "total": len(subset),
            "primary_accuracy": round(sum(row["primary_ok"] for row in subset) / len(subset), 4),
            "exact_route_match": round(sum(row["exact_match"] for row in subset) / len(subset), 4),
        }

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dataset": "routing_cases_v1",
        "summary": summary,
        "by_kind": by_kind,
        "cases": rows,
    }


def _build_orchestrator() -> AgentOrchestrator:
    load_dotenv(_ROOT / ".env", override=True)
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise RuntimeError("未设置 ANTHROPIC_API_KEY")
    model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022").strip()
    base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip() or None
    skills_dir = pathlib.Path(os.getenv("ECHOMIND_SKILLS_DIR", str(_ROOT / "skills")))
    skill_manager = SkillManager(root_dir=str(skills_dir), max_prompt_chars=5000)
    skill_manager.load()
    return AgentOrchestrator(
        api_key=api_key,
        base_url=base_url,
        model=model,
        skill_manager=skill_manager,
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description="主辅 Agent 路由评测")
    parser.add_argument("--output", default=str(_DEFAULT_OUTPUT))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    cases = ROUTING_CASES[: args.limit] if args.limit else ROUTING_CASES
    orchestrator = _build_orchestrator()
    report = await evaluate_routing(orchestrator, cases)
    report["model"] = orchestrator._pool[AgentType.GENERAL][0]._model

    output = pathlib.Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = report["summary"]
    print(json.dumps({"summary": summary, "by_kind": report["by_kind"]}, ensure_ascii=False, indent=2))
    print(f"\n结果已写入 {output}")
    failures = [row for row in report["cases"] if not row["exact_match"]]
    if failures:
        print("\n未完全匹配的用例：")
        for row in failures:
            print(
                f"  {row['case_id']} {row['message']}\n"
                f"    期望 {row['expected_primary']}+{row['expected_supporting']}，"
                f"实际 {row['actual_primary']}+{row['actual_supporting']}"
                f"（intent={row['actual_intent']}, reason={row['routing_reason']}）"
            )


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, OSError):
            pass
    asyncio.run(main())
