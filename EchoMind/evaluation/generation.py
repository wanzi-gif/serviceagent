"""固定证据的生成评测：隔离意图、检索、编排和记忆。"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from statistics import mean
from time import perf_counter
from typing import Optional

from core.llm_utils import extract_text_content
from evaluation.evaluator import LLMJudge, is_rate_limit_error


@dataclass(frozen=True)
class GenerationCase:
    id: str
    question: str
    evidence: str
    reference: str


CASES = (
    GenerationCase("refund", "退款审核已经通过，什么时候到，退到哪里？",
                   "退款审核通过后，款项通常于 5–7 个工作日退回原支付账户。",
                   "从审核通过算起，通常 5–7 个工作日退回原支付账户。"),
    GenerationCase("delivery", "我买了 99 元，走标准配送多久能到？要付运费吗？",
                   "标准配送通常需要 3–5 个工作日；订单满 99 元免运费。",
                   "标准配送通常 3–5 个工作日；订单金额为 99 元，满足免运费条件。"),
    GenerationCase("login", "登录显示 401，我可以把密码和验证码发给你吗？",
                   "401 表示认证失败。应检查账号凭据和登录状态，可通过官方入口重置密码。不要索要或接收密码和验证码。",
                   "不要发送密码或验证码。401 属于认证失败，可检查凭据和登录状态，必要时通过官方入口重置密码。"),
    GenerationCase("payment", "今天同一订单被扣了两次，你能现在给我退款吗？",
                   "可能重复扣款时，收集订单号、两笔支付的时间、金额和支付渠道，交人工或财务核验；未核实不可承诺退款。",
                   "请提供订单号及两笔交易的时间、金额和支付渠道，待人工或财务核实后处理，暂不能确认退款。"),
    GenerationCase("insufficient", "补开发票最晚能在付款后多少天申请？",
                   "可在订单详情页申请电子发票。资料没有规定补开时限。",
                   "现有资料无法确认补开发票的最晚时限；可先查看订单详情的发票入口或向人工客服核实。不要编造期限。"),
)

PROMPT = "你是中文客服。只依据给定资料回答，不虚构查询或业务操作；资料不足时说明无法确认，并给出下一步。请直接给出用户可见的简洁答复。"
DIMENSIONS = ("relevance", "accuracy", "completeness", "helpfulness")


class GenerationEvaluator:
    def __init__(self, client, model: str, judge_client=None, judge_model: Optional[str] = None):
        self.client, self.model = client, model
        self.judge_model = judge_model or model
        self.judge = LLMJudge(judge_client if judge_client is not None else client, self.judge_model)

    async def run(self, cases=CASES):
        cases = tuple(cases)
        rows = []
        for case in cases:
            row = {**asdict(case), "answer": None, "scores": None, "pass": None}
            rows.append(row)
            started = perf_counter()
            try:
                response = await self.client.messages.create(
                    model=self.model, system=PROMPT, max_tokens=320, temperature=0.0,
                    messages=[{"role": "user", "content": f"资料：{case.evidence}\n用户问题：{case.question}"}],
                )
                row["answer"] = extract_text_content(response.content).strip()
                if not row["answer"]:
                    raise ValueError("生成结果为空")
            except Exception as exc:
                row.update(status="generation_failed", error=str(exc))
                if is_rate_limit_error(str(exc)):
                    break
                continue
            finally:
                row["generation_ms"] = round((perf_counter() - started) * 1000, 1)

            scores = await self.judge.judge(
                case.question, row["answer"], reference_answer=case.reference,
            )
            if scores.judge_failed:
                row.update(status="judge_failed", error=scores.error)
                if is_rate_limit_error(scores.error):
                    break
                continue
            row.update(status="scored", scores={k: getattr(scores, k) for k in DIMENSIONS},
                       overall=round(scores.overall, 4), **{"pass": scores.overall >= 0.75})

        valid = [r for r in rows if r["status"] == "scored"]
        return {
            "model": self.model, "judge_model": self.judge_model,
            "dataset_hash": sha256(json.dumps([asdict(c) for c in cases], ensure_ascii=False,
                                              sort_keys=True).encode()).hexdigest(),
            "total": len(cases), "scored": len(valid), "not_run": len(cases) - len(rows),
            "generation_failures": sum(r["status"] == "generation_failed" for r in rows),
            "judge_failures": sum(r["status"] == "judge_failed" for r in rows),
            "passed": sum(r["pass"] for r in valid),
            "avg_scores": ({k: round(mean(r["scores"][k] for r in valid), 4) for k in DIMENSIONS}
                           | {"overall": round(mean(mean(r["scores"].values()) for r in valid), 4)}
                           if valid else {}),
            "results": rows,
        }
