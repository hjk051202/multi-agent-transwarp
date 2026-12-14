"""内存态提示词自进化：改写 system_prompt → 复测 → 采纳或回滚。

设计约束（有意为之）：
- 只改内存里的 prompt，不写任何文件；进程重启即恢复出厂设置。
- 改写在「评测池」上生效并测量，采纳后才同步到「线上池」，避免拿真实流量试错。
- 每轮先跑基线，再改 prompt 复测，分数提升才采纳，否则回滚。
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# 提示词长度约束：超过上限就不再改写，避免多轮迭代不断堆细节
MIN_PROMPT_CHARS = 40
MAX_PROMPT_CHARS = int(os.getenv("ECHOMIND_EVOLVE_MAX_PROMPT_CHARS", "400"))

# 旧品牌名一律不允许出现在提示词里（改名前的产品名，不代表公司产品）
FORBIDDEN_BRANDS = ("EchoMind", "ECHOMIND", "echomind")


def sanitize_prompt(text: str) -> str:
    """把改写结果里的旧品牌名替换成正式名称。"""
    for brand in FORBIDDEN_BRANDS:
        text = text.replace(brand, "星环科技")
    return text


EVOLVE_SYSTEM = """你是客服 Agent 的提示词工程师。根据评测失败样本，改写给定的 system prompt。

硬性要求：
1. 只输出新的 system prompt 正文，不要任何解释、不要 Markdown 代码块。
2. 保持原有职责边界，不得新增工具，不得虚构系统能力。
3. 必须明确：先直接回应用户的主诉求，再处理次要诉求；输出结构为「结论 → 操作步骤 → 能力边界」。
4. 不超过 400 字。"""




TURN_SYSTEM = """你是客服 Agent 的提示词工程师。根据本次真实对话，对 system prompt 做最小必要修改。

规则：
1. 只输出新的 system prompt 正文，不要解释、不要 Markdown 代码块。
2. 只在「回答结构」「多意图处理」「路由判断」「能力边界」上微调，不要新增工具或虚构能力。
3. 保持原意，长度控制在原 prompt 的 2~4 倍以内，宁精不冗。"""


class _SimpleMixin:
    """单轮改写：不跑评测，直接基于本次对话修改 prompt（快速模式）。"""

    async def rewrite_from_turn(
        self,
        agent_type: str,
        message: str,
        response: str,
        intent: str = "",
        tools: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        base = self.current_prompt(agent_type)
        if base is None:
            raise RuntimeError(f"未找到 {agent_type} 的 Agent 实例")

        # 每个 Agent 的上限 = max(绝对上限, 自身初始长度 × 5)
        # 因为各 Agent 初始 prompt 长度不同（general 52 / technical 62 / billing 65 / escalation 27）
        base_len = getattr(self, "_base_lengths", {}).get(agent_type, len(base))
        if not hasattr(self, "_base_lengths"):
            self._base_lengths = {}
        self._base_lengths.setdefault(agent_type, base_len)
        limit = max(MAX_PROMPT_CHARS, base_len * 5)

        # 已达上限或接近上限：不再继续膨胀（避免每轮白跑一次改写）
        soft_limit = int(limit * 0.9)
        if len(base) >= soft_limit:
            return {
                "adopted": False,
                "mode": "simple",
                "at_limit": True,
                "reason": f"提示词已达长度上限阈值（{len(base)}/{limit} 字），本次跳过改写",
                "base_prompt": base,
                "final_prompt": base,
                "agent_type": agent_type,
            }

        user = (
            f"当前 system prompt：\n{base}\n\n"
            f"本次对话：\n用户：{message[:300]}\n助手：{response[:600]}\n"
            f"识别意图：{intent or '未知'}\n调用工具：{', '.join(tools or []) or '无'}\n\n"
            "请输出改进后的 system prompt 正文。"
        )
        text = await self._call(user, TURN_SYSTEM)
        if not text:
            return {
                "adopted": False, "mode": "simple",
                "reason": "改写结果为空，保持原提示词",
                "base_prompt": base, "final_prompt": base, "agent_type": agent_type,
            }
        if not (MIN_PROMPT_CHARS <= len(text) <= limit):
            return {
                "adopted": False, "mode": "simple", "at_limit": len(text) > limit,
                "reason": f"改写结果 {len(text)} 字超出 {MIN_PROMPT_CHARS}~{limit} 字范围，保持原提示词",
                "base_prompt": base, "final_prompt": base, "agent_type": agent_type,
            }

        # 简单模式不做 A/B，直接生效（仍是内存态）
        self._apply(self._eval_orch, agent_type, text)
        self._apply(self._live_orch, agent_type, text)
        record = {
            "round": len(self._versions) + 1,
            "adopted": True,
            "mode": "simple",
            "agent_type": agent_type,
            "base_prompt": base,
            "final_prompt": text,
            "prompt_chars": len(text),
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._versions.append(record)
        logger.info("[简化进化] %s prompt %d → %d 字", agent_type, len(base), len(text))
        return record


class PromptEvolver(_SimpleMixin):
    """把评测失败样本反馈给模型，让它重写自己的 system prompt。"""

    def __init__(
        self,
        eval_orchestrator: Any,
        live_orchestrator: Any,
        evaluator: Any,
        client: Any,
        model: str,
        dialog_cases: List[Dict[str, Any]],
    ) -> None:
        self._eval_orch = eval_orchestrator
        self._live_orch = live_orchestrator
        self._evaluator = evaluator
        self._client = client
        self._model = model
        self._dialog_cases = list(dialog_cases or [])
        # 版本记录只存在内存里，重启即清空
        self._versions: List[Dict[str, Any]] = []

    # ── prompt 读写（仅内存）────────────────────────────────────────────────
    @staticmethod
    def _key(agent_type: Any) -> Any:
        """把字符串或枚举统一成 AgentType 枚举（orchestrator 的 pool 用枚举做键）。"""
        try:
            from agents.agent_orchestrator import AgentType
        except Exception:
            return agent_type
        if isinstance(agent_type, AgentType):
            return agent_type
        try:
            return AgentType(str(agent_type))
        except ValueError:
            return None

    @classmethod
    def _pool(cls, orchestrator: Any, agent_type: Any) -> List[Any]:
        key = cls._key(agent_type)
        pool = getattr(orchestrator, "_pool", {}) or {}
        return list(pool.get(key) or [])

    def current_prompt(self, agent_type: str) -> Optional[str]:
        agents = self._pool(self._eval_orch, agent_type)
        return agents[0].system_prompt if agents else None

    def _apply(self, orchestrator: Any, agent_type: str, prompt: str) -> int:
        count = 0
        for agent in self._pool(orchestrator, agent_type):
            agent.system_prompt = prompt
            count += 1
        return count

    # ── 用例与打分 ─────────────────────────────────────────────────────────
    def _pick_cases(self, agent_type: str, limit: int) -> List[Dict[str, Any]]:
        matched = [
            case for case in self._dialog_cases
            if case.get("expected_agent") == agent_type
            or agent_type in (case.get("allowed_agents") or [])
        ]
        return (matched or list(self._dialog_cases))[: max(1, limit)]

    @staticmethod
    def _score(report: Any) -> List[float]:
        dims = [v for k, v in (report.avg_scores or {}).items() if k != "intent_accuracy"]
        avg = sum(dims) / len(dims) if dims else 0.0
        return [round(float(report.pass_rate), 4), round(float(avg), 4)]

    @staticmethod
    def _failures(report: Any) -> List[Dict[str, Any]]:
        items = []
        for item in report.results:
            if item.passed:
                continue
            meta = item.metadata or {}
            checks = meta.get("deterministic_checks") or {}
            items.append({
                "question": meta.get("question") or item.test_id,
                "agent": meta.get("agent_type"),
                "expected": meta.get("expected_agent"),
                "failed_checks": [k for k, ok in checks.items() if not ok],
                "score": item.scores.get("overall"),
                "response": (meta.get("response") or "")[:300],
            })
        return items[:3]

    async def _rewrite(self, prompt: str, report: Any) -> Optional[str]:
        failures = self._failures(report)
        if not failures:
            return None
        detail = "\n".join(
            f"- 问题：{f['question']}\n"
            f"  实际路由：{f['agent']}（期望：{f['expected']}）\n"
            f"  未过规则：{f['failed_checks']}\n"
            f"  评分：{f['score']}\n"
            f"  回答：{f['response']}"
            for f in failures
        )
        user = (
            f"当前 system prompt：\n{prompt}\n\n"
            f"最近一次评测 {report.passed}/{report.total} 通过，失败样本：\n{detail}\n\n"
            "请输出改进后的 system prompt 正文。"
        )
        resp = await self._client.messages.create(
            model=self._model,
            max_tokens=800,
            temperature=0.2,
            system=EVOLVE_SYSTEM,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(
            block.text for block in resp.content if getattr(block, "type", "") == "text"
        ).strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text.split("\n", 1)[-1].strip() if "\n" in text else text
        return sanitize_prompt(text) if text else None

    async def _call(self, user: str, system: str) -> Optional[str]:
        resp = await self._client.messages.create(
            model=self._model,
            max_tokens=800,
            temperature=0.2,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(
            block.text for block in resp.content if getattr(block, "type", "") == "text"
        ).strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text.split("\n", 1)[-1].strip() if "\n" in text else text
        return sanitize_prompt(text) if text else None

    async def _evaluate(self, cases: List[Dict[str, Any]]) -> Any:
        # 临时禁用基线读写，避免自进化实验覆盖正式基线
        saved = getattr(self._evaluator, "_baseline_path", None)
        try:
            self._evaluator._baseline_path = None
            return await self._evaluator.run(dialog_cases=cases)
        finally:
            self._evaluator._baseline_path = saved

    # ── 主循环 ─────────────────────────────────────────────────────────────
    async def run(
        self,
        agent_type: str = "general",
        iterations: int = 1,
        limit: int = 4,
        progress: Optional[Any] = None,
    ) -> Dict[str, Any]:
        base_prompt = self.current_prompt(agent_type)
        if base_prompt is None:
            raise RuntimeError(f"未找到 {agent_type} 的 Agent 实例，无法自进化")

        rounds: List[Dict[str, Any]] = []
        current = base_prompt
        total = max(1, int(iterations))

        for index in range(total):
            if progress:
                progress(index, total)
            cases = self._pick_cases(agent_type, limit)
            before_report = await self._evaluate(cases)
            before = self._score(before_report)

            new_prompt = await self._rewrite(current, before_report)
            if not new_prompt:
                rounds.append({
                    "round": index + 1,
                    "adopted": False,
                    "reason": "本轮没有失败样本或改写结果为空，跳过",
                    "before": before,
                    "after": None,
                })
                break

            self._apply(self._eval_orch, agent_type, new_prompt)
            after_report = await self._evaluate(cases)
            after = self._score(after_report)
            adopted = after > before

            if adopted:
                current = new_prompt
                # 采纳后才同步到线上池（仍在内存，重启即失效）
                self._apply(self._live_orch, agent_type, new_prompt)
                logger.info("[进化] 第 %d 轮采纳新 prompt：%s → %s", index + 1, before, after)
            else:
                self._apply(self._eval_orch, agent_type, current)
                logger.info("[进化] 第 %d 轮回滚：%s → %s", index + 1, before, after)

            record = {
                "round": index + 1,
                "adopted": adopted,
                "before": before,
                "after": after,
                "score_dim": ["pass_rate", "avg_quality"],
                "cases": len(cases),
                "prompt_chars": len(new_prompt),
                "prompt_preview": new_prompt[:200],
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            rounds.append(record)
            self._versions.append(record)

        if progress:
            progress(total, total)

        return {
            "agent_type": agent_type,
            "rounds": rounds,
            "adopted_count": sum(1 for r in rounds if r.get("adopted")),
            "base_prompt": base_prompt,
            "final_prompt": current,
            "prompt_changed": current != base_prompt,
            "note": "prompt 仅存于内存，重启后恢复原始配置",
            "history": self._versions,
        }

    # ── 状态 ───────────────────────────────────────────────────────────────
    def state(self) -> Dict[str, Any]:
        return {
            "versions": self._versions,
            "current_prompts": {
                agent_type: self.current_prompt(agent_type)
                for agent_type in ("general", "technical", "billing", "escalation")
            },
            "note": "内存态；重启后 prompt 与版本记录都会清空",
        }
