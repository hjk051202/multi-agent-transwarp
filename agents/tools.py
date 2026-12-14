"""Agent 工具定义与实现。

所有 Agent 工具集中在这里，编排器只负责：
  1. 根据 Agent 类型暴露工具白名单
  2. 执行 LLM 返回的 tool_use
  3. 将工具结果回传给 LLM

工具本身保持确定性、可测试，并明确区分：
  - 当前请求分析
  - 技术排障建议
  - 账单字段核验
  - 人工升级摘要
  - 共享知识库 RAG

订单查询、退款执行、账单修改等需要真实业务系统授权的动作不在这里伪造。
"""

from __future__ import annotations

import inspect
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, TYPE_CHECKING, Union, Tuple

if TYPE_CHECKING:
    from agents.agent_orchestrator import Request

logger = logging.getLogger(__name__)


AgentToolHandler = Callable[["Request", Dict[str, Any]], Union[Any, Awaitable[Any]]]


@dataclass(frozen=True)
class AgentToolSpec:
    """Agent 可见工具的定义和执行函数。"""

    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: AgentToolHandler
    allowed_agents: Optional[Tuple[str, ...]] = None
    retry_safe: bool = True


def make_tool(
    name: str,
    description: str,
    properties: Dict[str, Any],
    handler: AgentToolHandler,
    required: Optional[List[str]] = None,
) -> AgentToolSpec:
    """创建带 JSON Schema 的 Agent 工具。"""
    return AgentToolSpec(
        name=name,
        description=description,
        input_schema={
            "type": "object",
            "properties": properties,
            "required": required or [],
            "additionalProperties": False,
        },
        handler=handler,
    )


def inspect_request_context(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """通用客服工具：返回脱敏后的当前请求快照。"""
    return {
        "intent": req.intent.value if req.intent else None,
        "intent_group": req.intent_group,
        "urgency": req.urgency.name if req.urgency else None,
        "intent_confidence": round(req.intent_confidence, 4),
        "entities": req.entities or {},
        "context_available": bool(req.context),
        "requested_focus": str(args.get("focus", "general"))[:40],
    }


def suggest_required_fields(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """通用客服工具：按业务类型计算下一轮只需询问的字段。"""
    intent = req.intent.value if req.intent else "other"
    fields: List[str] = []
    if intent in {"order_status", "logistics"}:
        fields = ["订单号或下单时间"]
    elif intent in {"account", "account_security"}:
        fields = ["登录方式或账号标识", "问题发生时间"]
    elif intent in {"complaint", "request"}:
        fields = ["事件时间", "期望处理方式"]
    elif intent == "other":
        fields = ["希望解决的具体问题"]
    return {
        "intent": intent,
        "required_fields": fields,
        "known_entities": req.entities or {},
    }


def lookup_error_code(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """技术工具：解释常见错误码的排查方向，不声称读取了服务端日志。"""
    code = str(args.get("error_code", "")).upper().strip()
    mapping = {
        "401": ("认证失败", ["确认 Token/API Key 是否过期", "确认请求时间戳和签名", "确认账号登录状态"]),
        "403": ("权限不足", ["确认账号或套餐权限", "确认资源权限和 IP 白名单"]),
        "404": ("资源或路径不存在", ["确认接口路径和环境", "确认资源标识是否正确"]),
        "500": ("服务端处理异常", ["记录 request_id 和发生时间", "检查依赖服务、参数格式和服务端日志"]),
    }
    meaning, steps = mapping.get(
        code,
        ("暂未识别的错误码", ["补充完整错误信息、发生时间和运行环境"]),
    )
    return {
        "error_code": code,
        "meaning": meaning,
        "next_steps": steps,
        "server_log_checked": False,
    }


def build_diagnostic_plan(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """技术工具：生成低风险排障顺序。"""
    environment = str(args.get("environment", "unknown"))[:80]
    reproduced = bool(args.get("reproduced", False))
    steps = [
        "复现并记录完整错误信息",
        "确认网络、DNS、代理和证书",
        "确认版本、配置和权限",
    ]
    if reproduced:
        steps.append("用最小请求复现并记录 request_id")
    return {
        "environment": environment,
        "reproduced": reproduced,
        "diagnostic_steps": steps,
    }


def check_billing_fields(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """账单工具：检查必要核验字段是否齐全。"""
    fields = {
        "order_id": bool(req.entities.get("order_id")),
        "amount": bool(req.entities.get("amount")),
        "date": bool(req.entities.get("date")),
        "payment_channel": bool(args.get("payment_channel")),
    }
    return {
        "fields": fields,
        "missing_fields": [name for name, present in fields.items() if not present],
        "can_confirm_refund": False,
        "reason": "当前工具只做字段检查，不连接订单或支付系统",
    }


def compare_amounts(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """账单工具：只做用户明确提供金额之间的算术。"""
    try:
        first = float(args["amount_a"])
        second = float(args["amount_b"])
    except (KeyError, TypeError, ValueError):
        return {"success": False, "error": "amount_a 和 amount_b 必须是数字"}
    return {
        "success": True,
        "amount_a": first,
        "amount_b": second,
        "difference": round(first - second, 2),
        "interpretation": "仅表示金额差值，不代表重复扣款或退款结论",
    }


def create_handoff_summary(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """升级工具：生成可交给人工客服的结构化摘要。"""
    return {
        "request_id": req.request_id,
        "reason": str(args.get("reason", "需要人工客服继续核验"))[:120],
        "intent": req.intent.value if req.intent else "unknown",
        "urgency": req.urgency.name if req.urgency else "UNKNOWN",
        "entities": req.entities or {},
        "sensitive_data_required": False,
    }



# ── 统一工具治理：内部工具也注册进 tool_manager，享受统计/熔断/参数校验 ──
_TOOL_MANAGER: Any = None


def set_tool_manager(tool_manager: Any) -> None:
    """由启动流程注入，让内部工具与 RAG 工具走同一套治理链路。"""
    global _TOOL_MANAGER
    _TOOL_MANAGER = tool_manager


def _managed_spec(
    name: str,
    description: str,
    properties: Dict[str, Any],
    func: AgentToolHandler,
    required: Optional[List[str]] = None,
) -> AgentToolSpec:
    """把内部纯函数包装成受 tool_manager 治理的工具。"""
    tool_manager = _TOOL_MANAGER
    if tool_manager is None:
        return make_tool(name, description, properties, func, required)

    schema = {
        "type": "object",
        "properties": properties,
        "required": list(required or []),
        "additionalProperties": False,
    }

    async def _runner(params: Dict[str, Any], context: Optional[Dict[str, Any]]) -> Any:
        req = (context or {}).get("req")
        result = func(req, params)
        if inspect.isawaitable(result):
            result = await result
        return result

    try:
        from tooling.tool_manager import Tool
        existing = getattr(tool_manager, "_tools", {})
        if name in existing:
            raise RuntimeError("already registered")
        tool_manager.register(Tool(
            name=name,
            description=description,
            handler=_runner,
            schema=schema,
            timeout_s=15.0,
        ))
    except Exception as ex:  # 注册失败不能阻断启动
        if "already registered" not in str(ex):
            logger.warning(f"内部工具注册失败 {name}: {ex}")

    async def _call(req, args, _name=name):
        result = await tool_manager.call(_name, dict(args or {}), {"req": req})
        if getattr(result, "success", False):
            data = result.data
            return data if isinstance(data, dict) else {"success": True, "data": data}
        return {"success": False, "error": getattr(result, "error", "工具执行失败")}

    spec = make_tool(name, description, properties, _call, required)
    return spec


_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_DATA_CACHE: Dict[str, Any] = {"at": 0.0, "payload": None}


def _load_demo_data() -> Dict[str, Any]:
    """读取本地演示数据（订单/服务状态），带 30 秒缓存。"""
    now = time.time()
    if _DATA_CACHE["payload"] is not None and now - _DATA_CACHE["at"] < 30:
        return _DATA_CACHE["payload"]
    payload: Dict[str, Any] = {"orders": [], "services": []}
    try:
        raw = (_DATA_DIR / "demo_orders.json").read_text(encoding="utf-8")
        payload = json.loads(raw)
    except Exception as ex:
        logger.warning(f"演示数据读取失败: {ex}")
    _DATA_CACHE["at"] = now
    _DATA_CACHE["payload"] = payload
    return payload


def lookup_order(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """订单工具：查询本地演示订单（模拟订单系统），不修改任何数据。"""
    order_id = str(args.get("order_id", "")).strip().upper()
    if not order_id:
        return {"success": False, "error": "order_id 不能为空"}
    orders = _load_demo_data().get("orders") or []
    for order in orders:
        if str(order.get("order_id", "")).upper() == order_id:
            return {"success": True, "order": order, "source": "demo-order-store"}
    known = [str(o.get("order_id")) for o in orders][:5]
    return {
        "success": False,
        "error": f"未找到订单 {order_id}",
        "known_orders": known,
        "hint": "演示环境仅内置少量样例订单；真实环境需接入订单系统。",
    }


def check_service_status(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """服务状态工具：查询星环各产品线的运行状态与近期公告。"""
    keyword = str(args.get("product", "")).strip()
    services = _load_demo_data().get("services") or []
    if keyword:
        services = [s for s in services
                    if keyword.lower() in str(s.get("name", "")).lower()
                    or keyword.lower() in str(s.get("product", "")).lower()]
    abnormal = [s for s in services if str(s.get("status")) != "正常"]
    return {
        "success": True,
        "services": services,
        "abnormal_count": len(abnormal),
        "checked_at": datetime.now().isoformat(timespec="seconds"),
    }


_REFUND_TIMELINE = {
    "微信": (1, 3),
    "支付宝": (1, 3),
    "银行卡": (3, 7),
    "对公转账": (5, 10),
    "余额": (0, 1),
}


def calculate_refund_timeline(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """退款时效工具：按支付渠道给出到账区间，不承诺具体到账时间。"""
    channel = str(args.get("payment_channel", "")).strip()
    matched = next((v for k, v in _REFUND_TIMELINE.items() if k in channel), None)
    if matched is None:
        return {
            "success": False,
            "error": "未识别的支付渠道",
            "supported_channels": list(_REFUND_TIMELINE.keys()),
        }
    low, high = matched
    return {
        "success": True,
        "payment_channel": channel,
        "working_days": [low, high],
        "note": "审核通过后按原路退回；具体到账时间以支付渠道处理进度为准，不承诺精确时刻。",
    }


def build_shared_rag_tools(tool_manager: Any) -> Dict[str, AgentToolSpec]:
    """构建所有 Agent 可共享的 RAG 工具。"""

    async def search_knowledge_base(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args.get("query") or req.message or "").strip()
        top_k = args.get("top_k", 5)
        if not query:
            return {"success": False, "error": "query 不能为空", "results": []}
        if tool_manager is None:
            return {"success": False, "error": "RAG 工具未初始化", "results": []}

        result = await tool_manager.search_with_rewrite(
            "knowledge_search",
            query,
            top_k=top_k,
        )
        if not getattr(result, "success", False):
            return {
                "success": False,
                "query": query,
                "error": getattr(result, "error", "知识库检索失败"),
                "results": [],
                "reranked": False,
            }

        return {
            "success": True,
            "query": query,
            "top_k": top_k,
            "results": result.data,
            "cached": bool(getattr(result, "cached", False)),
            "reranked": bool(getattr(result, "reranked", False)),
        }

    return {
        "search_knowledge_base": make_tool(
            "search_knowledge_base",
            "检索知识库并返回最相关的文档片段；可用于通用、技术、账单和升级场景。",
            {
                "query": {"type": "string", "minLength": 1, "maxLength": 2000, "description": "用户问题或检索关键词"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "description": "返回结果条数"},
            },
            search_knowledge_base,
            required=["query"],
        )
    }


def general_tools() -> Dict[str, AgentToolSpec]:
    return {
        "lookup_order": _managed_spec(
            "lookup_order",
            "按订单号查询星环科技订单的支付、出库与开票状态；只读，不修改订单。",
            {"order_id": {"type": "string", "minLength": 1, "description": "订单号，例如 A10086"}},
            lookup_order,
            required=["order_id"],
        ),
        "check_service_status": _managed_spec(
            "check_service_status",
            "查询 TDC、ArgoDB、StellarDB、Sophon 等星环产品线的当前运行状态与故障公告。",
            {"product": {"type": "string", "description": "产品名，例如 ArgoDB、TDC"}},
            check_service_status,
        ),
    }


def technical_tools() -> Dict[str, AgentToolSpec]:
    return {
        "lookup_error_code": _managed_spec(
            "lookup_error_code",
            "解释常见 HTTP 错误码的可能含义和低风险排查方向；不会读取服务端日志。",
            {"error_code": {"type": "string", "description": "例如 401、403、500"}},
            lookup_error_code,
            required=["error_code"],
        ),
        "build_diagnostic_plan": _managed_spec(
            "build_diagnostic_plan",
            "根据运行环境和是否可复现生成排障顺序，不执行修改配置等操作。",
            {
                "environment": {"type": "string", "description": "App、浏览器、服务端或 Docker 等"},
                "reproduced": {"type": "boolean", "description": "问题是否可以稳定复现"},
            },
            build_diagnostic_plan,
            required=["environment", "reproduced"],
        ),
        "check_service_status": _managed_spec(
            "check_service_status",
            "查询 TDC、ArgoDB、StellarDB、Sophon 等星环产品线的当前运行状态与故障公告。",
            {"product": {"type": "string", "description": "产品名，例如 ArgoDB、TDC"}},
            check_service_status,
        ),
    }


def billing_tools() -> Dict[str, AgentToolSpec]:
    return {
        "check_billing_fields": _managed_spec(
            "check_billing_fields",
            "检查账单核验字段是否齐全；不连接订单、支付或退款系统。",
            {"payment_channel": {"type": "string", "description": "支付渠道，例如微信、支付宝、银行卡"}},
            check_billing_fields,
        ),
        "compare_amounts": _managed_spec(
            "compare_amounts",
            "计算用户明确提供的两笔金额差值；不判断是否重复扣款，也不执行退款。",
            {
                "amount_a": {"type": "number", "description": "第一笔金额"},
                "amount_b": {"type": "number", "description": "第二笔金额"},
            },
            compare_amounts,
            required=["amount_a", "amount_b"],
        ),
        "lookup_order": _managed_spec(
            "lookup_order",
            "按订单号查询星环科技订单的支付、出库与开票状态；只读，不修改订单。",
            {"order_id": {"type": "string", "minLength": 1, "description": "订单号，例如 A10086"}},
            lookup_order,
            required=["order_id"],
        ),
        "calculate_refund_timeline": _managed_spec(
            "calculate_refund_timeline",
            "按支付渠道（微信/支付宝/银行卡/对公转账/余额）给出退款到账区间。",
            {"payment_channel": {"type": "string", "description": "支付渠道，例如 微信、银行卡"}},
            calculate_refund_timeline,
            required=["payment_channel"],
        ),
    }


def escalation_tools() -> Dict[str, AgentToolSpec]:
    return {
        "create_handoff_summary": _managed_spec(
            "create_handoff_summary",
            "生成交给人工客服的结构化交接摘要，不会创建真实工单。",
            {"reason": {"type": "string", "description": "需要升级的原因"}},
            create_handoff_summary,
        ),
    }
