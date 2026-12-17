"""工具注册机制与四个内置工具：calculator、search、weather、todo。"""

from __future__ import annotations

import ast
import operator
from typing import Any, Callable

from .messages import build_tool_schema

_TYPE_MAP = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MOCK_SEARCH = {
    "python": "Python 是一种广泛使用的编程语言，适合快速开发。",
    "deepseek": "DeepSeek 是深度求索公司推出的大模型服务。",
    "agent": "Agent（智能体）是能自主决定是否调用工具来完成任务的程序。",
    "周报": "周报通常包含本周完成事项、问题与风险、下周计划三部分。",
}
_MOCK_WEATHER = {
    "北京": "北京：晴，15~25℃，东风 2 级。",
    "上海": "上海：多云，18~24℃，微风。",
    "广州": "广州：小雨，22~28℃，南风 2 级。",
    "深圳": "深圳：阴，23~29℃，微风。",
}

def _eval_math(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_math(node.body)
    if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
        if isinstance(node.value, (int, float)):
            return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _eval_math(node.left), _eval_math(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ValueError("除数不能为 0。")
        return _BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
        return _UNARYOPS[type(node.op)](_eval_math(node.operand))
    raise ValueError("只支持数字、四则运算（+ - * /）和括号。")

def calculator(expression: str) -> str:
    """计算只含数字、+ - * / 和括号的算式，不执行任意代码。"""
    text = expression.strip()
    if not text:
        raise ValueError("算式不能为空。")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError("算式格式不正确。") from exc
    result = _eval_math(tree)
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(result)

def search(query: str) -> str:
    """模拟搜索：按关键词返回预置结果。"""
    keyword = query.strip().lower()
    if not keyword:
        raise ValueError("搜索关键词不能为空。")
    results = [text for key, text in _MOCK_SEARCH.items() if key in keyword or keyword in key]
    if not results:
        return f"没有找到与“{query.strip()}”相关的模拟搜索结果。"
    return "\n".join(f"- {item}" for item in results)

def weather(city: str) -> str:
    """模拟天气：按城市返回预置天气数据。"""
    name = city.strip()
    if not name:
        raise ValueError("城市不能为空。")
    key = name.removesuffix("市")
    if key in _MOCK_WEATHER:
        return _MOCK_WEATHER[key]
    return f"暂无“{name}”的模拟天气数据，目前支持：北京、上海、广州、深圳。"

def todo(action: str, text: str | None = None, session: Any | None = None) -> str:
    """待办操作：add 添加，list 查看；数据读写 session.todos。"""
    if session is None or not hasattr(session, "todos"):
        raise ValueError("缺少会话的待办列表（session.todos）。")
    action_name = action.strip().lower()
    if action_name == "add":
        item = (text or "").strip()
        if not item:
            raise ValueError("添加待办时必须提供 text。")
        session.todos.append(item)
        return f"已添加待办：{item}（当前共 {len(session.todos)} 条）"
    if action_name == "list":
        if not session.todos:
            return "当前没有待办。"
        return "当前待办：\n" + "\n".join(f"{i}. {item}" for i, item in enumerate(session.todos, start=1))
    raise ValueError("action 只能是 add 或 list。")

def _schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}

def _validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> None:
    properties = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in arguments or arguments[key] is None:
            raise ValueError(f"缺少必填参数：{key}。")
    if schema.get("additionalProperties") is False:
        extra = set(arguments) - set(properties)
        if extra:
            raise ValueError(f"存在未知参数：{', '.join(sorted(extra))}。")
    for key, value in arguments.items():
        prop = properties.get(key)
        if prop is None:
            continue
        expected = prop.get("type")
        if expected in _TYPE_MAP:
            expected_types = _TYPE_MAP[expected]
            if expected in ("integer", "number") and isinstance(value, bool):
                raise ValueError(f"参数 {key} 应为 {expected} 类型。")
            if not isinstance(value, expected_types):
                raise ValueError(f"参数 {key} 应为 {expected} 类型。")
        if "enum" in prop and value not in prop["enum"]:
            allowed = ", ".join(map(str, prop["enum"]))
            raise ValueError(f"参数 {key} 只能是以下值之一：{allowed}。")


class ToolRegistry:
    """登记、导出说明书并执行工具。"""

    def __init__(self) -> None:
        self._tools: dict[str, dict[str, Any]] = {}
        self.register(
            "calculator", "计算只含数字、加减乘除和括号的数学算式。",
            _schema({"expression": {"type": "string", "description": "算式，例如 (1+2)*3"}}, ["expression"]),
            calculator,
        )
        self.register(
            "search", "模拟搜索，根据关键词返回预置资料。",
            _schema({"query": {"type": "string", "description": "搜索关键词"}}, ["query"]),
            search,
        )
        self.register(
            "weather", "查询指定城市的天气（模拟数据）。",
            _schema({"city": {"type": "string", "description": "城市名，例如 北京"}}, ["city"]),
            weather,
        )
        self.register(
            "todo", "管理当前会话的待办事项：add 添加，list 查看。",
            _schema(
                {
                    "action": {"type": "string", "enum": ["add", "list"], "description": "add 添加待办，list 查看待办"},
                    "text": {"type": "string", "description": "待办内容，add 时必填"},
                },
                ["action"],
            ),
            todo,
            accepts_session=True,
        )

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        func: Callable[..., str],
        accepts_session: bool = False,
    ) -> None:
        if name in self._tools:
            raise ValueError(f"工具已注册：{name}")
        self._tools[name] = {
            "description": description,
            "parameters": parameters,
            "func": func,
            "accepts_session": accepts_session,
        }

    def schemas(self) -> list[dict[str, Any]]:
        """返回可传给模型的全部工具说明书。"""
        return [
            build_tool_schema(name, entry["description"], entry["parameters"])
            for name, entry in self._tools.items()
        ]

    def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        session: Any | None = None,
    ) -> str:
        """校验参数并执行工具；任何失败都转成可读的字符串结果。"""
        entry = self._tools.get(name)
        if entry is None:
            return f"工具执行失败：不存在名为 {name} 的工具。"
        if arguments is None:
            arguments = {}
        try:
            if not isinstance(arguments, dict):
                raise ValueError("参数必须是 JSON 对象。")
            _validate_arguments(entry["parameters"], arguments)
            if entry["accepts_session"]:
                return str(entry["func"](**arguments, session=session))
            return str(entry["func"](**arguments))
        except Exception as exc:
            message = str(exc) or exc.__class__.__name__
            return f"工具执行失败：{message}"
