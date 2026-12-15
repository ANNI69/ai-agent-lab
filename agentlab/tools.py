from __future__ import annotations

import ast
import operator

from agentlab.rag import DOCS_DIR, similarity_search

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculate(expression: str) -> str:
    try:
        result = _eval_node(ast.parse(expression, mode="eval"))
    except (ValueError, SyntaxError, TypeError, ZeroDivisionError) as exc:
        return f"Error: could not evaluate expression ({exc})"
    return f"{expression.strip()} = {result}"


def read_document(filename: str) -> str:
    filename = filename.replace("\\", "/")
    base = DOCS_DIR.resolve()
    target = (base / filename).resolve()
    if target != base and base not in target.parents:
        return "Error: access outside the knowledge base is not allowed."
    if not target.is_file():
        available = ", ".join(sorted(p.name for p in base.glob("*.md")))
        return f"Error: no document named '{filename}'. Available: {available}"
    return target.read_text(encoding="utf-8")


def search_docs(query: str) -> str:
    hits = similarity_search(query)
    if not hits:
        return "No relevant chunks found."
    blocks = []
    for i, hit in enumerate(hits, 1):
        blocks.append(f"[{i}] source: {hit['source']}\n{hit['text']}")
    return "\n\n".join(blocks)


TOOLS = [search_docs, read_document, calculate]
