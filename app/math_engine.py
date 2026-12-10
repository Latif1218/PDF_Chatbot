"""
Safe Python AST mathematical expression evaluator so arithmetic runs in Python, not the LLM.

Notebook Mapping:
- From Cell 27: AST-based safe_calculate() supporting arithmetic, powers, and math functions
"""

import ast
import math
import operator


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_FUNCS = {
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
}

_CONSTS = {"e": math.e, "pi": math.pi}


def _eval_node(node: ast.AST) -> float:
    """Recursively evaluate whitelisted AST nodes without using unsafe eval()."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval_node(arg) for arg in node.args])
    raise ValueError(f"Unsupported math expression element: {ast.dump(node)}")


def safe_calculate(expression: str) -> float:
    """Safely evaluate a mathematical expression in Python and return a float."""
    expr = expression.replace("×", "*").replace("−", "-").replace("^", "**").strip()
    if not expr:
        raise ValueError("Empty mathematical expression.")
    tree = ast.parse(expr, mode="eval")
    return float(_eval_node(tree.body))
