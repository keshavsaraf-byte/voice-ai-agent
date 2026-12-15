import ast
import math
import operator as op

_ALLOWED_BINOPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv,
    ast.Pow: op.pow,
    ast.Mod: op.mod,
}
_ALLOWED_UNARYOPS = {
    ast.USub: op.neg,
    ast.UAdd: op.pos,
}
_ALLOWED_FUNCS = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "pow": pow,
    "min": min,
    "max": max,
}
_ALLOWED_NAMES = {
    "pi": math.pi,
    "e": math.e,
}


def calculate(expression: str):
    """Safely evaluate arithmetic and basic math expressions using AST parsing."""
    cleaned = expression.strip().replace("^", "**")
    if not cleaned:
        raise ValueError("Expression cannot be empty.")

    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in _ALLOWED_NAMES:
            return _ALLOWED_NAMES[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent is too large.")
            return _ALLOWED_BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
            return _ALLOWED_UNARYOPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
            if node.keywords:
                raise ValueError("Keyword arguments are not supported.")
            args = [_eval(arg) for arg in node.args]
            if node.func.id == "pow" and len(args) >= 2 and abs(args[1]) > 1000:
                raise ValueError("Exponent is too large.")
            return _ALLOWED_FUNCS[node.func.id](*args)
        raise ValueError("Only basic arithmetic and math functions are supported.")

    result = _eval(ast.parse(cleaned, mode="eval").body)
    if isinstance(result, float) and result.is_integer():
        return int(result)
    return result
