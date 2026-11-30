"""Privacy regression tests for optional vision capture permissions."""
import ast
from pathlib import Path


def _tool_permissions():
    source = Path(__file__).resolve().parents[1] / "jarvis" / "plugins" / "vision_tools_optional.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    found = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call):
                continue
            func = decorator.func
            if not isinstance(func, ast.Name) or func.id != "tool":
                continue
            keywords = {kw.arg: kw.value for kw in decorator.keywords}
            name = keywords.get("name")
            permission = keywords.get("permission")
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                if isinstance(permission, ast.Attribute):
                    found[name.value] = permission.attr
    return found


def test_webcam_capture_requires_dangerous_confirmation():
    permissions = _tool_permissions()
    assert permissions["webcam_snapshot"] == "DANGEROUS"
    assert permissions["webcam_see"] == "DANGEROUS"


def test_non_capture_operations_remain_read_only_or_confirmed():
    permissions = _tool_permissions()
    assert permissions["webcam_status"] == "SAFE"
    assert permissions["ocr_image"] == "SAFE"
    assert permissions["screenshot"] == "CAUTION"
    assert permissions["screen_ocr"] == "CAUTION"
