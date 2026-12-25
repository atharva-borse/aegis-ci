import ast
import re
from pathlib import Path

from agent.tools import SKIP_DIRS

MAX_FILE_CHARS = 80_000
MAX_REPO_PY_FILES = 5_000
MAX_REPO_FILE_CHARS = 1_000_000

BLOCKED_IMPORTS = {
    "os",
    "subprocess",
    "shutil",
    "socket",
    "ctypes",
    "importlib",
    "builtins",
    "pickle",
    "multiprocessing",
    "signal",
}

BLOCKED_CALLS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
}

BLOCKED_ATTRS = {
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__import__",
    "__code__",
    "__closure__",
}


def _scan_ast(
    tree: ast.AST,
    filename: str,
    *,
    blocked_imports: set[str],
    blocked_calls: set[str],
) -> str | None:
    """Inspect a parsed AST for blocked imports, calls, and dangerous attributes."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_mod = alias.name.split(".")[0]
                if top_mod in blocked_imports:
                    return f"Blocked dangerous import '{alias.name}' in {filename}."
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top_mod = mod.split(".")[0]
            if top_mod in blocked_imports:
                return f"Blocked dangerous import from '{mod}' in {filename}."
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in blocked_calls:
                return f"Blocked dangerous call '{node.func.id}()' in {filename}."
            if isinstance(node.func, ast.Attribute):
                is_re_compile = (
                    node.func.attr == "compile"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "re"
                )
                if not is_re_compile and node.func.attr in (blocked_calls | BLOCKED_ATTRS):
                    return f"Blocked dangerous call '.{node.func.attr}()' in {filename}."
        elif isinstance(node, ast.Name):
            if node.id in blocked_calls:
                return f"Blocked dangerous builtin '{node.id}' in {filename}."
        elif isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_ATTRS:
                return f"Blocked dangerous attribute '.{node.attr}' in {filename}."
    return None


def _scan_unparseable_code(
    source: str,
    filename: str,
    *,
    blocked_imports: set[str],
    blocked_calls: set[str],
) -> str | None:
    """Fallback token check when user source code has a SyntaxError."""
    for match in re.finditer(
        r"^\s*(?:import|from)\s+([A-Za-z_][A-Za-z0-9_]*)",
        source,
        flags=re.MULTILINE,
    ):
        if match.group(1) in blocked_imports:
            return f"Blocked dangerous import '{match.group(1)}' in {filename}."

    blocked_tokens = sorted(blocked_calls | BLOCKED_ATTRS)
    pattern = r"\b(" + "|".join(re.escape(tok) for tok in blocked_tokens) + r")\b"
    token_match = re.search(pattern, source)
    if token_match:
        return f"Blocked dangerous identifier '{token_match.group(1)}' in {filename}."
    return None


def validate_custom_code(code: str, tests: str | None = None) -> tuple[bool, str]:
    """Validate pasted single-file Python code and optional pytest suite."""
    if not code or not code.strip():
        return False, "solution.py cannot be empty."

    if len(code) > MAX_FILE_CHARS:
        return (
            False,
            f"solution.py exceeds the {MAX_FILE_CHARS:,}-character limit ({len(code):,} chars).",
        )

    try:
        code_tree = ast.parse(code)
    except SyntaxError:
        fallback_violation = _scan_unparseable_code(
            code,
            "solution.py",
            blocked_imports=BLOCKED_IMPORTS,
            blocked_calls=BLOCKED_CALLS,
        )
        if fallback_violation:
            return False, fallback_violation
    else:
        code_violation = _scan_ast(
            code_tree,
            "solution.py",
            blocked_imports=BLOCKED_IMPORTS,
            blocked_calls=BLOCKED_CALLS,
        )
        if code_violation:
            return False, code_violation

    if tests and tests.strip():
        if len(tests) > MAX_FILE_CHARS:
            return (
                False,
                f"test_solution.py exceeds the {MAX_FILE_CHARS:,}-character limit ({len(tests):,} chars).",
            )
        try:
            tests_tree = ast.parse(tests)
        except SyntaxError as exc:
            return False, f"SyntaxError in test_solution.py (line {exc.lineno}): {exc.msg}"

        test_violation = _scan_ast(
            tests_tree,
            "test_solution.py",
            blocked_imports=BLOCKED_IMPORTS,
            blocked_calls=BLOCKED_CALLS,
        )
        if test_violation:
            return False, test_violation

    return True, "OK"


def validate_workspace_files(repo_dir: str | Path) -> tuple[bool, str]:
    """Validate structural safety and resource limits for multi-file repos, ZIPs, and GitHub URLs.

    Allows real-world standard library imports inside full repositories while relying on
    isolated temporary workspaces, stripped API secrets, and subprocess timeouts.
    """
    root = Path(repo_dir).resolve()
    py_files = [
        p
        for p in sorted(root.rglob("*.py"))
        if not any(part in SKIP_DIRS for part in p.parts)
    ]
    if not py_files:
        return False, "No Python (.py) files found in the submitted repository."
    if len(py_files) > MAX_REPO_PY_FILES:
        return (
            False,
            f"Repository exceeds {MAX_REPO_PY_FILES:,} Python files ({len(py_files):,} found).",
        )

    for path in py_files:
        rel = path.relative_to(root).as_posix()
        try:
            content = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            return False, f"File '{rel}' is not valid UTF-8 text."
        if len(content) > MAX_REPO_FILE_CHARS:
            return (
                False,
                f"File '{rel}' exceeds {MAX_REPO_FILE_CHARS:,} characters.",
            )

    return True, "OK"
