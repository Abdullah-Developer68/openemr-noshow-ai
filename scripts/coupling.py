"""Fan-in / fan-out between project modules, from the import statements (static, no execution)."""

import ast
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("noshow", "config")


def module_name(path: Path) -> str:
    return ".".join(path.relative_to(ROOT).with_suffix("").parts)


def imported_modules(path: Path, names: set[str]) -> set[str]:
    """Handles both `from pkg.mod import x` and `from pkg import mod`."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            candidates = {node.module} | {f"{node.module}.{a.name}" for a in node.names}
            found |= candidates & names
    return found


def main() -> None:
    files = [p for pkg in PACKAGES for p in (ROOT / pkg).rglob("*.py") if p.name != "__init__.py"]
    names = {module_name(p) for p in files}
    fan_out: dict[str, set[str]] = defaultdict(set)
    fan_in: dict[str, set[str]] = defaultdict(set)
    for path in files:
        src = module_name(path)
        fan_out[src] = imported_modules(path, names)
        for target in fan_out[src]:
            fan_in[target].add(src)
    print(f"{'module':40} {'fan-in':>6} {'fan-out':>7}  instability")
    for name in sorted(names):
        i, o = len(fan_in[name]), len(fan_out[name])
        inst = o / (i + o) if i + o else 0.0
        print(f"{name:40} {i:>6} {o:>7}  {inst:.2f}")


if __name__ == "__main__":
    main()
