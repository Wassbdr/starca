"""Python 3.9 is supported, and evaluates `X | None` in an annotation as soon as it reads it."""

import ast
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _annotations(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
                if arg is not None:
                    yield arg.annotation
            yield node.returns
        elif isinstance(node, ast.AnnAssign):
            yield node.annotation


def test_union_annotations_are_postponed():
    if not (ROOT / ".git").exists():
        pytest.skip("needs the git checkout")
    tracked = subprocess.check_output(["git", "ls-files", "*.py"], cwd=ROOT, text=True)
    broken = []
    for name in tracked.splitlines():
        path = ROOT / name
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        postponed = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "__future__"
            and any(alias.name == "annotations" for alias in node.names)
            for node in tree.body
        )
        if not postponed:
            broken += [
                f"{name}:{annotation.lineno}"
                for annotation in _annotations(tree)
                if annotation is not None
                and any(
                    isinstance(part, ast.BinOp) and isinstance(part.op, ast.BitOr)
                    for part in ast.walk(annotation)
                )
            ]
    assert not broken, f"add `from __future__ import annotations`: {broken}"
