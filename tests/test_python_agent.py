"""Focused safety tests for the local Python coding agent."""
from __future__ import annotations
import tempfile
from pathlib import Path
from coding.python_agent import SafeTerminal, PythonAgent

def test_terminal_allowlist():
    with tempfile.TemporaryDirectory() as d:
        t = SafeTerminal(Path(d))
        assert t.validate("python --version")
        assert t.validate("python -m compileall .")
        assert t.validate("python main.py --selftest")
        for cmd in ("python script.py", "python -c print(1)", "python -m pip install x",
                    "git reset --hard", "python --version && whoami", "del file.txt"):
            try:
                t.validate(cmd)
                raise AssertionError(f"unsafe command accepted: {cmd}")
            except PermissionError:
                pass

def test_agent_context_and_path_validation():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "main.py").write_text("print('hi')", encoding="utf-8")
        agent = PythonAgent(root, root / "backups", {"internet_enabled": False})
        assert "main.py" in agent.project_context()
        from coding.code_reader import resolve_inside
        for bad in ("../outside.py", "/tmp/outside.py"):
            try:
                resolve_inside(root, root / bad)
                raise AssertionError(f"unsafe path accepted: {bad}")
            except PermissionError:
                pass

def test_command_history_is_persisted():
    with tempfile.TemporaryDirectory() as d:
        t = SafeTerminal(Path(d))
        report = t.run("python --version")
        assert report["returncode"] == 0
        assert len(t.history()) == 1
