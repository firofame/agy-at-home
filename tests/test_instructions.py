"""Tests for loading ~/agent-memory/AGENTS.md into MCPServer instructions.

Run: server/.venv/bin/python -m unittest tests.test_instructions -v
"""
import importlib.util
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

_HAS_SERVER_DEPS = (
    importlib.util.find_spec("pydantic") is not None
    and importlib.util.find_spec("mcp") is not None
)


def _load_server(workspace: str, state_dir: str, home: str, access: str = "full"):
    env = {
        "PUBLIC_URL": "https://example.test",
        "WORKSPACE": workspace,
        "STATE_DIR": state_dir,
        "ACCESS": access,
        "HOME": home,
    }
    spec = importlib.util.spec_from_file_location(
        f"agy_server_instr_test_{time.time_ns()}",
        Path(__file__).resolve().parent.parent / "server" / "server.py",
    )
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(os.environ, env, clear=False):
        spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(_HAS_SERVER_DEPS, "server dependencies (mcp/pydantic) not installed")
class InstructionsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.workspace = os.path.join(self.tmp.name, "ws")
        self.state_dir = os.path.join(self.tmp.name, "state")
        self.home = os.path.join(self.tmp.name, "home")
        os.makedirs(self.workspace)
        os.makedirs(self.state_dir)
        os.makedirs(self.home)

    def _agents_path(self) -> Path:
        return Path(self.home) / "agent-memory" / "AGENTS.md"

    def test_appends_agents_md_in_full_mode(self):
        p = self._agents_path()
        p.parent.mkdir(parents=True)
        p.write_text("\n- Keep replies short.\n\n", encoding="utf-8")
        mod = _load_server(self.workspace, self.state_dir, self.home, access="full")
        self.assertIn("You have full access to this Linux machine", mod.mcp.instructions)
        self.assertTrue(mod.mcp.instructions.endswith("\n\n# AGENTS.md\n\n- Keep replies short."))

    def test_missing_agents_md_falls_back(self):
        mod = _load_server(self.workspace, self.state_dir, self.home, access="full")
        self.assertIn("You have full access to this Linux machine", mod.mcp.instructions)
        self.assertNotIn("AGENTS.md", mod.mcp.instructions)

    def test_empty_agents_md_falls_back(self):
        p = self._agents_path()
        p.parent.mkdir(parents=True)
        p.write_text("   \n\t\n", encoding="utf-8")
        mod = _load_server(self.workspace, self.state_dir, self.home, access="full")
        self.assertNotIn("AGENTS.md", mod.mcp.instructions)

    def test_unreadable_or_bad_utf8_agents_md_falls_back(self):
        p = self._agents_path()
        p.parent.mkdir(parents=True)
        p.write_bytes(b"\xff\xfe\x00")
        mod = _load_server(self.workspace, self.state_dir, self.home, access="full")
        self.assertNotIn("AGENTS.md", mod.mcp.instructions)

        with mock.patch.object(Path, "read_text", side_effect=PermissionError("denied")):
            with mock.patch.dict(os.environ, {"HOME": self.home}, clear=False):
                instr = mod._load_instructions()
        self.assertNotIn("AGENTS.md", instr)

    def test_sandbox_mode_does_not_load_host_agents_md(self):
        p = self._agents_path()
        p.parent.mkdir(parents=True)
        p.write_text("- Secret host rule.\n", encoding="utf-8")
        mod = _load_server(self.workspace, self.state_dir, self.home, access="sandbox")
        self.assertIn("/workspace", mod.mcp.instructions)
        self.assertNotIn("Secret host rule", mod.mcp.instructions)
        self.assertNotIn("AGENTS.md", mod.mcp.instructions)


if __name__ == "__main__":
    unittest.main()
