"""Tests for /upload/{token}, login error headers, oauth.json recovery, and temp cleanup.

Run: server/.venv/bin/python -m unittest tests.test_upload -v
"""
import asyncio
import importlib.util
import json
import os
import shutil
import stat
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

_HAS_SERVER_DEPS = (
    importlib.util.find_spec("pydantic") is not None
    and importlib.util.find_spec("mcp") is not None
)


def _load_server(workspace: str, state_dir: str, access: str = "sandbox"):
    env = {
        "PUBLIC_URL": "https://example.test",
        "WORKSPACE": workspace,
        "STATE_DIR": state_dir,
        "ACCESS": access,
    }
    spec = importlib.util.spec_from_file_location(
        f"agy_server_test_{time.time_ns()}",
        Path(__file__).resolve().parent.parent / "server" / "server.py",
    )
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(os.environ, env, clear=False):
        spec.loader.exec_module(mod)
    return mod


class _FakeRequest:
    def __init__(self, *, token="", body=b"", headers=None, method="PUT", query_params=None, form=None):
        self.path_params = {"token": token}
        self._body = body
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}
        self.method = method
        self.query_params = query_params or {}
        self._form = form or {}

    async def stream(self):
        if self._body:
            yield self._body

    async def form(self):
        return self._form


@unittest.skipUnless(_HAS_SERVER_DEPS, "server dependencies (mcp/pydantic) not installed")
class UploadHardeningTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.workspace = os.path.join(self.tmp.name, "ws")
        self.state_dir = os.path.join(self.tmp.name, "state")
        os.makedirs(self.workspace)
        os.makedirs(self.state_dir)
        self.mod = _load_server(self.workspace, self.state_dir, access="sandbox")

    def _register_upload(self, rel_path: str, max_mb: int = 10) -> str:
        info = json.loads(self.mod.create_upload_url(rel_path, max_mb=max_mb))
        return info["upload_url"].rsplit("/", 1)[1]

    def test_upload_root_and_denied_in_sandbox_mode(self):
        self.assertEqual(self.mod.UPLOAD_ROOT, os.path.realpath(self.workspace))
        self.assertIn(os.path.realpath(str(self.mod.HERE)), self.mod.UPLOAD_DENIED)

    def test_invalid_token_returns_404_without_activity_log(self):
        req = _FakeRequest(token="bogus-token", body=b"hello")
        with mock.patch.object(self.mod, "activity") as act:
            resp = asyncio.run(self.mod.upload_file(req))
        self.assertEqual(resp.status_code, 404)
        act.assert_not_called()

    def test_new_upload_defaults_to_0600_and_sanitizes_sandbox_path(self):
        token = self._register_upload("secret.bin")
        req = _FakeRequest(token=token, body=b"payload", headers={"content-length": "7"})
        resp = asyncio.run(self.mod.upload_file(req))
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.body)
        self.assertEqual(body["path"], "/workspace/secret.bin")
        self.assertNotIn(self.workspace, resp.body.decode())
        dest = os.path.join(self.workspace, "secret.bin")
        self.assertEqual(stat.S_IMODE(os.stat(dest).st_mode), 0o600)

    def test_overwrite_preserves_existing_file_mode(self):
        dest = os.path.join(self.workspace, "public.txt")
        Path(dest).write_bytes(b"old")
        os.chmod(dest, 0o644)
        token = self._register_upload("public.txt")
        req = _FakeRequest(token=token, body=b"new", headers={"content-length": "3"})
        resp = asyncio.run(self.mod.upload_file(req))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(stat.S_IMODE(os.stat(dest).st_mode), 0o644)
        self.assertEqual(Path(dest).read_bytes(), b"new")

    def test_multipart_upload_rejected_with_415(self):
        token = self._register_upload("form.bin")
        req = _FakeRequest(
            token=token,
            body=b"--b\r\n",
            headers={"content-type": "multipart/form-data; boundary=b"},
        )
        resp = asyncio.run(self.mod.upload_file(req))
        self.assertEqual(resp.status_code, 415)
        self.assertFalse(os.path.exists(os.path.join(self.workspace, "form.bin")))

    def test_concurrency_cap_returns_503(self):
        token = self._register_upload("capped.bin")
        for _ in range(self.mod.MAX_ACTIVE_UPLOADS):
            self.assertTrue(self.mod._upload_slots.acquire(blocking=False))
        try:
            req = _FakeRequest(token=token, body=b"x", headers={"content-length": "1"})
            resp = asyncio.run(self.mod.upload_file(req))
            self.assertEqual(resp.status_code, 503)
        finally:
            for _ in range(self.mod.MAX_ACTIVE_UPLOADS):
                self.mod._upload_slots.release()

    def test_insufficient_disk_space_returns_507(self):
        token = self._register_upload("big.bin")
        usage = shutil.disk_usage(self.workspace)._replace(free=1024)
        req = _FakeRequest(token=token, body=b"x", headers={"content-length": "1"})
        with mock.patch.object(self.mod.shutil, "disk_usage", return_value=usage):
            resp = asyncio.run(self.mod.upload_file(req))
        self.assertEqual(resp.status_code, 507)
        self.assertNotIn(self.workspace, resp.body.decode())

    def test_corrupt_and_empty_oauth_json_do_not_crash(self):
        for content in (b"", b"{not valid json", b"[]", b"\xff\xfe"):
            path = Path(self.state_dir) / "oauth.json"
            path.write_bytes(content)
            prov = self.mod.Provider(path)
            self.assertEqual(prov.clients, {})
            self.assertEqual(prov.access, {})
            self.assertEqual(prov.refresh, {})
            if content:
                backups = list(Path(self.state_dir).glob("oauth.json.corrupt-*"))
                self.assertTrue(backups, f"expected corrupt backup for {content!r}")
                self.assertEqual(backups[-1].read_bytes(), content)
                for b in backups:
                    b.unlink()

    def test_oauth_json_oserror_is_not_swallowed(self):
        path = Path(self.state_dir) / "oauth.json"
        path.write_text("{}")
        with mock.patch.object(Path, "read_text", side_effect=PermissionError("denied")):
            with self.assertRaises(PermissionError):
                self.mod.Provider(path)

    def test_fchmod_failure_closes_fd_and_unlinks_temp(self):
        dest = os.path.join(self.workspace, "existing.txt")
        Path(dest).write_bytes(b"old")
        os.chmod(dest, 0o644)
        closed_fds = []
        orig_close = os.close

        def tracking_close(fd):
            closed_fds.append(fd)
            return orig_close(fd)

        with mock.patch.object(self.mod.os, "fchmod", side_effect=OSError(1, "EPERM")), \
             mock.patch.object(self.mod.os, "close", side_effect=tracking_close):
            with self.assertRaises(OSError):
                self.mod._open_upload_temp(dest)

        self.assertGreaterEqual(len(closed_fds), 2)
        leftovers = [n for n in os.listdir(self.workspace) if n.startswith(".upload-")]
        self.assertEqual(leftovers, [])

    def test_login_error_responses_include_page_headers(self):
        resp_get = asyncio.run(self.mod.login(_FakeRequest(method="GET", query_params={"req": "missing"})))
        self.assertEqual(resp_get.status_code, 400)
        for k, v in self.mod.PAGE_HEADERS.items():
            self.assertEqual(resp_get.headers.get(k), v)

        resp_post = asyncio.run(self.mod.login(_FakeRequest(method="POST", form={"req": "missing"})))
        self.assertEqual(resp_post.status_code, 400)
        for k, v in self.mod.PAGE_HEADERS.items():
            self.assertEqual(resp_post.headers.get(k), v)

    def test_cleanup_stale_upload_temps_only_removes_old_matching_files(self):
        sub = Path(self.workspace) / "sub"
        sub.mkdir()
        stale = sub / ".upload-0123456789abcdef.tmp"
        fresh = sub / ".upload-fedcba9876543210.tmp"
        other = sub / ".upload-custom.tmp"
        for p in (stale, fresh, other):
            p.write_bytes(b"tmp")
        old_ts = time.time() - (self.mod.UPLOAD_TTL + 60)
        os.utime(stale, (old_ts, old_ts))
        os.utime(other, (old_ts, old_ts))

        removed = self.mod._cleanup_stale_upload_temps(self.workspace)
        self.assertEqual(removed, 1)
        self.assertFalse(stale.exists())
        self.assertTrue(fresh.exists())
        self.assertTrue(other.exists())


if __name__ == "__main__":
    unittest.main()
