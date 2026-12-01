#!/usr/bin/env python3
"""Local HTTP release tests for install.sh and install.ps1."""

import hashlib
import http.server
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest


REPO = Path(__file__).resolve().parents[1]
ASSET_BY_KIND = {
    "shell": "pipr-test-asset",
    "powershell": "pipr-windows-x86_64.exe",
}


def detect_kind():
    override = os.environ.get("PIPR_INSTALLER_KIND")
    if override:
        return override
    if os.name == "nt" or os.environ.get("MSYSTEM"):
        return "powershell"
    return "shell"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def windows_path(path):
    text = str(path)
    if shutil.which("cygpath"):
        return subprocess.check_output(["cygpath", "-w", text], text=True).strip()
    return text


class InstallerTests(unittest.TestCase):
    def run_server_case(self, tamper=False, missing_checksum_line=False):
        kind = detect_kind()
        asset = "pipr-windows-x86_64.exe" if kind == "powershell" else None
        with tempfile.TemporaryDirectory(prefix="pipr-installer-test-") as temp:
            root = Path(temp)
            release = root / "release"
            release.mkdir()
            payload = b"pipr mock release binary\n" if kind == "powershell" else b"#!/bin/sh\nexit 0\n"
            if kind == "shell":
                system = subprocess.check_output(["uname", "-s"], text=True).strip()
                machine = subprocess.check_output(["uname", "-m"], text=True).strip()
                if system == "Darwin" and machine == "arm64":
                    asset = "pipr-macos-arm64"
                elif system == "Linux" and machine in {"x86_64", "amd64"}:
                    asset = "pipr-linux-x86_64"
                else:
                    self.skipTest(f"unsupported shell installer test platform {system}/{machine}")
            assert asset is not None
            (release / asset).write_bytes(payload)
            lines = []
            for name in ["pipr-macos-arm64", "pipr-linux-x86_64", "pipr-macos-arm64.dmg", "pipr-windows-x86_64.exe"]:
                digest = sha256((release / asset).read_bytes() if name == asset else b"other")
                if tamper and name == asset:
                    digest = "0" * 64
                if missing_checksum_line and name == asset:
                    continue
                lines.append(f"{digest}  {name}\n")
            (release / "SHA256SUMS.txt").write_text("".join(lines), encoding="ascii")

            class Handler(http.server.SimpleHTTPRequestHandler):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, directory=str(release), **kwargs)

                def log_message(self, fmt, *args):
                    pass

            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base_url = f"http://127.0.0.1:{server.server_port}"
                install_dir = root / "installed"
                env = os.environ.copy()
                env["PIPR_RELEASE_BASE_URL"] = base_url
                env["PIPR_VERSION"] = "0.6.0"
                env["PIPR_INSTALL_DIR"] = windows_path(install_dir) if kind == "powershell" else str(install_dir)
                if kind == "powershell":
                    script = windows_path(REPO / "install.ps1")
                    cmd = [
                        "powershell.exe" if os.environ.get("MSYSTEM") else "powershell",
                        "-NoProfile",
                        "-ExecutionPolicy",
                        "Bypass",
                        "-File",
                        script,
                    ]
                else:
                    cmd = ["/bin/sh", str(REPO / "install.sh")]
                proc = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                target_name = "pipr.exe" if kind == "powershell" else "pipr"
                target = install_dir / target_name
                return proc, target.read_bytes() if target.is_file() else None, payload
            finally:
                server.shutdown()
                thread.join(timeout=5)
                server.server_close()

    def test_happy_path_installs_verified_binary(self):
        proc, installed, payload = self.run_server_case()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(installed, payload)
        self.assertIn("verified sha256", proc.stdout)

    def test_tampered_checksum_fails_closed(self):
        proc, installed, _payload = self.run_server_case(tamper=True)
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("SHA-256 verification failed", proc.stderr)
        self.assertIsNone(installed)

    def test_missing_checksum_line_fails_closed(self):
        proc, installed, _payload = self.run_server_case(missing_checksum_line=True)
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("does not contain exactly one", proc.stderr)
        self.assertIsNone(installed)


if __name__ == "__main__":
    unittest.main()
