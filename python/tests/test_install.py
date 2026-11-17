"""Bootstrap tests run without the scientific stack or network access."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "ne_install.py"
spec = importlib.util.spec_from_file_location("ne_install", SCRIPT)
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)


class BootstrapTests(unittest.TestCase):
    def test_archive_keeps_commit_and_needs_no_git(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "requirements.txt"
            commit = "a" * 40
            file.write_text(f"numpy==2.2.1\npackage @ git+https://github.com/owner/project.git@{commit}\n")
            resolved, digest = bootstrap.resolve_requirements([file])
            self.assertIn(f"package @ https://github.com/owner/project/archive/{commit}.zip", resolved)
            self.assertEqual(len(digest), 64)
            file.write_text("numpy==2.2.2\n")
            self.assertNotEqual(digest, bootstrap.resolve_requirements([file])[1])

    def test_existing_unowned_environment_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "user-file.txt"
            file.write_text("preserve this")
            args = argparse.Namespace(environment=folder, requirements=[], action="install")
            with self.assertRaisesRegex(RuntimeError, "unmarked"):
                bootstrap.prepare(args)
            self.assertEqual(file.read_text(), "preserve this")
            self.assertEqual(len(list(Path(folder).iterdir())), 1)

    def test_probe_is_structured(self):
        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder) / "probe.json"
            subprocess.run([sys.executable, str(SCRIPT), "probe", "--report", str(report)], check=True)
            info = json.loads(report.read_text())
            self.assertEqual(info["implementation"], "CPython")
            self.assertEqual(info["minor"], f"{sys.version_info.major}.{sys.version_info.minor}")
            self.assertTrue(Path(info["executable"]).is_file())

    def test_check_missing_environment_cannot_create_it(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "absent"
            args = argparse.Namespace(environment=target, requirements=[], action="check")
            with self.assertRaisesRegex(RuntimeError, "not found"):
                bootstrap.prepare(args)
            self.assertFalse(target.exists())

    def test_exact_pin_mismatch_is_rejected(self):
        with mock.patch.object(subprocess, "run"), mock.patch.object(
                bootstrap.importlib.metadata, "version", return_value="2.3.0"):
            with self.assertRaisesRegex(RuntimeError, "expected 2.2.1"):
                bootstrap.check_environment("numpy==2.2.1\n", "", False)

    def test_cuda_suffix_satisfies_public_pin(self):
        with mock.patch.object(bootstrap, "probe", return_value={}), mock.patch.object(subprocess, "run"), mock.patch.object(
                bootstrap.importlib.metadata, "version", return_value="2.6.0+cu124"):
            info = bootstrap.check_environment("torch==2.6.0\n", "", False)
            self.assertIn("interpreter", info)


if __name__ == "__main__":
    unittest.main()
