"""Bootstrap tests run without the scientific stack or network access."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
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

    def test_torch_selection_uses_project_pin_and_official_index(self):
        spec = bootstrap.torch_spec("numpy==2.2.1\ntorch==2.6.0\n", "cu124")
        command = bootstrap.torch_install_command("env/python", spec)
        self.assertIn("torch==2.6.0", command)
        self.assertIn("--force-reinstall", command)
        self.assertNotIn("--no-deps", command)
        self.assertEqual(command[-1], "https://download.pytorch.org/whl/cu124")
        self.assertIsNone(bootstrap.torch_spec("", "default"))

    def test_ambiguous_or_build_specific_torch_pins_are_rejected(self):
        for requirements in ["", "torch==2.6.0\ntorch==2.7.0\n", "torch==2.6.0+cpu\n"]:
            with self.assertRaises(ValueError):
                bootstrap.torch_spec(requirements, "cu124")
        with self.assertRaises(ValueError):
            bootstrap.torch_spec("torch==2.6.0\n", "unknown")

    def test_cpu_build_is_replaced_when_cuda_is_requested(self):
        spec = bootstrap.torch_spec("torch==2.6.0\n", "cu124")
        with mock.patch.object(subprocess, "run", return_value=SimpleNamespace(
                returncode=0, stdout="2.6.0+cpu\n")) as run:
            bootstrap.install_selected_torch("env/python", spec)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(run.call_args.args[0], bootstrap.torch_install_command("env/python", spec))

    def test_matching_torch_build_is_not_reinstalled(self):
        spec = bootstrap.torch_spec("torch==2.6.0\n", "cu124")
        with mock.patch.object(subprocess, "run", return_value=SimpleNamespace(
                returncode=0, stdout="2.6.0+cu124\n")) as run:
            bootstrap.install_selected_torch("env/python", spec)
            self.assertEqual(run.call_count, 1)

    def test_cuda_requires_matching_runtime_and_working_device(self):
        fake = SimpleNamespace(__version__="2.6.0+cu124", version=SimpleNamespace(cuda=None),
                               cuda=SimpleNamespace(is_available=lambda: False, synchronize=mock.Mock()),
                               ones=mock.Mock(return_value=1))
        with mock.patch.dict(sys.modules, {"torch": fake}):
            with self.assertRaisesRegex(RuntimeError, "installed CUDA runtime is none"):
                bootstrap.verify_torch_selection("cu124")
            fake.version.cuda = "12.4"
            with self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
                bootstrap.verify_torch_selection("cu124")
            fake.ones.assert_not_called()
            fake.cuda.is_available = lambda: True
            result = bootstrap.verify_torch_selection("cu124")
            fake.ones.assert_called_once_with(1, device="cuda")
            fake.cuda.synchronize.assert_called_once()
            self.assertTrue(result["cudaAvailable"])

    def test_cpu_request_rejects_cuda_runtime(self):
        fake = SimpleNamespace(version=SimpleNamespace(cuda="12.4"))
        with mock.patch.dict(sys.modules, {"torch": fake}):
            with self.assertRaisesRegex(RuntimeError, "CPU Torch was requested"):
                bootstrap.verify_torch_selection("cpu")

    def test_torch_check_mode_never_installs_or_changes_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            environment = Path(folder) / "env"
            target = bootstrap.environment_python(environment)
            target.parent.mkdir(parents=True)
            target.write_text("fixture interpreter")
            requirements = Path(folder) / "requirements.txt"
            requirements.write_text("torch==2.6.0\n")
            args = argparse.Namespace(environment=environment, requirements=[requirements], action="check",
                                      backend_dir="", verify_gpfa=False, torch_backend="cu124")
            def checked(command, **kwargs):
                self.assertIn("verify", command)
                self.assertEqual(command[command.index("--torch-backend")+1], "cu124")
                Path(command[command.index("--report")+1]).write_text(json.dumps({"interpreter": {}}))
                return SimpleNamespace(returncode=0)
            with mock.patch.object(subprocess, "run", side_effect=checked):
                result = bootstrap.prepare(args)
            self.assertTrue(result["ready"])
            self.assertEqual(target.read_text(), "fixture interpreter")
            self.assertFalse((environment / "ne-installation.json").exists())
            self.assertFalse((environment / "requirements-resolved.txt").exists())


if __name__ == "__main__":
    unittest.main()
