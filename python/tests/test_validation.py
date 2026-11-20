"""Check CPU/CUDA evidence accounting using only the standard library."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("ne_validation", Path(__file__).resolve().parents[1] / "ne_validation.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class CoverageTests(unittest.TestCase):
    def inspect(self, body, **options):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "tests.xml"
            file.write_text("<testsuites><testsuite>"+body+"</testsuite></testsuites>", encoding="utf-8")
            return module.pytest_coverage(file, **options)

    def test_cpu_scope_keeps_expected_cuda_omissions_visible(self):
        result = self.inspect('<testcase name="cpu"/><testcase name="test_mgplvm_cuda">'
                              '<skipped message="CUDA hardware/runtime unavailable"/></testcase>')
        self.assertEqual((result["total"], result["passed"], result["skippedCount"]), (2, 1, 1))
        self.assertIn("not validated", result["scope"])

    def test_missing_package_is_not_an_allowed_cuda_skip(self):
        with self.assertRaises(ValueError):
            self.inspect('<testcase name="test_mgplvm_cuda"><skipped message="Optional PyTorch absent"/></testcase>')

    def test_other_skips_are_rejected(self):
        with self.assertRaises(ValueError):
            self.inspect('<testcase name="cpu"><skipped message="CUDA hardware/runtime unavailable"/></testcase>')

    def test_required_or_available_cuda_cannot_be_skipped(self):
        body = '<testcase name="test_mgplvm_cuda"><skipped message="CUDA hardware/runtime unavailable"/></testcase>'
        for options in [dict(cuda_available=True), dict(require_cuda=True)]:
            with self.assertRaises(ValueError):
                self.inspect(body, **options)

    def test_failures_and_empty_reports_are_rejected(self):
        for body in ["", '<testcase name="cpu"><failure/></testcase>']:
            with self.assertRaises(ValueError):
                self.inspect(body)

    def test_complete_gpu_scope(self):
        result = self.inspect('<testcase name="cpu"/><testcase name="test_mgplvm_cuda"/>',
                              cuda_available=True, require_cuda=True)
        self.assertEqual(result["passed"], 2)
        self.assertEqual(result["scope"], "CPU and CUDA")

    def test_filtering_required_cases_cannot_pass(self):
        with self.assertRaisesRegex(ValueError, "omitted required tests"):
            self.inspect('<testcase name="cpu"/>', required_tests={"cpu", "heldout"})

    def test_complete_required_cases_pass(self):
        result = self.inspect('<testcase name="cpu"/><testcase name="heldout"/>', required_tests={"cpu", "heldout"})
        self.assertEqual(result["passed"], 2)


if __name__ == "__main__":
    unittest.main()
