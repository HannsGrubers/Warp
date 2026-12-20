"""Check first-run setup with a synthetic wheel and a local-only cache."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("setup_runtime", SOURCE / "dev/runtime.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class SetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.package = self.root / "example.whl"
        with zipfile.ZipFile(self.package, "w") as wheel:
            wheel.writestr("module/__init__.py", "")
            wheel.writestr("module/code.py", "value = 5\n")
            wheel.writestr("test/fixture.py", "")
            wheel.writestr("example.pth", "")
        self.row = dict(
            group="app",
            name="example",
            filename=self.package.name,
            url="https://files.pythonhosted.org/packages/example.whl",
            bytes=self.package.stat().st_size,
            sha256=hashlib.sha256(self.package.read_bytes()).hexdigest(),
        )

    def test_offline_mode_never_falls_through_to_a_download(self):
        with patch.object(runtime.urllib.request, "urlopen") as request:
            self.assertEqual(runtime.obtain([self.row], self.root, True), [self.package])
            self.package.write_bytes(b"x" * self.row["bytes"])
            with self.assertRaisesRegex(ValueError, "damaged offline"):
                runtime.obtain([self.row], self.root, True)
            self.package.unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                runtime.obtain([self.row], self.root, True)
            request.assert_not_called()

    def test_installation_checks_bytes_again_and_leaves_existing_files_unchanged(self):
        folder = self.root / "installed"
        runtime.install_archive(self.row, self.package, folder)
        site = folder / "runtime/Lib/site-packages"
        self.assertTrue((site / "module/code.py").is_file())
        self.assertFalse((site / "example.pth").exists())
        self.assertFalse((site / "test").exists())
        (site / "module/code.py").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            runtime.install_archive(self.row, self.package, folder)
        self.assertEqual((site / "module/code.py").read_bytes(), b"changed")
        with self.assertRaisesRegex(ValueError, "Package changed"):
            runtime.install_archive(dict(self.row, sha256="0" * 64), self.package, folder)

    def test_members_are_confined_to_the_package(self):
        for name in (
            "../outside",
            "pkg/../../outside",
            r"pkg\escape",
            "/root",
            "image:stream",
            "file./a",
            "file /a",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                runtime.safe_member(name)

    def test_dependency_origins_are_fixed(self):
        for url in (
            "http://github.com/item.zip",
            "https://invalid.example.org/app.whl",
            "https://github.com/example.zip?extra=1",
            "https://github.com/a.exe",
        ):
            lock = self.root / "runtime.lock.json"
            lock.write_text(json.dumps([dict(self.row, url=url)]), encoding="utf8")
            with (
                self.subTest(url=url),
                patch.object(runtime, "LOCK", lock),
                self.assertRaises(ValueError),
            ):
                runtime.packages()

    def test_runtime_has_one_python_and_separate_package_groups(self):
        rows = runtime.packages()
        self.assertEqual(sum(r["group"] == "python" for r in rows), 1)
        self.assertEqual({r["group"] for r in rows}, set(runtime.DESTINATIONS))
        self.assertEqual({r["name"] for r in rows if r["group"] == "tool"}, {"colmap", "brush_app"})
        self.assertIsNone(runtime.member(dict(group="tool", name="colmap"), "bin/unit_test.exe"))
        self.assertEqual(
            runtime.member(
                dict(group="gpu", name="nvidia-cuda-nvrtc-cu12"),
                "nvidia/cuda_nvrtc/bin/nvrtc64_120_0.dll",
            ).as_posix(),
            "nvidia/cuda_runtime/bin/nvrtc64_120_0.dll",
        )


if __name__ == "__main__":
    unittest.main()
