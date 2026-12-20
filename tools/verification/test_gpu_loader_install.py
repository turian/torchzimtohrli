"""Exercise the GPU observer's package check on a disposable CPU installation."""

from pathlib import Path
import runpy
import sys
import sysconfig
import tempfile
import unittest


class InstalledLoader(unittest.TestCase):
    def test_changed_module(self):
        self.assertTrue(sys.flags.isolated and sys.dont_write_bytecode)
        self.assertEqual(Path(sys.prefix), Path.cwd() / ".venv")
        wheel = Path(sys.argv[1])
        self.assertEqual(wheel.parent, Path(sys.prefix))
        expected = sys.argv[2]
        check = runpy.run_path("gpu_loader.py")["installed_wheel"]
        self.assertEqual(check(wheel), expected)

        # Never write through a possible hard link to uv's cache.
        package = Path(sysconfig.get_path("purelib")) / "torchzimtohrli"
        module = package / "_cuda_fused.py"
        with tempfile.TemporaryDirectory(dir=sys.prefix) as backup:
            original = Path(backup) / module.name
            module.rename(original)
            try:
                with self.assertRaisesRegex(RuntimeError, "inventories differ"):
                    check(wheel)
                module.write_bytes(original.read_bytes() + b"\n# changed\n")
                with self.assertRaisesRegex(RuntimeError, "module differ at torchzimtohrli/_cuda_fused.py"):
                    check(wheel)
            finally:
                original.replace(module)
        self.assertEqual(check(wheel), expected)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
