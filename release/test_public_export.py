import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from public_export import ARCHIVE, export


class PublicExportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "checkout"
        (self.root / "release").mkdir(parents=True)
        self.archive = self.root / "release" / ARCHIVE
        self.put("pyproject.toml", "public metadata")

    def put(self, path, text="fixture"):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        return target

    def test_exports_exact_allowlist_and_contents(self):
        self.put("src/public.py", "public code")
        for path in ("src/extra.py", "private/rig.md", "datasets/samples.csv",
                     "renders/frame.png", "demo.ipynb", ".env", ".git/config"):
            self.put(path)
        (self.root / "unlisted-link").symlink_to(".env")
        export(self.root, entries=("pyproject.toml", "src/public.py"))
        with ZipFile(self.archive) as archive:
            self.assertEqual(archive.namelist(), ["pyproject.toml", "src/public.py"])
            self.assertEqual(archive.read("pyproject.toml"), b"public metadata")
            self.assertEqual(archive.read("src/public.py"), b"public code")

    def test_check_writes_nothing(self):
        export(self.root, check=True)
        self.assertFalse(self.archive.exists())

    def test_unsafe_entries_are_rejected_even_if_listed(self):
        for path in (".env.local", "keys/deploy.pem", "notes/API_TOKEN.txt", "Private/rig.md",
                     "datasets/samples.csv", "renders/frame.png", "work/demo.ipynb",
                     "notebook_outputs/run.html", "../outside", "/absolute", "src//file.py",
                     "src/./file.py", "src\\file.py", "src/*.py", "trailing/"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "unsafe allowlist path"):
                export(self.root, entries=("pyproject.toml", path))
        self.assertFalse(self.archive.exists())

    def test_missing_directory_and_fifo_entries_fail_closed(self):
        (self.root / "src").mkdir()
        os.mkfifo(self.root / "pipe")
        for path in ("absent.py", "src", "pipe"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "refused allowlist entry"):
                export(self.root, entries=("pyproject.toml", path))
        self.assertFalse(self.archive.exists())

    def test_leaf_links_are_refused_including_internal_and_dangling(self):
        outside = self.base / "external.txt"
        outside.write_text("not public")
        for target in (outside, "pyproject.toml", "missing.txt"):
            with self.subTest(target=target):
                link = self.root / "alias.txt"
                link.symlink_to(target)
                with self.assertRaisesRegex(ValueError, "refused allowlist entry"):
                    export(self.root, entries=("pyproject.toml", "alias.txt"))
                link.unlink()
        self.assertFalse(self.archive.exists())

    def test_symlinked_parent_and_checkout_root_are_refused(self):
        (self.root / "src").symlink_to(self.base, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "refused allowlist entry"):
            export(self.root, entries=("src/public.py",))
        alias = self.base / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(OSError):
            export(alias)
        self.assertFalse(self.archive.exists())

    def test_hard_link_is_refused(self):
        os.link(self.root / "pyproject.toml", self.base / "other.toml")
        with self.assertRaisesRegex(ValueError, "not a singly linked regular file"):
            export(self.root)
        self.assertFalse(self.archive.exists())

    def test_existing_output_is_not_overwritten(self):
        self.archive.write_bytes(b"existing archive")
        with self.assertRaises(FileExistsError):
            export(self.root)
        self.assertEqual(self.archive.read_bytes(), b"existing archive")

    def test_symlinked_output_and_release_directory_are_refused(self):
        target = self.base / "outside.zip"
        self.archive.symlink_to(target)
        with self.assertRaises(FileExistsError):
            export(self.root)
        self.assertFalse(target.exists())
        self.archive.unlink()
        (self.root / "release").rmdir()
        (self.root / "release").symlink_to(self.base, target_is_directory=True)
        with self.assertRaises(OSError):
            export(self.root)
        self.assertFalse((self.base / ARCHIVE).exists())


if __name__ == "__main__":
    unittest.main()
