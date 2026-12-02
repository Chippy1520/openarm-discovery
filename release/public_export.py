"""Create a local ZIP of explicitly reviewed public source files (Linux/POSIX)."""

import argparse
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import re
import shutil
import stat
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

# Review file contents before adding an entry. No directories, globs or prefixes.
PUBLIC_FILES = ("pyproject.toml",)
ARCHIVE = "public-source.zip"
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
BLOCKED = frozenset("""
private internal confidential secret secrets credential credentials token tokens
password passwords auth config key keys rig rigs dataset datasets data render
renders rendered output outputs artifact artifacts run runs logs cache caches
checkpoint checkpoints notebook notebooks raw recordings captures
""".split())
BLOCKED_SUFFIX = frozenset({"pem", "key", "p12", "pfx", "jks", "kdbx", "ipynb", "zip"})


def validate(entries):
    if not entries:
        raise ValueError("empty public allowlist")
    seen = set()
    for entry in entries:
        for part in entry.split("/"):
            folded = part.lower()
            if (not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", part)
                    or part.endswith(".")
                    or BLOCKED.intersection(re.split(r"[_.-]+", folded))
                    or folded.rsplit(".", 1)[-1] in BLOCKED_SUFFIX):
                raise ValueError(f"unsafe allowlist path: {entry!r}")
        if entry.lower() in seen:
            raise ValueError(f"duplicate allowlist path: {entry!r}")
        seen.add(entry.lower())


@contextmanager
def directory(parts, parent=None):
    # Walk one component at a time: O_NOFOLLOW on just the final path is not enough.
    with ExitStack() as stack:
        for part in parts:
            parent = os.open(part, DIR_FLAGS, dir_fd=parent)
            stack.callback(os.close, parent)
        yield parent


@contextmanager
def open_sources(root, entries):
    validate(entries)
    with directory(root.absolute().parts) as root_fd, ExitStack() as stack:
        sources = []
        for entry in entries:
            *parents, name = entry.split("/")
            try:
                with directory(parents, root_fd) as parent_fd:
                    fd = os.open(name, FILE_FLAGS, dir_fd=parent_fd)
                try:
                    info = os.fstat(fd)
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise ValueError("not a singly linked regular file")
                    source = os.fdopen(fd, "rb")
                except BaseException:
                    os.close(fd)
                    raise
            except (OSError, ValueError) as exc:
                raise ValueError(f"refused allowlist entry {entry!r}: {exc}") from exc
            sources.append((entry, stack.enter_context(source)))
        yield root_fd, sources


def export(root, *, check=False, entries=PUBLIC_FILES):
    with open_sources(root, entries) as (root_fd, sources):
        if check:
            return
        with directory(("release",), root_fd) as release_fd:
            # Exclusive creation refuses existing files AND dangling symlinks.
            fd = os.open(ARCHIVE, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=release_fd)
            try:
                with os.fdopen(fd, "wb") as output, ZipFile(output, "w") as archive:
                    for entry, source in sources:
                        info = ZipInfo(entry)
                        info.compress_type = ZIP_DEFLATED
                        info.external_attr = 0o100644 << 16
                        with archive.open(info, "w", force_zip64=True) as member:
                            shutil.copyfileobj(source, member)
            except BaseException:
                os.unlink(ARCHIVE, dir_fd=release_fd)
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate inputs without writing a ZIP")
    args = parser.parse_args()
    try:
        export(Path(__file__).absolute().parent.parent, check=args.check)
    except (OSError, ValueError) as exc:
        print(f"Public export refused: {exc}", file=sys.stderr)
        return 1
    print("Public export inputs verified (no archive written)." if args.check
          else f"Local archive created: release/{ARCHIVE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
