# Local public-source export

From the project root on Linux (Python 3.12, standard library only):

```sh
python3 -B -m unittest discover -s release -p 'test_*.py' -v
python3 -B release/public_export.py --check      # Read-only path/type validation
python3 -B release/public_export.py             # Creates release/public-source.zip locally
```

`PUBLIC_FILES` in `public_export.py` is the exact, case-sensitive list of public files. It currently exports only `pyproject.toml`. Review each file's **contents** before explicitly adding its relative path. The tool does not detect secrets inside approved files. Do not edit the inputs during export.

The export does not walk the checkout. Unlisted paths are ignored, and an unsafe allowlist entry fails the entire export before it creates an archive. Hidden paths, traversal, secret/private path names, known data and generated-output paths, notebooks, symlinks (including parent directories), hard links, and non-regular files are refused. The ZIP contains only the listed files and will not overwrite any existing output. Inspect an archive with `python3 -m zipfile -l release/public-source.zip`.

Keep private rig files, datasets, renders and notebook outputs outside the checkout. This script has no Git or network operations and does not protect raw `git add`; use the reviewed allowlist/export rather than staging the checkout wholesale. Do not commit the generated ZIP.
