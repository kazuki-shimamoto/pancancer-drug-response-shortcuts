"""Locations of the study's original working trees.

NEW CODE (not part of CODE-AE).

Verification and comparison read the archived runs this repository was
refactored from. Those live outside the repository and their paths differ per
machine, so they are resolved at runtime rather than written into the code:

    CODEAE_ARCHIVE    the per-model run directories (a1..p5), the b1 data tree
                      and the external cohort inputs under
                      b1/data/my_dat/ctr_db
    TRANSACT_ARCHIVE  the TRANSACT working directory, for section 3.3
    VAEN_ARCHIVE      the VAEN working directory, likewise
    EXTERNAL_DATA_ROOT  the expression tree those two read (unified_expr/,
                      Cell-Line/, GEO_for_test/)

`configs/archive_root.txt` serves as a per-checkout default so the variables do
not have to be exported for every call; see `configs/archive_root.txt.example`.

Nothing here is required to train or score a model -- only to compare against
the archived results. `require()` fails with the variable to set rather than
with a missing-file traceback from deep inside a script.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

_POINTERS = {
    "CODEAE_ARCHIVE": "archive_root.txt",
    "TRANSACT_ARCHIVE": "transact_root.txt",
    "VAEN_ARCHIVE": "vaen_root.txt",
    "EXTERNAL_DATA_ROOT": "external_data_root.txt",
}


def _from_pointer(variable):
    pointer = REPO_ROOT / "configs" / _POINTERS[variable]
    if not pointer.exists():
        return None
    for line in pointer.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            return line
    return None


def get(variable="CODEAE_ARCHIVE", default=None):
    """Resolved path, or `default` when neither the variable nor a pointer is set."""
    value = os.environ.get(variable) or _from_pointer(variable)
    return Path(os.path.expanduser(value)) if value else default


class _Lazy(os.PathLike):
    """A path that resolves on first use, not at import.

    Modules that need the archive write `ARCHIVE = archive.require()` at the
    top. Resolving there makes `--help` fail on a checkout that has no archive
    configured, which is the first thing someone tries. Deferring to the point
    of use keeps the error where it belongs -- on the operation that needs the
    data -- while still reading as a plain path.
    """

    __slots__ = ("_variable", "_resolved")

    def __init__(self, variable):
        self._variable = variable
        self._resolved = None

    def _path(self):
        if self._resolved is None:
            self._resolved = _resolve_now(self._variable)
        return self._resolved

    def __fspath__(self):
        return str(self._path())

    def __str__(self):
        return str(self._path())

    def __repr__(self):
        return f"<archive {self._variable}>"

    def __truediv__(self, other):
        return self._path() / other

    def __getattr__(self, name):
        return getattr(self._path(), name)


def require(variable="CODEAE_ARCHIVE"):
    """A lazily resolved path to the archive; see `_Lazy`."""
    return _Lazy(variable)


def _resolve_now(variable="CODEAE_ARCHIVE"):
    """`get`, but explaining what to set rather than failing deeper in."""
    path = get(variable)
    if path is None:
        raise SystemExit(
            f"{variable} is not set.\n"
            f"  export {variable}=/path/to/archive\n"
            f"or write the path into configs/{_POINTERS[variable]} "
            f"(see the .example file).")
    if not path.is_dir():
        raise SystemExit(f"{variable} points at {path}, which does not exist.")
    return path
