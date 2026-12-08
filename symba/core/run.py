"""Seeds, devices, and the folder and record of a run."""

import datetime
import json
import logging
import os
import platform
import random
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any, Dict

import numpy as np

from symba.core.config import BaseConfig

PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "h5py", "torch",
            "transformers", "transformer-lens")
RECORD = "run_manifest.json"


class OutputExistsError(Exception):
    """The result folder has files and neither resume nor force was given."""


class RunCompletedError(Exception):
    """The run to resume has already finished."""


class MissingInputError(Exception):
    """A file that an earlier stage writes is missing."""


def set_seeds(seed: int) -> None:
    """Seed random, numpy and torch, and ask torch for deterministic kernels."""
    # Read by CUDA when it starts; needed for deterministic matrix products.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def set_device(requested: str = "auto") -> str:
    """Return the requested device, or the first of cuda, mps and cpu."""
    if requested != "auto":
        return requested
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def package_versions() -> Dict[str, str]:
    """Python version and the versions of the main packages."""
    versions = {"python": platform.python_version()}
    for name in PACKAGES:
        # Old: getattr(__import__(name), "__version__", "unknown")
        # gave "unknown" for transformer_lens.
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def git_commit() -> str:
    """Commit of the repository, or ``unknown`` outside a git checkout."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def require_file(path: Path, command: str) -> Path:
    """Return ``path``, or name the command that creates the missing file."""
    path = Path(path)
    if not path.exists():
        raise MissingInputError(f"{path} is missing; create it with: {command}")
    return path


def _to_json(value: Any):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot write {type(value)} to JSON")


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


class Run:
    """Folder, log and record of one stage, used as a context manager::

        with Run("classification", config) as run:
            run.save_json("classification_results.json", results)

    The folder is ``results/<preset>/<model>/<stage>``. A folder that already
    has files is refused unless ``resume`` or ``force`` is set, and ``resume``
    on a finished run raises :class:`RunCompletedError`. Results are written
    through :meth:`path` or :meth:`save_json`.
    """

    def __init__(self, stage: str, config: BaseConfig, *,
                 resume: bool = False, force: bool = False):
        self.stage = stage
        self.config = config
        self.resume = resume
        self.force = force
        self.dir = config.stage_dir(stage)
        self.log = logging.getLogger("symba")
        self._handlers = []
        self._has_output = False

    def __enter__(self) -> "Run":
        self._check_folder()
        self._was_completed = self._previous_status() == "completed"
        self._started = _now()
        set_seeds(self.config.seed)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._start_logging()
        # Old: self.write_manifest(status="started")
        # replaced the record of a finished run before anything was computed.
        if not self._was_completed:
            self._write_record("started")
        return self

    def __exit__(self, error_type, error, traceback) -> bool:
        if error_type is None:
            self._has_output = True
            self._write_record("completed")
        else:
            status = ("interrupted" if issubclass(error_type, KeyboardInterrupt)
                      else "failed")
            message = f"{error_type.__name__}: {error}"
            self.log.error("%s %s: %s", self.stage, status, message)
            # Old: self.write_manifest(status="failed")
            # marked finished results as failed when a second launch crashed.
            if self._has_output or not self._was_completed:
                self._write_record(status, message)
        self._stop_logging()
        return False

    def path(self, name: str) -> Path:
        """Path of a result file in the run folder."""
        if not self._has_output:
            self._has_output = True
            self._write_record("started")
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def save_json(self, name: str, content: Any) -> Path:
        """Write ``content`` to a JSON file in the run folder."""
        path = self.path(name)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(content, file, indent=2, default=_to_json)
        self.log.info("wrote %s", path)
        return path

    def _previous_status(self) -> str:
        path = self.dir / RECORD
        if not path.exists():
            return ""
        with open(path, encoding="utf-8") as file:
            return json.load(file).get("status", "")

    def _check_folder(self) -> None:
        # A run that stopped before its first result leaves only these files.
        has_files = self.dir.exists() and any(
            not path.name.startswith(".")
            and path.name not in (RECORD, "run.log")
            for path in self.dir.iterdir())
        if not has_files or self.force:
            return
        if not self.resume:
            raise OutputExistsError(
                f"{self.dir} already has files; use --resume to continue or "
                f"--force to overwrite")
        if self._previous_status() == "completed":
            raise RunCompletedError(
                f"{self.dir} is finished; use --force to run it again")

    def _start_logging(self) -> None:
        self.log.setLevel(logging.INFO)
        to_file = logging.FileHandler(self.dir / "run.log", encoding="utf-8")
        to_file.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        to_screen = logging.StreamHandler()
        to_screen.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        self._handlers = [to_file, to_screen]
        for handler in self._handlers:
            self.log.addHandler(handler)

    def _stop_logging(self) -> None:
        for handler in self._handlers:
            self.log.removeHandler(handler)
            handler.close()

    def _write_record(self, status: str, error: str = "") -> None:
        outputs = sorted(str(path.relative_to(self.dir))
                         for path in self.dir.rglob("*")
                         if path.is_file() and not path.name.startswith(".")
                         and path.name not in (RECORD, "run.log"))
        record = {
            "stage": self.stage,
            "status": status,
            "started": self._started,
            "updated": _now(),
            "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
            "git_commit": git_commit(),
            "resume": self.resume,
            "force": self.force,
            "config": self.config.to_dict(),
            "packages": package_versions(),
            "outputs": outputs,
        }
        if error:
            record["error"] = error
        with open(self.dir / RECORD, "w", encoding="utf-8") as file:
            json.dump(record, file, indent=2)
