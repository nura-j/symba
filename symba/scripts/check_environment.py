"""Print package versions, device and free disk space.

Exits with status 1 when a package is missing, or when ``--require-cuda`` is
given and no CUDA device is available.
"""

import argparse
import shutil
import sys

from symba.core.run import package_versions, set_device


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Print package versions, device and free disk space.")
    parser.add_argument("--require-cuda", action="store_true",
                        help="fail when no CUDA device is available")
    args = parser.parse_args(argv)

    versions = package_versions()
    for name, version in versions.items():
        print(f"{name:18s}{version}")
    problems = [f"{name} is not installed"
                for name, version in versions.items()
                if version == "not installed"]
    if versions["torch"] != "not installed":
        device = set_device()
        print(f"{'device':18s}{device}")
        if args.require_cuda and device != "cuda":
            problems.append("no CUDA device")
    print(f"{'free disk':18s}{shutil.disk_usage('.').free / 1e9:.0f} GB")
    for problem in problems:
        print(f"problem: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
