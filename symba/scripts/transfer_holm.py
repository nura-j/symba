"""Holm correction of the relation tests of the transfer over models."""

import sys

from symba.causal import TransferHolmConfig, transfer_holm
from symba.core.cli import run_stage


def main(argv=None) -> int:
    return run_stage("transfer_holm", transfer_holm, TransferHolmConfig,
                     __doc__, argv, needs_model=False)


if __name__ == "__main__":
    sys.exit(main())
