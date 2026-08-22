#!/usr/bin/env python3
"""Compare scientific arrays from two independently scheduled chunk outputs."""

from __future__ import annotations

import argparse

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("left")
    parser.add_argument("right")
    args = parser.parse_args()
    with np.load(args.left, allow_pickle=False) as left, np.load(
        args.right, allow_pickle=False
    ) as right:
        names = sorted((set(left.files) & set(right.files)) - {"metadata_json"})
        if set(left.files) - {"metadata_json"} != set(right.files) - {"metadata_json"}:
            raise RuntimeError("output columns differ")
        for name in names:
            if not np.array_equal(left[name], right[name], equal_nan=True):
                raise RuntimeError(f"scientific array differs: {name}")
    print(f"identical scientific arrays across {len(names)} columns")


if __name__ == "__main__":
    main()
