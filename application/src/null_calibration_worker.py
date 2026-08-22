#!/usr/bin/env python3
"""One deterministic worker for the AIS-specific parametric-null check."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import traceback

import numpy as np
import scipy

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from score_core import generate_latent_normal, score_inference  # noqa: E402


MASTER_SEED = 20260820


def code_sha256() -> str:
    digest = hashlib.sha256()
    for name in ("score_core.py", "null_calibration_worker.py"):
        digest.update(name.encode("utf-8"))
        digest.update((HERE / name).read_bytes())
    return digest.hexdigest()


def file_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assigned_replications(total: int, worker: int, workers: int) -> np.ndarray:
    if total <= 0 or workers <= 0 or not 0 <= worker < workers:
        raise ValueError("invalid calibration allocation")
    return np.arange(worker + 1, total + 1, workers, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--replications", type=int, default=1000000)
    args = parser.parse_args()

    with args.primary.open(encoding="utf-8") as stream:
        primary = json.load(stream)
    if primary.get("status") != "passed":
        raise RuntimeError("primary AIS gate has not passed")
    correlation = np.asarray(primary["restricted_fit"]["correlation"], dtype=float)
    n = int(primary["data"]["n"])
    rep_ids = assigned_replications(args.replications, args.worker, args.workers)
    statistic = np.full(rep_ids.size, np.nan)
    p_value = np.full(rep_ids.size, np.nan)
    active_mask = np.full(rep_ids.size, -1, dtype=np.int16)
    log_safeguards = np.full(rep_ids.size, -1, dtype=np.int16)
    min_eigenvalue_rhat = np.full(rep_ids.size, np.nan)
    status = np.ones(rep_ids.size, dtype=np.int8)
    errors: list[str] = []

    for index, rep_id in enumerate(rep_ids):
        try:
            seed = np.random.SeedSequence([MASTER_SEED, int(rep_id)])
            rng = np.random.default_rng(seed)
            x = generate_latent_normal(rng, n, correlation)
            result = score_inference(x)
            statistic[index] = float(result["cone"].statistic)
            p_value[index] = float(result["p_value"])
            active_mask[index] = int(result["cone"].active_mask)
            log_safeguards[index] = int(result["log_safeguards"])
            min_eigenvalue_rhat[index] = float(
                np.linalg.eigvalsh(result["fit"].correlation).min()
            )
            status[index] = 0
        except Exception:
            errors.append(f"replication {int(rep_id)}\n{traceback.format_exc()}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"chunk_{args.worker:03d}.npz"
    np.savez_compressed(
        output,
        rep_id=rep_ids,
        status=status,
        statistic=statistic,
        p_value=p_value,
        active_mask=active_mask,
        log_safeguards=log_safeguards,
        min_eigenvalue_rhat=min_eigenvalue_rhat,
        code_hash=np.asarray(code_sha256()),
        primary_hash=np.asarray(file_sha256(args.primary)),
        master_seed=np.asarray(MASTER_SEED, dtype=np.int64),
        workers=np.asarray(args.workers, dtype=np.int64),
        total_replications=np.asarray(args.replications, dtype=np.int64),
        numpy_version=np.asarray(np.__version__),
        scipy_version=np.asarray(scipy.__version__),
        python_version=np.asarray(sys.version.split()[0]),
    )
    if errors:
        error_file = args.output_dir / f"chunk_{args.worker:03d}.errors.txt"
        error_file.write_text("\n\n".join(errors), encoding="utf-8")
        raise RuntimeError(f"{len(errors)} calibration replications failed")
    print(
        f"worker={args.worker} reps={len(rep_ids)} first={int(rep_ids[0])} "
        f"last={int(rep_ids[-1])} output={output}"
    )


if __name__ == "__main__":
    main()
