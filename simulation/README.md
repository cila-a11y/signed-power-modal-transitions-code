# Simulation study

The source and tests in this directory are the frozen code used for the
audited production study. The aggregate source hash is
`cb5f1e6dc901e800d960f5a932a1c25e60b778d176a3b943b9be02ba067dd015`.

Compact outputs under `results/` are sufficient to rebuild the reported tables
and figures. Production replication chunks are not needed for those outputs;
the final `audit.json` records their integrity.

`chunks_full_node_calibrated.csv` is the manifest used by the recorded
production run. `chunks_full_node.csv` is its uncalibrated basis,
`chunks_pilot.csv` drives the local gate, and `chunks_stage1.csv` and
`chunks_full.csv` preserve optional array-based workflows that were not used
to produce the reported full results.

Use `python scripts/reproduce_simulation_pilot.py --jobs 4` from the repository
root for a deterministic local rerun, or use the scripts in `hpc/` for the full
calculation.
