# Reproducibility map

## Result-to-file map

| Reported result | Included input | Command | Generated output |
|---|---|---|---|
| Simulation design and 142 scenarios | `simulation/config/` and `simulation/src/` | `scripts/verify_repository.py` | validated scenario definitions |
| Null size and local-parameter coverage | `simulation/results/full/scenario_summary.csv` | `publication/build_simulation_outputs.py` | null-size and coverage table |
| Local power and Gaussian limit | scenario summary and `simulation/results/limit/gaussian_shift_benchmarks.csv` | publication scripts | local-power table and figure |
| Face-to-path transitions | `simulation/results/full/paired_face_summary.csv` | publication scripts | face-path table and figure |
| Simulation integrity | `simulation/results/full/audit.json` | `scripts/verify_repository.py` | validated production summary |
| AIS primary analysis | `application/data/ais.csv` | `scripts/reproduce_application.py` | `reproduced/application/primary/` |
| AIS confidence geometry | reproduced primary result | `application/src/build_geometry_outputs.py` | `reproduced/application/geometry/` |
| AIS figures | AIS data, primary results, and geometry outputs | `application/src/plot_application.py` | `reproduced/application/figures/` |
| AIS null calibration | `application/results/calibration.json` | `scripts/verify_repository.py` | validated production summary |

## Local validation and regeneration

Run the complete local workflow:

    python scripts/check_all.py --jobs 4

This command verifies the code, data, production summaries, and manifest; runs the unit tests; reproduces the AIS primary analysis and confidence geometry; regenerates the reported tables and figures; and runs a deterministic 6,000-replication simulation pilot.

The individual commands are:

    python scripts/verify_repository.py
    python scripts/run_unit_tests.py
    python scripts/reproduce_application.py
    python scripts/reproduce_simulation_pilot.py --jobs 4
    python publication/build_simulation_outputs.py
    python publication/plot_simulation_figures.py

## Full production calculations

The complete simulation study and application null calibration can be rerun with the supplied workers, configurations, and SLURM files.

On a Deucalion login node, run:

    bash hpc/configure_deucalion.sh
    read -r -p "SLURM allocation: " SLURM_ACCOUNT
    test -n "$SLURM_ACCOUNT"
    bash hpc/submit_deucalion.sh "$SLURM_ACCOUNT"
    unset SLURM_ACCOUNT

The scripts use partition `normal-x86` and quality of service `normal`. Monitoring, aggregation, and verification commands are provided in `hpc/README.md`.

The included compact production summaries allow the reported tables and figures to be regenerated without repeating the full Monte Carlo calculations.
