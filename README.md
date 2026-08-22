# Signed power modal transitions

This repository contains source code, fixed configurations, AIS data, compact production summaries, and validation scripts for reproducing the reported numerical results.

## Requirements

Python 3.12 and the packages listed in `requirements.txt`.

## Local workflow

On Windows PowerShell:

    py -3.12 -m venv .venv
    & .\.venv\Scripts\python.exe -m pip install --upgrade pip
    & .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    & .\.venv\Scripts\python.exe scripts\check_all.py --jobs 4

On Linux or macOS:

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    python scripts/check_all.py --jobs 4

A successful run ends with `CLEAN REPRODUCTION: PASSED`. Generated files are written to `reproduced/`.

The local workflow reproduces the AIS analysis, runs a deterministic simulation pilot, validates the complete production summaries, and regenerates the reported tables and figures. Instructions for rerunning the full production calculations are provided in `REPRODUCIBILITY.md`.

## Contents

- `simulation/`: simulation code, configurations, tests, and compact results;
- `application/`: application code, AIS data, tests, and numerical results;
- `publication/`: scripts for generating tables and figures;
- `scripts/`: validation and local reproduction commands;
- `hpc/`: SLURM files for the complete production calculations.

## Data and license

The AIS data source and reuse conditions are documented in `THIRD_PARTY_DATA.md` and `application/data/DATA_SOURCE.md`. The software license is given in `LICENSE`.
