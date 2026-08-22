# Australian Institute of Sport application

This directory contains the public data, frozen source, tests and final audited
outputs for the body-size application. The analysis uses lean body mass,
height and weight; sex and sport are retained only for provenance and post-fit
descriptive checks.

Run `python scripts/reproduce_application.py` from the repository root. The
script rebuilds the primary result, confidence geometry and figures, then
checks the scientific contract against the frozen outputs. The full release
archive contains the 128 chunks used for the one-million-replication null
calibration.
