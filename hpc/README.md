# Deucalion full reproduction

These scripts are portable within a clone of this repository. They deliberately
contain no allocation, user name, login host, absolute project path or past job
identifier. The allocation is supplied once to the submission wrapper.

From the repository root on Deucalion:

```bash
bash hpc/configure_deucalion.sh
bash hpc/submit_deucalion.sh ACCOUNT_NAME
```

The wrapper submits two independent one-node jobs to partition `normal-x86`
with quality of service `normal`. Each uses 128 one-CPU tasks and a 30-minute
limit. This is the recorded production topology.

The wrapper prints both job identifiers and records them under the ignored
directory `reproduced/hpc/`. Monitor them with the exact identifiers printed by
the wrapper:

```bash
squeue -j SIMULATION_JOB_ID,APPLICATION_JOB_ID -o "%.20i %.26j %.2t %.10M %.10l %.5C %.30R"
sacct -X -j SIMULATION_JOB_ID,APPLICATION_JOB_ID --format=JobIDRaw,JobName,State,ExitCode,Elapsed,NNodes,AllocCPUS,TotalCPU,MaxRSS
```

Successful standard output ends with `FULL SIMULATION REPRODUCTION: PASSED`
and `FULL APPLICATION REPRODUCTION: PASSED`. Outputs are job-specific, so the
jobs do not collide with one another or with another project on the account.

