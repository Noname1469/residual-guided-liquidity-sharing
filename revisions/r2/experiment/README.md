# Running the review comparison

Use Python 3.12 in a new project-local virtual environment. Never install into the old experiment environment. From the package root:

Windows PowerShell:
```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r experiment/requirements.lock
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m experiment.run --mode smoke --out ..\r1_smoke_NEW
.\.venv\Scripts\python.exe -m experiment.run --mode micro --panel C:\PATH\D0_PANEL.json --out ..\r1_micro_NEW
```
Linux:
```
python3.12 -m venv .venv
.venv/bin/python -m pip install -r experiment/requirements.lock
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m experiment.run --mode smoke --out ../r1_smoke_NEW
.venv/bin/python -m experiment.run --mode micro --panel /PATH/D0_PANEL.json --out ../r1_micro_NEW
```

After resource admission and a bounded pilot, use the same invocation with `--mode full` and a new output directory. Add `--resume` only for an existing run with the identical protocol, input and code. Stop only that process using Ctrl+C; never kill a shared session. There is one worker and one BLAS thread. Output directories must be outside the version directory and must not already exist unless resuming. Read RUN_STATUS.json and require RUN_EXIT=0 in run.log. A complete smoke is not a completed scientific experiment.

The existing input panel is referenced by its SHA-256 in spec.json, not silently downloaded or substituted. This package does not change repository visibility. On a new machine provide that exact panel and inspect disk/RAM/CPU availability before the pilot. Full run duration is unestimated until an actual large-size pilot is measured. Detailed candidate logs can be large. Local micro is insufficient for a reliable full-run time estimate.

R2 pilot: read PILOT_SPEC.json. Use `python -m experiment.preflight --panel inputs/D0_PANEL.json --out ../preflight_NEW.json` before installing/running on a server. After confirming one core and 4 GiB allocation, launch `python -m experiment.pilot --panel inputs/D0_PANEL.json --out ../pilot_R2_NEW --allocation-confirmed`. Linux child has a 900-second wall bound, 4 GiB virtual-address-space limit and one-CPU affinity; these limits do not reserve exclusive hardware. `--local-check` marks a local validation, not a server execution, and Windows does not enforce the Linux memory limit. Verify with `python -m experiment.verify ../pilot_R2_NEW/run`.

Resume with the same pilot command plus `--resume`; code/config/input hashes must match. Ctrl+C stops only this launcher child. Never kill unrelated processes or a shared tmux session. Inspect PILOT_STATUS.json and the actual launch/run logs. A STOPPED or FAILED pilot is not a result. The full scientific run is not automatically started.
