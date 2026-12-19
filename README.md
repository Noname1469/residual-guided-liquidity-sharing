# Screening candidate coalitions for liquidity sharing in financial networks

This repository contains the simulation code, frozen inputs, numerical results and reproduction instructions for a study of voluntary liquidity sharing. The search compares four ways to decide whether a proposed coalition warrants another network clearing calculation.

**Start with the [case-level screening counts](results/r2/PRUNING_BY_CASE.csv), [timing ratios](results/r2/RECOMPUTED_RATIOS.csv) and [participation rules](revisions/r2/experiment/CONTRACT.md).** You can read these files directly on GitHub.

## What the simulations show

In 96 development cases, the four methods recorded the same coalition commitments, settlements and objective values. The transfer screen avoided 42,198 of 122,460 candidate clearings. The residual screen avoided 42,287. All 89 additional exclusions occurred after an earlier coalition had been selected.

| Banks | Reporting noise | Residual / unscreened search CPU | Residual / transfer search CPU |
| ---: | ---: | ---: | ---: |
| 1,000 | 0 | 0.740960 | 0.999909 |
| 1,000 | 0.15 | 0.561791 | 1.001994 |
| 2,000 | 0 | 0.783510 | 1.000236 |
| 2,000 | 0.15 | 0.586620 | 1.000090 |

Each row summarizes 24 cases. Ratios are geometric means. Values below one indicate lower search CPU time for the residual method. The results show a saving relative to unscreened warm-start search and no demonstrated time advantage over transfer screening. The [summary](results/r2/SUMMARY.json) includes descriptive intervals. The [protocol](revisions/r2/experiment/EXPERIMENT_SPEC.md) defines the timing boundaries and guard conditions.

Bank balance sheets supply inputs for simulated obligations and shocks. The results describe those simulations. A trial addition triggers a new compensation check for all active groups. Refusal by a participant cancels the proposed package. Execution respects the donor's actual resource cap while keeping agreed utility settlements fixed. A participant can therefore incur a realized loss.

## Where to find each experiment

| Component | Purpose |
| --- | --- |
| [R2 implementation](revisions/r2/) | Four search rules, tests, configuration and a frozen bank panel. |
| [R2 records](results/r2/) | 384 diagnostic runs and 1,536 timing runs. Download [noise 0](results/r2/r2_noise_000.zip) and [noise 0.15](results/r2/r2_noise_015.zip) for the full set of records and checksums. |
| [Numerical checks](review/r3/precision/) | Certificates for 109 selected decisions in 48 cases at 256 and 384 bits. These checks cover selected states only. |
| [Earlier v6 implementation](rabita/) and [results](results/) | A separate experiment with 8,004 cases and 33,880 method records. The root configuration and tests belong to v6. |

R2 and v6 are experiment identifiers. The v6 statistics are separate from the four-method comparison. The input archive hashes in historical reports refer to the original run archives. The two ZIP files group records by reporting noise. The first also contains the six run-level files. Together they preserve all 3,846 original shared files byte for byte. The [shared manifest](results/r2/SHARED_MANIFEST.json) identifies the change to machine-specific library paths in the distributed R2 records.

## Verify the download

Download the ZIP using **Code > Download ZIP** and extract it, or clone the repository. In a fresh checkout, use Python 3.12 from the repository root. This check uses only the standard library and does not change files.

```sh
python verify_snapshot.py
```

The check validates the listed file hashes, the archived R2 files, the screening totals and the recorded timing ratios. Run it before executing numerical scripts that write new reports.

## Run tests and inspect numerical certificates

Use an activated virtual environment and a working copy. These commands do not require extraction of the R2 results archive. The last two commands write reports under `review/r3/precision/`.

```sh
python -m pip install -r revisions/r2/experiment/requirements.lock
python -m unittest discover -s tests -v
cd revisions/r2
python -m unittest discover -s tests -v
cd ../..
python analysis/test_full_r2_precision.py
python analysis/full_r2_precision.py --summarize
```

The first numerical check compares the implementation against 80 exact-rational quantities on small networks. The second reads saved certificates and checks 654 predicates. This summary does not rerun the timed search.

### Replay the selected decisions

In another fresh working copy, extract both archives to the same folder so the result JSON files are directly inside `results/r2/full_r2_NEW/`. The following commands preserve the supplied certificates in a separate directory and prevent the replay from reusing cached decisions. Run them once in a fresh copy.

```sh
python -m zipfile -e results/r2/r2_noise_000.zip results/r2
python -m zipfile -e results/r2/r2_noise_015.zip results/r2
python -c "from pathlib import Path; import shutil; p=Path('review/r3/precision'); old=p.rename(p.with_name('precision_saved')); p.mkdir(); shutil.copy2(old/'SELECTION.json',p)"
python analysis/full_r2_precision.py --all
python analysis/precision_supplement.py
```

For new timings, follow the [pilot and run instructions](revisions/r2/experiment/README.md) from `revisions/r2/` with `inputs/D0_PANEL.json` and an unused output directory. New timings depend on the machine. The pilot verifier is specific to the pilot.

To regenerate the earlier v6 figures in a working copy, install [plotting dependencies](analysis/requirements.txt), create the output directory with `python -c "from pathlib import Path; Path('manuscript/figures').mkdir(parents=True,exist_ok=True)"` and run `python analysis/reproduce_figures.py` from the root. This script also regenerates two v6 summary files.

## License and data

The [MIT license](LICENSE) covers the original code and documentation. The [third-party notices](THIRD_PARTY_NOTICES.md) describe the separate terms for data and dependencies.
