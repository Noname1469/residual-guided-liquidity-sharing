"""Read-only integrity and consistency checks for the distributed records."""
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
R2 = ROOT / "results" / "r2"


def check(ok, detail):
    if not ok:
        raise SystemExit("FAIL: " + detail)


def digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_files():
    seen = set()
    for line in (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        check(path.resolve().is_relative_to(ROOT) and name not in seen, name)
        seen.add(name)
        check(path.is_file(), "missing " + name)
        with path.open("rb") as stream:
            check(digest(stream) == expected, name)
    check(len(seen) > 0, "empty manifest")
    print(f"PASS: {len(seen)} file hashes")


def verify_archive():
    records = read_json(R2 / "SHARED_MANIFEST.json")["files"]
    files = {f["path"]: f for f in records}
    check(len(files) == len(records) == 3846, "archive manifest")
    seen = set()
    for part in ("r2_noise_000.zip", "r2_noise_015.zip"):
        with ZipFile(R2 / part) as archive:
            for entry in archive.infolist():
                name = entry.filename.removeprefix("full_r2_NEW/")
                check(name in files and name not in seen, entry.filename)
                check(entry.filename == "full_r2_NEW/" + name, name)
                seen.add(name)
                check(entry.file_size == files[name]["bytes"], name)
                with archive.open(entry) as stream:
                    check(digest(stream) == files[name]["sha256"], name)
    check(seen == set(files), "archive coverage")
    print(f"PASS: {len(files)} archived entries")


def verify_results():
    with (R2 / "PRUNING_BY_CASE.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    check(len({r["case"] for r in rows}) == len(rows) == 96, "case coverage")
    totals = [sum(int(r[key]) for r in rows)
              for key in ("attempts", "transfer_pruned", "residual_pruned")]
    check(totals == [122460, 42198, 42287], "screening totals")
    summary = read_json(R2 / "SUMMARY.json")
    check(summary["timing_rows"] == 1536 and summary["diagnostic_evaluations"] == 384
          and summary["decision_matches"] is True, "recorded run summary")
    ratios = {(x["n"], x["noise"], x["reference"]):
              round(x["descriptive_geometric_cpu_ratio"], 6)
              for x in summary["ratios"] if x["method"] == "residual"}
    for size, noise, warm, transfer in [(1000, 0, 0.740960, 0.999909),
                                        (1000, 0.15, 0.561791, 1.001994),
                                        (2000, 0, 0.783510, 1.000236),
                                        (2000, 0.15, 0.586620, 1.000090)]:
        check(ratios[size, noise, "warm"] == warm and
              ratios[size, noise, "transfer"] == transfer, "recorded ratios")
    print("PASS: 96 cases, 89 extra exclusions, 4 pairs of recorded CPU ratios")


if __name__ == "__main__":
    verify_files()
    verify_archive()
    verify_results()
