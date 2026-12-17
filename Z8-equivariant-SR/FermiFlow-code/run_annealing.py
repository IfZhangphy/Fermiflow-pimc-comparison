"""Compare fixed and annealed flow SR radii on the trained equivariant model."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
ARMS = ("fixed", "annealed")
METRICS = ("F", "virial", "shell", "shell_first", "shell_second", "double_inner",
           "radial_gap", "Q5", "inner_peak_density", "valley_density", "peak_minus_valley")


def read_values(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    repeats = range(8, 16)
    expected = {(phase, i) for phase in ("before", "scaled") for i in repeats}
    values = {(r["variant"], int(r["repeat"])): {k: float(r[k]) for k in METRICS} for r in rows}
    if len(rows) != len(expected) or set(values) != expected:
        raise ValueError(f"Unexpected held-out repeat IDs: {path}")
    if not all(math.isfinite(x) for row in values.values() for x in row.values()):
        raise ValueError(f"Nonfinite evaluation: {path}")
    return values


def summarize(path, values):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(("variant", "observable", "start", *ARMS, "annealed_minus_fixed", "paired_SE",
                         "fixed_minus_start", "fixed_minus_start_SE",
                         "annealed_minus_start", "annealed_minus_start_SE"))
        for phase in ("before", "scaled"):
            keys = sorted(k for k in values["start"] if k[0] == phase)
            for metric in METRICS:
                start, fixed, annealed = ([values[arm][k][metric] for k in keys] for arm in ("start", *ARMS))
                row = [phase, metric, statistics.mean(start), statistics.mean(fixed), statistics.mean(annealed)]
                for a, b in ((annealed, fixed), (fixed, start), (annealed, start)):
                    diff = [x-y for x, y in zip(a, b)]
                    row.extend((statistics.mean(diff), statistics.stdev(diff)/math.sqrt(len(diff))))
                writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = ROOT/"references"
    output = args.output.resolve()
    for line in (ROOT/"SHA256SUMS").read_text(encoding="ascii").splitlines():
        checksum, filename = line.split("  ", 1)
        file = (ROOT/filename).resolve()
        if not file.is_relative_to(ROOT) or hashlib.sha256(file.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Package checksum mismatch: {filename}")
    values = {"start": read_values(reference/"breathing_repeats.tsv")}
    output.mkdir(parents=True, exist_ok=False)
    logs = output/"logs"
    logs.mkdir()
    env = dict(os.environ, JAX_PLATFORMS="cuda", JAX_ENABLE_X64="true",
               PYTHONIOENCODING="utf-8", XLA_PYTHON_CLIENT_PREALLOCATE="false")

    def launch(name, script, options):
        print(f"START {name}", flush=True)
        with (logs/(name+".log")).open("wb") as log:
            subprocess.run([sys.executable, "-u", str(ROOT/script), *map(str, options)], env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"END {name}", flush=True)

    (output/"start").mkdir()
    for file in ("breathing_repeats.tsv", "breathing.json"):
        shutil.copy2(reference/file, output/"start"/file)
    for arm in ARMS:
        train = output/arm/"training"
        options = ["--resume-checkpoint", reference/"checkpoint.pkl", "--output-dir", train,
                   "--target-epochs", 200, "--require-n6", "--require-gpu"]
        if arm == "annealed":
            options.extend(("--sr-final-radius-fraction", .2))
        launch("train_"+arm, "train_joint.py", options)
        evaluate = output/arm/"evaluation"
        launch("eval_"+arm, "evaluate_ab.py", ["--checkpoint", train/"checkpoint.pkl", "--output", evaluate])
        values[arm] = read_values(evaluate/"breathing_repeats.tsv")
    summarize(output/"annealed_sr_minus_fixed.tsv", values)
    archive = output.with_name(output.name+"_analysis.zip")
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for file in sorted(output.rglob("*")):
            if file.is_file():
                z.write(file, file.relative_to(output.parent).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("Result archive failed CRC")
    print(f"SUITE COMPLETE\nRESULT ARCHIVE: {archive}", flush=True)


if __name__ == "__main__":
    main()
