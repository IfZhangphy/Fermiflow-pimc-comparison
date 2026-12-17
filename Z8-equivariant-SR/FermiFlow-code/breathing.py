"""Measure the variational effect of a common coordinate dilation x -> s*x."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def components_at_scale(values, scale):
    k, trap, vee = np.moveaxis(values, -1, 0)
    return np.stack((k/scale**2, trap*scale**2, vee/scale), axis=-1)


def optimum(values):
    k, trap, vee = values
    if min(values) <= 0 or not np.isfinite(values).all():
        raise ValueError("Positive finite mean energy components required")
    lo, hi = 0., max(1., ((2*k+vee)/(2*trap))**(1/3))
    for _ in range(60):
        s = (lo+hi)/2
        if 2*trap*s**4-vee*s-2*k > 0:
            hi = s
        else:
            lo = s
    return (lo+hi)/2


def weighted(values, weights, baseline):
    return baseline + np.mean(weights*(values-baseline), axis=1)


def compare(x, weights, mean_components, entropy, shell_baseline, cdf_baseline, edges):
    fit = len(x)//2
    if fit < 1 or len(x)-fit < 2:
        raise ValueError("Need fitting batches and at least two held-out batches")
    radii = np.linalg.norm(x[fit:], axis=-1)
    scale = optimum(mean_components[:fit].mean(axis=0))
    rows, cdfs = [], []
    for label, s in (("before", 1.), ("scaled", scale)):
        c = components_at_scale(mean_components[fit:], s)
        shell = weighted(((radii*s>1)&(radii*s<2)).sum(axis=-1), weights[fit:], shell_baseline)
        f = c.sum(axis=1)-entropy/6
        virial = 2*c[:, 1]-c[:, 2]-2*c[:, 0]
        for repeat, values in enumerate(zip(f, virial, shell), fit):
            rows.append(dict(repeat=repeat, variant=label, scale=s, F=float(values[0]),
                virial=float(values[1]), shell=float(values[2])))
        cdfs.append(np.stack([weighted((radii*s<=edge).mean(axis=-1), weights[fit:], b)
            for edge, b in zip(edges, cdf_baseline)], axis=1))
    return rows, cdfs


def summarize(rows, cdfs, edges, ref):
    parts = [[r for r in rows if r["variant"] == key] for key in ("before", "scaled")]
    result = dict(scale=parts[1][0]["scale"])
    for key in ("F", "virial", "shell"):
        a,b = (np.asarray([r[key] for r in group]) for group in parts)
        result[key] = dict(before=float(a.mean()), scaled=float(b.mean()),
            before_SE=float(a.std(ddof=1)/np.sqrt(len(a))), scaled_SE=float(b.std(ddof=1)/np.sqrt(len(b))),
            delta=float((b-a).mean()), paired_SE=float((b-a).std(ddof=1)/np.sqrt(len(a))))
    for key, curves in zip(("before", "scaled"), cdfs):
        gap = curves.mean(axis=0)-ref
        i = int(np.argmax(np.abs(gap)))
        result[f"max_CDF_gap_{key}"] = float(abs(gap[i]))
        result[f"max_CDF_gap_r_{key}"] = float(edges[i])
        result[f"CDF_gap_r3.15_{key}"] = float(gap[np.argmin(abs(edges-3.15))])
    return result


def archived(data, calibration, reference, output):
    constants = json.loads(calibration.read_text(encoding="utf-8"))["constants"]
    report = {}
    with np.load(data, allow_pickle=False) as d, np.load(reference, allow_pickle=False) as ref:
        edges = d["radial_edges"]
        np.testing.assert_allclose(edges, ref["radial_edges"], atol=1e-12, rtol=0)
        for i, name in enumerate(d["model_names"]):
            base = constants[i]
            c = np.asarray(base["components"])[1:]
            w = d["importance"][:, i]
            components = c + np.mean(w[..., None]*(d["components"][:, i, :, 1:]-c), axis=1)
            cdf_baseline = np.r_[0., np.cumsum(np.asarray(base["radial"])*np.diff(edges))/6]
            rows, cdfs = compare(d["x"][:, i], w, components, float(d["entropies"][i]),
                base["shell"], cdf_baseline, edges)
            report[str(name)] = summarize(rows, cdfs, edges, ref["cdf"])
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "calibration", "reference", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    archived(args.data, args.calibration, args.reference, args.output)
