"""Summarize the already sampled epoch-850 coordinates against PIMC references."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"FermiFlow-code"))
from joint_observables import signed_geometry


ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT/"geometry_epoch_0850_samples.npz"
RADIAL_REF = ROOT/"FermiFlow-code/references/pimc_radial_reference.npz"
JOINT_REF = ROOT/"FermiFlow-code/references/pimc_joint_reference.npz"


def mean_se(values):
    values = np.asarray(values, dtype=float)
    return values.mean(axis=0), values.std(axis=0, ddof=1)/np.sqrt(len(values))


def main():
    with np.load(SAMPLES) as saved:
        x = saved["x"]
        edges = saved["edges"]
        scale = float(saved["scale"])
    batches, batch, particles, _ = x.shape
    rows = []
    densities, cdfs = [], []
    for coords in x:
        radii = np.linalg.norm(coords, axis=-1)
        geom = signed_geometry(coords[:, None], np.ones(batch), 8.)
        counts = np.histogram(radii, edges)[0]
        density = counts/(batch*np.diff(edges))
        cdf = np.r_[0., counts.cumsum()]/(batch*particles)
        densities.append(density)
        cdfs.append(cdf)
        ranks = np.sort(radii, axis=-1)
        peak = ((radii >= .6) & (radii < .9)).sum()/(batch*.3)
        valley = ((radii >= 1.2) & (radii < 1.5)).sum()/(batch*.3)
        rows.append(dict(
            shell=float(geom["shell_count"]/batch),
            shell_first=float(geom["rank_shell_counts"][0]/batch),
            shell_second=float(geom["rank_shell_counts"][1]/batch),
            double_inner=float(geom["inner_occupancy"][2]/batch),
            Q5=float(geom["outer_fivefold_order"]/batch),
            radial_gap=float(geom["radial_gap"]/batch),
            inner_peak_density=float(peak),
            valley_density=float(valley),
            peak_minus_valley=float(peak-valley),
            CDF_r2=float(np.mean(radii <= 2.)),
        ))

    flow = {}
    for key in rows[0]:
        m, s = mean_se([row[key] for row in rows])
        flow[key] = dict(mean=float(m), SE=float(s))
    density, density_se = mean_se(densities)
    cdf, cdf_se = mean_se(cdfs)
    with np.load(RADIAL_REF) as ref:
        ref_edges = ref["radial_edges"]
        pimc_density = ref["density"]
        pimc_density_se = ref["density_SE"]
        pimc_cdf = ref["cdf"]
        pimc_cdf_se = ref["cdf_SE"]
    np.testing.assert_allclose(edges, ref_edges, atol=1e-12, rtol=0)
    with np.load(JOINT_REF) as ref:
        group = "group1_"
        pimc = {
            "shell": (float(ref[group+"shell_count"]), float(ref[group+"shell_count_SE"])),
            "shell_first": (float(ref[group+"rank_shell_counts"][0]), float(ref[group+"rank_shell_counts_SE"][0])),
            "shell_second": (float(ref[group+"rank_shell_counts"][1]), float(ref[group+"rank_shell_counts_SE"][1])),
            "double_inner": (float(ref[group+"inner_occupancy"][2]), float(ref[group+"inner_occupancy_SE"][2])),
            "Q5": (float(ref[group+"outer_fivefold_order"]), float(ref[group+"outer_fivefold_order_SE"])),
            "radial_gap": (float(ref[group+"radial_gap"]), float(ref[group+"radial_gap_SE"])),
        }
    centers = (edges[:-1]+edges[1:])/2
    peak_mask = (centers >= .6) & (centers < .9)
    valley_mask = (centers >= 1.2) & (centers < 1.5)
    peak = float(pimc_density[peak_mask].mean())
    valley = float(pimc_density[valley_mask].mean())
    pimc["peak_minus_valley"] = (peak-valley, float(np.sqrt(
        np.sum(pimc_density_se[peak_mask]**2)/peak_mask.sum()**2+
        np.sum(pimc_density_se[valley_mask]**2)/valley_mask.sum()**2)))

    comparisons = {}
    for key, (ref, ref_se) in pimc.items():
        comparisons[key] = dict(flow=flow[key], PIMC_M56={"mean": ref, "SE": ref_se},
                                flow_minus_PIMC=flow[key]["mean"]-ref)
    comparisons["virial"] = dict(flow={"mean": None, "SE": None},
                                 PIMC_theory={"mean": 0., "SE": 0.},
                                 note="Local-energy re-evaluation was not run on CPU.")
    cdf_gap = cdf-pimc_cdf
    max_index = int(np.argmax(np.abs(cdf_gap)))
    comparisons["radial_CDF"] = dict(
        max_abs_gap=float(abs(cdf_gap[max_index])),
        radius=float(edges[max_index]),
        gap_at_3_15=float(cdf[np.argmin(abs(edges-3.15))]-pimc_cdf[np.argmin(abs(edges-3.15))]),
        PIMC_reference="high-order SC P16")

    report = dict(epoch=850, scale=scale,
                  scale_source="virial optimum from final 20 training-history rows in checkpoint",
                  repeats=batches, batch=batch, total_samples=batches*batch, base_mcmc_steps=65536,
                  flow=flow, comparisons=comparisons,
                  uncertainty="SE across 8 independently initialized MCMC endpoint batches",
                  notes=["Geometry samples were generated from the saved epoch-850 checkpoint.",
                         "Flow scale was estimated from checkpoint training energy components.",
                         "PIMC radial reference is SC P16; geometric observables are primitive M56.",
                         "Free energy and Virial are not independently re-evaluated locally."])
    (ROOT/"geometry_epoch_0850_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (ROOT/"geometry_epoch_0850_comparison.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(("observable", "Flow", "Flow_SE", "PIMC", "PIMC_SE", "Flow_minus_PIMC"))
        for key, (ref, ref_se) in pimc.items():
            writer.writerow((key, flow[key]["mean"], flow[key]["SE"], ref, ref_se,
                             flow[key]["mean"]-ref))
        writer.writerow(("max_abs_CDF_gap", comparisons["radial_CDF"]["max_abs_gap"], "",
                         "radius", comparisons["radial_CDF"]["radius"], ""))
        writer.writerow(("CDF_gap_at_r3.15", comparisons["radial_CDF"]["gap_at_3_15"], "", "", "", ""))

    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), layout="constrained")
    for ax, limits in zip(axes[:2], ((0, 5), (.45, 1.8))):
        ax.plot(centers, pimc_density, "o--", color="#222222", ms=3, label="PIMC · SC P16")
        ax.fill_between(centers, pimc_density-pimc_density_se, pimc_density+pimc_density_se,
                        color="#222222", alpha=.12)
        ax.set(xlim=limits, xlabel="距阱心半径 r", ylabel="径向电子数密度 dN/dr")
    axes[0].set_title("完整径向分布")
    axes[1].set(title="内峰和谷附近", ylim=(.4, 1.35))
    axes[1].axvspan(.6, .9, color="#d9b552", alpha=.13, lw=0)
    axes[1].axvspan(1.2, 1.5, color="#7fa2b0", alpha=.13, lw=0)
    axes[2].set(title="相对 PIMC 的累计分布差", xlim=(0, 5), xlabel="距阱心半径 r",
                ylabel="CDF(Flow) − CDF(PIMC)")
    axes[2].axhline(0, ls="--", lw=1, color="#222222")
    axes[2].fill_between(edges, -pimc_cdf_se, pimc_cdf_se, color="#222222", alpha=.12)
    for ax, grid, values in ((axes[0], centers, density), (axes[1], centers, density),
                             (axes[2], edges, cdf-pimc_cdf)):
        ax.plot(grid, values, color="#bf512c", label="Flow epoch 850")
        ax.fill_between(grid, values-density_se if ax is not axes[2] else values-cdf_se,
                        values+density_se if ax is not axes[2] else values+cdf_se,
                        color="#bf512c", alpha=.14)
    axes[0].legend(frameon=False)
    fig.suptitle("Z = 8 · checkpoint epoch 850（尺度由训练能量分量估算，阴影 ±1 SE）")
    fig.savefig(ROOT/"geometry_epoch_0850.png", dpi=170)
    fig.savefig(ROOT/"geometry_epoch_0850.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
