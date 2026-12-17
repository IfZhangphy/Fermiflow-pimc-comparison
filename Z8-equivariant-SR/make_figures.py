"""Regenerate the training and checkpoint comparison figures from bundled data."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False})


def plot_training():
    with (ROOT / "training.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    epoch = np.array([int(row["epoch"]) for row in rows])
    free_energy = np.array([float(row["F"]) for row in rows])
    virial = np.array([float(row["virial"]) for row in rows])
    multiplier = np.array([float(row["sr_flow_multiplier"]) for row in rows])
    cap = np.array([float(row["sr_flow_cap"]) if row["sr_flow_cap"] else np.nan for row in rows])
    smooth = np.convolve(free_energy, np.ones(25)/25, mode="valid")

    fig, axes = plt.subplots(2, 2, figsize=(12.3, 7), layout="constrained")
    axes[0, 0].plot(epoch, free_energy, color="#9ba1aa", lw=.65, alpha=.65, label="每步 F 估计")
    axes[0, 0].plot(epoch[24:], smooth, color="#2166a5", lw=1.7, label="25 步移动平均")
    axes[0, 0].set(title="训练自由能估计", xlabel="训练步数", ylabel="F")
    axes[0, 0].legend(frameon=False)
    axes[0, 1].plot(epoch, virial, color="#b44c35", lw=.75)
    axes[0, 1].axhline(0, color="#222222", ls="--", lw=1)
    axes[0, 1].set(title="训练 Virial 残差", xlabel="训练步数", ylabel="2Vtrap − Vee − 2K")
    axes[1, 0].plot(epoch, multiplier, color="#5a8b53", lw=.8)
    axes[1, 0].set(title="SR Flow 信任域缩放因子", xlabel="训练步数",
                   ylabel="更新缩放因子", ylim=(0, 1))
    axes[1, 1].plot(epoch, cap, color="#7a5aa6", lw=1)
    axes[1, 1].set(title="SR Flow 信任域平方上限", xlabel="训练步数",
                   ylabel="度规下最大平方步长")
    fig.suptitle("Z = 8 · 两层等变 Flow 固定 SR 训练轨迹（归档至 epoch 912）")
    fig.savefig(FIGURES/"training_loss_and_sr.png", dpi=180)
    fig.savefig(FIGURES/"training_loss_and_sr.pdf")
    plt.close(fig)


def plot_radial():
    references = ROOT/"FermiFlow-code/references"
    with np.load(references/"pimc_radial_reference.npz") as ref:
        edges = ref["radial_edges"]
        centers = (edges[:-1]+edges[1:])/2
        pimc_density, pimc_se = ref["density"], ref["density_SE"]
        pimc_cdf, pimc_cdf_se = ref["cdf"], ref["cdf_SE"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    for ax, limits in zip(axes[:2], ((0, 5), (.45, 1.8))):
        ax.plot(centers, pimc_density, "o--", ms=3, color="#222222", label="PIMC · SC P16")
        ax.fill_between(centers, pimc_density-pimc_se, pimc_density+pimc_se,
                        color="#222222", alpha=.12)
        ax.set(xlim=limits, xlabel="距阱心半径 r", ylabel="径向电子数密度 dN/dr")
    axes[0].set_title("完整径向分布")
    axes[1].set(title="内峰和谷附近", ylim=(.4, 1.35))
    axes[1].axvspan(.6, .9, color="#d9b552", alpha=.13, lw=0)
    axes[1].axvspan(1.2, 1.5, color="#7fa2b0", alpha=.13, lw=0)
    axes[2].set(title="相对 PIMC 的累计分布差", xlim=(0, 5),
                xlabel="距阱心半径 r", ylabel="CDF(Flow) − CDF(PIMC)")
    axes[2].axhline(0, ls="--", lw=1, color="#222222")
    axes[2].fill_between(edges, -pimc_cdf_se, pimc_cdf_se, color="#222222", alpha=.12)
    for epoch, color, label in ((850, "#2563a1", "Flow · 第 850 步"),
                                (900, "#bf512c", "Flow · 第 900 步")):
        with np.load(ROOT/f"geometry_epoch_{epoch:04d}_samples.npz") as saved:
            batches = saved["x"]
        densities, cdfs = [], []
        for batch in batches:
            radii = np.linalg.norm(batch, axis=-1)
            counts = np.histogram(radii, edges)[0]
            densities.append(counts/(len(batch)*np.diff(edges)))
            cdfs.append(np.r_[0., counts.cumsum()]/(len(batch)*radii.shape[1]))
        densities, cdfs = np.asarray(densities), np.asarray(cdfs)
        density_mean = densities.mean(0)
        density_se = densities.std(0, ddof=1)/np.sqrt(len(densities))
        cdf_diff = cdfs.mean(0)-pimc_cdf
        cdf_se = cdfs.std(0, ddof=1)/np.sqrt(len(cdfs))
        for ax in axes[:2]:
            ax.plot(centers, density_mean, color=color, label=label)
            ax.fill_between(centers, density_mean-density_se, density_mean+density_se,
                            color=color, alpha=.12)
        axes[2].plot(edges, cdf_diff, color=color, label=label)
        axes[2].fill_between(edges, cdf_diff-cdf_se, cdf_diff+cdf_se, color=color, alpha=.12)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Z = 8 · 第 850、900 步与 PIMC（尺度估计见 Research Note）")
    fig.savefig(FIGURES/"radial_checkpoint_comparison.png", dpi=180)
    fig.savefig(FIGURES/"radial_checkpoint_comparison.pdf")
    plt.close(fig)


def plot_geometry_progress():
    with np.load(ROOT/"FermiFlow-code/references/pimc_joint_reference.npz") as ref:
        shell_ref, shell_se = float(ref["group1_shell_count"]), float(ref["group1_shell_count_SE"])
        second_ref = float(ref["group1_rank_shell_counts"][1])
        second_se = float(ref["group1_rank_shell_counts_SE"][1])
    epochs = np.array([400, 850, 900])
    metrics = (
        ("shell", [0.9455566, 0.92236328125, 0.91552734375],
         [np.nan, 0.0152130313, 0.0153156724], shell_ref, shell_se, "平均壳层电子数 · 1<r<2"),
        ("shell_second", [0.4445190, 0.427734375, 0.4248046875],
         [np.nan, 0.0057300649, 0.0057774217], second_ref, second_se, "第二内侧电子位于壳层的概率"),
        ("peak_minus_valley", [-0.0244141, 0.0626627604, 0.06103515625],
         [np.nan, 0.0276743994, 0.0277017355], 0.0564926087, 0.0175995430,
         "内峰区减谷区的平均 dN/dr"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), layout="constrained")
    colors = ("#2563a1", "#bf512c", "#578453")
    for ax, (_, values, errors, reference, reference_se, title), color in zip(axes, metrics, colors):
        ax.plot(epochs, values, "o-", color=color, lw=1.8, label="Flow 检查点")
        ax.errorbar(epochs[1:], values[1:], yerr=errors[1:], fmt="none", ecolor=color, capsize=3)
        ax.axhspan(reference-reference_se, reference+reference_se, color="#333333", alpha=.12)
        ax.axhline(reference, color="#333333", ls="--", label="PIMC ±1 SE")
        ax.set(title=title, xlabel="Flow 检查点", xticks=epochs)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Z = 8 · 固定 SR 续训后的几何观测量变化")
    fig.savefig(FIGURES/"convergence_400_850_900.png", dpi=180)
    fig.savefig(FIGURES/"convergence_400_850_900.pdf")
    plt.close(fig)


def plot_controlled_contrasts():
    with (ROOT/"results/controlled_contrasts.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    experiments = list(dict.fromkeys(row["experiment"] for row in rows))
    labels = ["SR − Adam", "自由 − 投影", "单方向特征", "两层等变", "退火 − 固定 SR"]
    colors = ["#547da8", "#777777", "#777777", "#bd512d", "#578453"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), layout="constrained")
    for ax, observable, title in zip(axes, ("shell", "peak_minus_valley"),
                                    ("壳层电子数差", "内峰区减谷区差")):
        selected = {row["experiment"]: row for row in rows if row["observable"] == observable}
        for idx, (experiment, label, color) in enumerate(zip(experiments, labels, colors)):
            if experiment not in selected:
                continue
            row = selected[experiment]
            delta, error = float(row["delta"]), float(row["paired_SE"])
            ax.errorbar(delta, idx, xerr=error, fmt="o", color=color, capsize=3, label=label)
        ax.axvline(0, color="#222222", lw=1, ls="--")
        ax.set(title=title, xlabel="后一个条件 − 对照（配对 SE）",
               yticks=range(len(labels)), yticklabels=labels)
        ax.invert_yaxis()
        ax.tick_params(axis="y", labelsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.18)
    fig.suptitle("Z = 8 · 优化与架构控制实验")
    fig.savefig(FIGURES/"controlled_experiment_contrasts.png", dpi=180)
    fig.savefig(FIGURES/"controlled_experiment_contrasts.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plot_training()
    plot_radial()
    plot_geometry_progress()
    plot_controlled_contrasts()
