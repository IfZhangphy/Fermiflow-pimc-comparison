"""Generate the GitHub-ready Z8 radial and convergence figures."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
REFS = ROOT / "FermiFlow-code" / "references"


def samples_at_epoch(epoch):
    path = ROOT / f"geometry_epoch_{epoch:04d}_samples.npz"
    with np.load(path) as data:
        return data["x"], float(data["scale"]), data["edges"]


def radial_curve(epoch, reference_cdf):
    x, scale, edges = samples_at_epoch(epoch)
    batches = []
    cdfs = []
    for batch in x:
        radii = np.linalg.norm(batch, axis=-1)
        count = np.histogram(radii, edges)[0]
        batches.append(count / (len(batch) * np.diff(edges)))
        cdfs.append(np.r_[0., count.cumsum()] / (len(batch) * radii.shape[1]))
    density = np.asarray(batches)
    cdf = np.asarray(cdfs)
    return edges, density.mean(0), density.std(0, ddof=1)/np.sqrt(len(density)), \
        cdf.mean(0), cdf.std(0, ddof=1)/np.sqrt(len(cdf))


def make_radial_figure():
    with np.load(REFS / "pimc_radial_reference.npz") as ref:
        edges = ref["radial_edges"]
        pimc_density, pimc_density_se = ref["density"], ref["density_SE"]
        pimc_cdf, pimc_cdf_se = ref["cdf"], ref["cdf_SE"]
    centers = (edges[:-1]+edges[1:])/2
    plt.rcParams.update({"font.family":"Microsoft YaHei", "axes.unicode_minus":False,
                         "axes.spines.top":False, "axes.spines.right":False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    for ax, limits in zip(axes[:2], ((0,5),(.45,1.8))):
        ax.plot(centers, pimc_density, "o--", ms=3, color="#222222", label="PIMC · SC P16")
        ax.fill_between(centers, pimc_density-pimc_density_se,
                        pimc_density+pimc_density_se, color="#222222", alpha=.12)
        ax.set(xlim=limits, xlabel="距阱心半径 r", ylabel="径向电子数密度 dN/dr")
    axes[0].set_title("完整径向分布")
    axes[1].set(title="内峰和谷附近", ylim=(.4,1.35))
    axes[1].axvspan(.6,.9,color="#d9b552",alpha=.13,lw=0)
    axes[1].axvspan(1.2,1.5,color="#7fa2b0",alpha=.13,lw=0)
    axes[2].set(title="相对 PIMC 的累计分布差",xlim=(0,5),
                xlabel="距阱心半径 r",ylabel="CDF(Flow) − CDF(PIMC)")
    axes[2].axhline(0,ls="--",lw=1,color="#222222")
    axes[2].fill_between(edges,-pimc_cdf_se,pimc_cdf_se,color="#222222",alpha=.12)
    for epoch,color,label in ((850,"#2563a1","Flow · 第 850 步"),(900,"#bf512c","Flow · 第 900 步")):
        grid,density,density_se,cdf,cdf_se=radial_curve(epoch,pimc_cdf)
        for ax,values,error in ((axes[0],density,density_se),(axes[1],density,density_se),
                                (axes[2],cdf-pimc_cdf,cdf_se)):
            xgrid=grid if ax is axes[2] else (grid[:-1]+grid[1:])/2
            ax.plot(xgrid,values,color=color,label=label)
            ax.fill_between(xgrid,values-error,values+error,color=color,alpha=.12)
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle("Z = 8 · 第 850、900 步与 PIMC（Flow 尺度由检查点训练能量分量估算）")
    fig.savefig(ROOT/"figures/radial_850_900_vs_pimc.png",dpi=180)
    fig.savefig(ROOT/"figures/radial_850_900_vs_pimc.pdf")
    plt.close(fig)


def make_progress_figure():
    with np.load(REFS/"pimc_joint_reference.npz") as ref:
        pimc = {
            "shell": (float(ref["group1_shell_count"]),float(ref["group1_shell_count_SE"])),
            "shell_second": (float(ref["group1_rank_shell_counts"][1]),
                             float(ref["group1_rank_shell_counts_SE"][1])),
            "peak_minus_valley": (.05649260871393724,.01759954302506793),
        }
    epochs=np.array([400,850,900])
    values={
        "shell":np.array([.9455566,.92236328125,.91552734375]),
        "shell_second":np.array([.4445190,.427734375,.4248046875]),
        "peak_minus_valley":np.array([-.0244141,.0626627604,.06103515625]),
    }
    errors={
        "shell":np.array([np.nan,.0152130313,.0153156724]),
        "shell_second":np.array([np.nan,.0057300649,.0057774217]),
        "peak_minus_valley":np.array([np.nan,.0276743994,.0277017355]),
    }
    labels={
        "shell":"平均壳层电子数 · 1<r<2",
        "shell_second":"第二内侧电子位于壳层的概率",
        "peak_minus_valley":"内峰区减谷区的平均 dN/dr",
    }
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.8),layout="constrained")
    colors=("#2563a1","#bf512c","#578453")
    for ax,(key,y),color in zip(axes,values.items(),colors):
        ax.plot(epochs,y,"o-",color=color,lw=1.8,label="Flow 检查点")
        ax.errorbar(epochs[1:],y[1:],yerr=errors[key][1:],fmt="none",ecolor=color,capsize=3)
        if key in pimc:
            center,error=pimc[key]
            ax.axhspan(center-error,center+error,color="#333333",alpha=.12)
            label = "PIMC radial reference ±1 SE" if key == "peak_minus_valley" else "PIMC M56 ±1 SE"
            ax.axhline(center,color="#333333",ls="--",label=label)
        ax.set(title=labels[key],xlabel="Flow 检查点",xticks=epochs)
        ax.legend(frameon=False,fontsize=8)
    axes[0].set_ylabel("电子数")
    axes[1].set_ylabel("概率")
    axes[2].set_ylabel("dN/dr")
    fig.suptitle("Z = 8 · 固定 SR 续训后几何观测量变化")
    fig.savefig(ROOT/"figures/convergence_400_850_900.png",dpi=180)
    fig.savefig(ROOT/"figures/convergence_400_850_900.pdf")
    plt.close(fig)


def write_tables():
    with (ROOT/"results/checkpoint_geometry.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(("epoch","observable","flow_mean","flow_SE","pimc_mean","pimc_SE","PIMC_reference"))
        epochs={
            400:{"shell":(.9455566,""),"shell_second":(.4445190,""),
                 "peak_minus_valley":(-.0244141,"")},
            850:{"shell":(.92236328125,.01521303127958365),
                 "shell_second":(.427734375,.005730064949194434),
                 "peak_minus_valley":(.06266276041666669,.02767439936277097)},
            900:{"shell":(.91552734375,.01531567243182365),
                 "shell_second":(.4248046875,.005777421663183219),
                 "peak_minus_valley":(.06103515625,.02770173548437604)},
        }
        pimc_map={
            "shell":(.8949621075199122,.023412096426340352,"primitive M56"),
            "shell_second":(.4073492246999157,.009688800245071018,"primitive M56"),
            "peak_minus_valley":(.05649260871393724,.01759954302506793,"SC P16 radial bins"),
        }
        for epoch,metrics in epochs.items():
            for key,(value,error) in metrics.items():
                ref,ref_se,source=pimc_map[key]
                writer.writerow((epoch,key,value,error,ref,ref_se,source))


if __name__=="__main__":
    (ROOT/"figures").mkdir(exist_ok=True)
    (ROOT/"results").mkdir(exist_ok=True)
    make_radial_figure()
    make_progress_figure()
    write_tables()
