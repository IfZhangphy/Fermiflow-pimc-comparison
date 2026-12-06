"""Compare each Z using matching trained Flow and signed PIMC; retain unresolved sign diagnostics."""
import argparse
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from experiment_io import write_json,write_table


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow-root",type=Path,required=True)
    parser.add_argument("--pimc-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(Path(__file__).parent/"pimc"))
    from analyze_joint_pimc import analyze_chain,estimate_group
    from joint_observables import RADIAL_EDGES
    rows=[];notes=[]
    fig,axes=plt.subplots(2,4,figsize=(15,7.5),layout="constrained")
    centers=(RADIAL_EDGES[:-1]+RADIAL_EDGES[1:])/2
    for z,ax in enumerate(axes.flat):
        point=args.flow_root/f"Z{z}"
        reference=args.flow_root/"ideal_reference/ideal_reference.npz"
        if z==0 and reference.is_file():
            with np.load(reference,allow_pickle=False) as data:
                np.testing.assert_allclose(data["radial_edges"],RADIAL_EDGES)
                exact=data["radial_counts"]/np.diff(RADIAL_EDGES)
            ax.plot(centers,exact,color="#a75888",linestyle=":",label="ideal canonical reference")
        if (point/"samples.npz").is_file():
            with np.load(point/"samples.npz",allow_pickle=False) as data:
                x=data["x"];config=json.loads(data["config_json"].item())
            if config["z_strength"]!=z:raise ValueError("Flow Z mismatch")
            radius=np.linalg.norm(x,axis=-1)
            rank=np.argsort(radius,axis=1)
            angles=np.arctan2(x[:,:,1],x[:,:,0])
            outer=np.take_along_axis(angles,rank[:,1:],axis=1)
            metrics=dict(shell=((radius>1)&(radius<2)).sum(1),occupancy2=((radius<1.65).sum(1)==2).astype(float),
                Q5=abs(np.exp(5j*outer).mean(1))**2,mean_r=radius.mean(1))
            row=dict(Z=z,model="Flow",M="",samples=len(x),sign="",sign_SE="",sign_resolved="")
            for key,v in metrics.items():
                blocks=np.array([part.mean() for part in np.array_split(v,min(200,len(v)))])
                row[key]=float(v.mean());row[key+"_SE"]=float(blocks.std(ddof=1)/np.sqrt(len(blocks)))
            evaluation=point/"evaluation_rk4_16/summary.json"
            if not evaluation.is_file():evaluation=point/"evaluation_rk4_8/summary.json"
            if evaluation.is_file():
                summary=json.loads(evaluation.read_text())
                row.update(E=summary["E"]["mean"],E_SE=summary["E"]["SE"])
            else:row.update(E="",E_SE="")
            rows.append(row)
            density=np.histogram(radius,bins=RADIAL_EDGES)[0]/len(x)/np.diff(RADIAL_EDGES)
            ax.plot(centers,density,color="black",label="Flow")
        for m,color in ((2,"#9b6aa5"),(24,"#317ba7"),(40,"#d28a23"),(56,"#29856a")):
            folders=sorted((args.pimc_root/"data/pimc"/f"Z{z}").glob(f"M{m}_seed*"))
            folders=[p for p in folders if (p/"COMPLETE.json").is_file()]
            if len(folders)<3:continue
            chains=[analyze_chain(folder) for folder in folders]
            if any(chain["cfg"]["z_strength"]!=z for chain in chains):raise ValueError("PIMC Z mismatch")
            result,_=estimate_group(chains,f"Z={z},M={m}")
            mean,se=result["mean"],result["SE"]
            two_slice_nonnegative=m==2 and abs(result["sign"]-1)<1e-12
            resolved=bool(two_slice_nonnegative or result["sign"]>3*result["sign_SE"])
            rows.append(dict(Z=z,model="PIMC",M=m,samples=result["measurements"],sign=result["sign"],
                sign_SE=result["sign_SE"],sign_resolved=resolved,E=float(mean["energy"]),E_SE=float(se["energy"]),
                shell=float(mean["shell_count"]),shell_SE=float(se["shell_count"]),
                occupancy2=float(mean["inner_occupancy"][2]),occupancy2_SE=float(se["inner_occupancy"][2]),
                Q5=float(mean["outer_fivefold_order"]),Q5_SE=float(se["outer_fivefold_order"]),
                mean_r=float(mean["mean_radius"]),mean_r_SE=float(se["mean_radius"])))
            density=mean["total_radial_counts"]/np.diff(RADIAL_EDGES)
            error=se["total_radial_counts"]/np.diff(RADIAL_EDGES)
            ax.plot(centers,density,color=color,linestyle="-" if resolved else "--",label=f"PIMC M={m}"+("" if resolved else " sign unresolved"))
            ax.fill_between(centers,density-error,density+error,color=color,alpha=.12)
            if not resolved:notes.append(f"Z={z}, M={m}: sign unresolved; no reliable precision comparison claimed")
        ax.set(title=f"Z={z}",xlabel="r",ylabel="dN/dr",xlim=(0,5.5))
        ax.grid(alpha=.2);ax.legend(fontsize=7,frameon=False)
    if rows:
        fields=list(rows[0]);rows=[{key:r.get(key,"") for key in fields} for r in rows]
        write_table(args.output/"comparison.tsv",rows)
    write_json(args.output/"comparison_notes.json",dict(notes=notes,
        scope="Flow geometry: direct target samples; E: independent importance evaluation. PIMC: whole-path sign reweighting with within-chain reblocking. No finite-M extrapolation is automated here."))
    fig.savefig(args.output/"radial_Z0_to7.png",dpi=200);plt.close(fig)
    print(args.output/"comparison.tsv",flush=True)


if __name__=="__main__":main()
