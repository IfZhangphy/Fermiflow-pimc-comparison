"""Independent, importance-corrected energy evaluation for a single trained Z."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import pickle
import jax
import jax.numpy as jnp
import numpy as np
import fermiflow_jax as ff
from occupation_model import OccupationSpace,entropy
from ode_kernels import make_kernels,physical_observables
from experiment_io import write_json,write_table


def evaluate(checkpoint,output,repeats=16,batch=2048,mcmc=4096,microbatch=8,steps=16,seed=93077):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    with Path(checkpoint).open("rb") as handle:s=pickle.load(handle)
    cfg=replace(ff.Config(**s["config"]),batch=batch,microbatch=microbatch,mcmc_steps=mcmc,flow_steps=steps)
    params=jax.tree_util.tree_map(jnp.asarray,s["params"])
    logits=jnp.asarray(s["logits"]);states=jnp.asarray(s["states"])
    space=OccupationSpace.build(states,logits);phi=space.init(jax.random.PRNGKey(0),"table",32)
    S=float(entropy(space.log_probs(phi,"table")))
    draw,energy,_=make_kernels(cfg,states,space,"table",.2)
    output.mkdir(parents=True,exist_ok=False)
    conditional_baseline=None
    if cfg.z_strength==0:
        # Known state expectations are exact control variates, not substitute
        # local energies: the computed (E_local-E_n) residual remains sampled.
        levels=np.asarray(s["state_energies"])
        conditional_baseline=np.stack((levels,.5*levels,.5*levels,np.zeros_like(levels)),axis=1)
        prob=np.asarray(jnp.exp(space.log_probs(phi,"table")))
        baseline=prob@conditional_baseline
    else:
        calibration=[]
        for repeat in range(2):
            ids,z,x,w,acc=draw(params,phi,jax.random.fold_in(jax.random.PRNGKey(seed+100000),repeat))
            components=np.asarray(energy(params,ids,x))
            if not np.isfinite(components).all():raise RuntimeError("Nonfinite calibration energy")
            calibration.append(components.mean(0))
        baseline=np.mean(calibration,0)
    rows=[];all_x=[];all_i=[];all_w=[];all_c=[]
    for repeat in range(repeats):
        ids,z,x,w,acc=draw(params,phi,jax.random.fold_in(jax.random.PRNGKey(seed),repeat))
        c=np.asarray(energy(params,ids,x));xx=np.asarray(x);ww=np.asarray(w)
        if not (np.isfinite(c).all() and np.isfinite(xx).all()):raise RuntimeError("Nonfinite evaluation")
        control=baseline if conditional_baseline is None else conditional_baseline[np.asarray(ids)]
        values=baseline+np.mean(ww[:,None]*(c-control),axis=0)
        geom=physical_observables(xx)
        row=dict(repeat=repeat,Z=cfg.z_strength,flow_steps=steps,E=float(values[0]),F=float(values[0]-S/cfg.beta),
            K=float(values[1]),Vtrap=float(values[2]),Vee=float(values[3]),S=S,
            shell=float(np.mean(ww*geom["shell"])),Q5=float(np.mean(ww*geom["Q5"])),
            acceptance=float(acc))
        rows.append(row);all_x.append(xx);all_i.append(np.asarray(ids));all_w.append(ww);all_c.append(c)
        print(f"Z={cfg.z_strength:g} RK4={steps} eval={repeat+1}/{repeats} F={row['F']:.8f}",flush=True)
    keys=("E","F","K","Vtrap","Vee","S","shell","Q5")
    summary={k:dict(mean=float(np.mean([r[k] for r in rows])),
        SE=float(np.std([r[k] for r in rows],ddof=1)/np.sqrt(repeats))) for k in keys}
    summary.update(Z=cfg.z_strength,flow_steps=steps,repeats=repeats,batch=batch,mcmc=mcmc,
        completed_epochs=s.get("completed_epochs",0),
        energy_control="exact conditional HO state energies; computed local-energy residual retained" if conditional_baseline is not None else "independent calibration constant",
        uncertainty="SE across independent draws; excludes seed variation, finite base-chain and ODE biases")
    write_table(output/"evaluation_repeats.tsv",rows);write_json(output/"summary.json",summary)
    np.savez_compressed(output/"evaluation.npz",x=np.asarray(all_x),state_indices=np.asarray(all_i),
        importance=np.asarray(all_w),components=np.asarray(all_c),logits=np.asarray(logits),
        state_energies=s["state_energies"],calibration_baseline=baseline)
    write_json(output/"COMPLETE.json",dict(Z=cfg.z_strength,flow_steps=steps))
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--repeats",type=int,default=16);p.add_argument("--steps",type=int,default=16)
    p.add_argument("--batch",type=int,default=2048);p.add_argument("--mcmc",type=int,default=4096)
    p.add_argument("--microbatch",type=int,default=8)
    a=p.parse_args();evaluate(a.checkpoint,a.output,a.repeats,a.batch,a.mcmc,a.microbatch,a.steps)
