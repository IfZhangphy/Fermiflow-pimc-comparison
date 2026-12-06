"""Independent coupling scan, fresh initialization at every Z; preserve completed points."""
import argparse
from dataclasses import replace,asdict
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import jax
import jax.numpy as jnp
import numpy as np
from prepare_initial import make_initial,save_initial
from experiment_io import write_json,write_table


def zero_point(point,initial,args):
    from occupation_model import OccupationSpace
    from train_joint import export_samples
    import fermiflow_jax as ff
    value=make_initial(0,args.init_seed)
    cfg=replace(ff.Config(**value["config"]),batch=args.batch,microbatch=args.microbatch)
    value["config"]=asdict(cfg);value["completed_epochs"]=0
    point.mkdir(parents=True,exist_ok=False)
    source=point/"code";source.mkdir()
    for p in Path(__file__).parent.glob("*.py"):shutil.copy2(p,source/p.name)
    for name in ("checkpoint.pkl","initial_checkpoint.pkl"):
        with (point/name).open("wb") as handle:pickle.dump(value,handle,protocol=pickle.HIGHEST_PROTOCOL)
    space=OccupationSpace.build(value["states"],value["logits"])
    phi=space.init(jax.random.PRNGKey(0),"table",32)
    export_samples(point,jax.tree_util.tree_map(jnp.asarray,value["params"]),phi,"table",space,
        jnp.asarray(value["states"]),cfg,args.samples,args.sample_mcmc,args.sample_seed)
    write_json(point/"COMPLETE.json",dict(Z=0,completed_epochs=0,
        note="Identity coordinate map; exact HO Boltzmann weights on enumerated deltaE4 support; no optimization"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--couplings",nargs="+",type=int,default=list(range(8)))
    p.add_argument("--epochs",type=int,default=500)
    for name,default in (("batch",2048),("grad-accum",4),("microbatch",8),("mcmc",512),
        ("samples",100000),("sample-mcmc",8192),("eval-repeats",16),("eval-batch",2048),
        ("eval-mcmc",4096),("init-seed",42),("train-seed",7241),("sample-seed",43)):
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--eval-steps",nargs="+",type=int,default=[8,16])
    p.add_argument("--flow-lr",type=float,default=1e-3)
    p.add_argument("--state-lr",type=float,default=1e-3)
    p.add_argument("--cpu-smoke",action="store_true",help="Software checks only; never scientific scan results")
    args=p.parse_args()
    if any(z<0 or z>7 for z in args.couplings):p.error("couplings must be in 0..7")
    if not args.cpu_smoke and jax.default_backend()!="gpu":raise RuntimeError("GPU is required; --cpu-smoke is only for software validation")
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    manifest=root/"scan_settings.json"
    if manifest.exists():
        if json.loads(manifest.read_text())!=settings:raise ValueError("Existing scan settings differ; choose a new output directory")
    else:write_json(manifest,settings)
    initial_folder=root/"initializations";initial_folder.mkdir(exist_ok=True)
    subprocess.run([sys.executable,str(Path(__file__).with_name("ideal_reference.py")),"--output",str(root/"ideal_reference")],check=True)
    completed=[]
    for z in args.couplings:
        point=root/f"Z{z}";initial=initial_folder/f"Z{z}.pkl"
        if not initial.exists():save_initial(initial,z,args.init_seed)
        print(f"===== Z={z}: independent identity initialization; all 1232 Flow parameters trainable for Z>0 =====",flush=True)
        if not (point/"COMPLETE.json").is_file():
            if point.exists():raise RuntimeError(f"Incomplete point retained at {point}. Resume its newest checkpoint into a NEW directory with train_joint.py; do not overwrite it.")
            if z==0:zero_point(point,initial,args)
            else:
                cmd=[sys.executable,"-u",str(Path(__file__).with_name("train_joint.py")),
                    "--checkpoint",str(initial),"--output-dir",str(point),"--state-model","table",
                    "--target-epochs",str(args.epochs),"--mode","train","--require-n6",
                    "--batch",str(args.batch),"--grad-accum",str(args.grad_accum),"--microbatch",str(args.microbatch),
                    "--mcmc-steps",str(args.mcmc),"--samples",str(args.samples),
                    "--sample-mcmc-steps",str(args.sample_mcmc),"--seed",str(args.train_seed),
                    "--sample-seed",str(args.sample_seed),"--flow-lr",str(args.flow_lr),"--state-lr",str(args.state_lr)]
                if not args.cpu_smoke:cmd.append("--require-gpu")
                subprocess.run(cmd,check=True)
        from evaluate_point import evaluate
        for steps in args.eval_steps:
            destination=point/f"evaluation_rk4_{steps}"
            if not (destination/"COMPLETE.json").is_file():
                evaluate(point/"checkpoint.pkl",destination,args.eval_repeats,args.eval_batch,
                         args.eval_mcmc,args.microbatch,steps)
        final=json.loads((point/f"evaluation_rk4_{max(args.eval_steps)}"/"summary.json").read_text())
        if z==0:
            from ideal_reference import canonical,integrate_bins
            ideal=canonical()
            with np.load(point/"samples.npz",allow_pickle=False) as saved:
                x=saved["x"];zz=saved["z"]
            np.testing.assert_array_equal(x,zz)
            shell=((np.linalg.norm(x,axis=-1)>1)&(np.linalg.norm(x,axis=-1)<2)).sum(1)
            shell_se=float(shell.std(ddof=1)/np.sqrt(len(shell)))
            expected_shell=float(integrate_bins(np.array([1.,2.]),ideal)[0])
            e_error=abs(final["E"]["mean"]-ideal["E"])
            shell_error=abs(float(shell.mean())-expected_shell)
            checks=dict(exact_E=ideal["E"],estimated_E=final["E"],energy_error=e_error,
                shell_exact=expected_shell,shell_sample_mean=float(shell.mean()),shell_sampling_SE=shell_se,
                identity_max_error=float(np.max(abs(x-zz))),
                passed=bool(e_error<=5*final["E"]["SE"]+1e-6 and shell_error<=5*shell_se+1e-6),
                note="5-SE basic check; not proof of complete base-chain convergence")
            write_json(point/"Z0_analytic_check.json",checks)
            if not checks["passed"]:raise RuntimeError("Z=0 failed analytic check; inspect Z0/Z0_analytic_check.json before running interacting points")
        completed.append(dict(Z=z,epochs=final["completed_epochs"],F=final["F"]["mean"],F_SE=final["F"]["SE"],
            E=final["E"]["mean"],E_SE=final["E"]["SE"],shell=final["shell"]["mean"],Q5=final["Q5"]["mean"]))
        write_table(root/"flow_summary.tsv",completed)
    write_json(root/"FLOW_SCAN_COMPLETE.json",dict(couplings=args.couplings,epochs_per_positive_Z=args.epochs,
        note="Run matching PIMC separately; completion is not a claim of optimizer/chain convergence"))


if __name__=="__main__":main()
