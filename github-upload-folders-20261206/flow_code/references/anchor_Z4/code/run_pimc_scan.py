"""Independent N6 coupling chains with unchanged native PIMC transitions."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

CASE = Path(__file__).resolve().parents[1]
JOINT = Path(__file__).resolve().parent / "pimc"


def run_chain(args):
    sys.path.insert(0, str(JOINT))
    from fermion_pimc_2d import PIMCConfig, run_pimc, save_result
    from run_joint_pimc import RecordingSweep
    from tools.run_pimc_radial_convergence import load_sweep
    cfg = PIMCConfig(nup=6, beta=6., z_strength=args.Z, slices=args.M,
        warmup=args.warmup, sweeps=args.sweeps, measure_every=5, blocks=40,
        seed=args.seed, progress_every=max(1,(args.warmup+args.sweeps)//10),
        output_dir=str(args.output))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"config.json").write_text(json.dumps(asdict(cfg),indent=2),encoding="utf-8")
    recorder = RecordingSweep(load_sweep(JOINT/("tools/pimc_sweep.dll" if os.name=="nt" else "tools/pimc_sweep.so")),cfg,args.output)
    started = time.perf_counter()
    try:
        result = run_pimc(cfg,sweep_backend=recorder)
    finally:
        recorder.flush()
    import numpy as np
    np.testing.assert_array_equal(recorder.signs,result["sign_trace"])
    assert recorder.count==result["measurements"]
    save_result(result,args.output)
    metadata = dict(measurements=recorder.count,seconds=time.perf_counter()-started,
        native_status=result["status"],
        two_slice_nonnegative_weight_expected=(args.M==2),
        note="M=2 kernel product is det(K_AB)*det(K_BA)>=0; native SIGN_FROZEN alone is not an ergodicity diagnosis here.",
        source_sha256={str(p.name):hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (JOINT/"fermion_pimc_2d.py",JOINT/("tools/pimc_sweep.dll" if os.name=="nt" else "tools/pimc_sweep.so"))})
    (args.output/"COMPLETE.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(json.dumps(dict(Z=args.Z,M=args.M,seed=args.seed,E=result["energy"],
        E_SE=result["energy_error"],sign=result["average_sign"],
        status=result["status"],seconds=metadata["seconds"])),flush=True)


def main():
    global CASE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--chain",action="store_true")
    parser.add_argument("--Z",type=int,default=0)
    parser.add_argument("--M",type=int,default=2)
    parser.add_argument("--seed",type=int,default=3101)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--couplings",nargs="+",type=int,default=list(range(8)))
    parser.add_argument("--slices",nargs="+",type=int,default=[24,40,56])
    parser.add_argument("--seeds",nargs="+",type=int,default=[3101,3202,3303])
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--warmup",type=int,default=10000)
    parser.add_argument("--sweeps",type=int,default=60000)
    args=parser.parse_args()
    if args.chain:
        if args.output is None: parser.error("--chain requires --output")
        run_chain(args); return
    if args.output_root is not None: CASE=args.output_root.resolve()
    if os.name!="nt" and not (JOINT/"tools/pimc_sweep.so").is_file():
        import shutil
        compiler=shutil.which("cc") or shutil.which("gcc")
        if compiler is None: raise RuntimeError("PIMC requires cc/gcc; no packages are installed automatically")
        subprocess.run([compiler,"-O3","-shared","-fPIC",str(JOINT/"tools/pimc_sweep.c"),"-o",str(JOINT/"tools/pimc_sweep.so"),"-lm"],check=True)
    (CASE/"logs").mkdir(parents=True,exist_ok=True)
    tasks=[(z,m,seed) for z in args.couplings for m in args.slices for seed in args.seeds]
    if 0 in args.couplings:
        tasks=[(0,2,seed) for seed in args.seeds]+tasks
    status={"settings":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},"total":len(tasks),"finished":0,"results":[]}
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONUNBUFFERED="1")
    def one(task):
        z,m,seed=task; name=f"Z{z}_M{m}_seed{seed}"
        folder=CASE/"data/pimc"/f"Z{z}"/f"M{m}_seed{seed}"
        if (folder/"COMPLETE.json").is_file():
            old=json.loads((folder/"config.json").read_text())
            if (old["warmup"],old["sweeps"])!=(args.warmup,args.sweeps):
                raise ValueError(f"completed chain has different budget: {folder}")
            return dict(name=name,reused=True,exit_code=0)
        if folder.exists(): raise FileExistsError(f"Incomplete output will not be overwritten: {folder}")
        cmd=[sys.executable,"-u",str(Path(__file__)),"--chain","--Z",str(z),"--M",str(m),
             "--seed",str(seed),"--warmup",str(args.warmup),"--sweeps",str(args.sweeps),"--output",str(folder)]
        start=time.perf_counter()
        with (CASE/"logs"/f"{name}.log").open("w",encoding="utf-8") as log:
            print("START",name,flush=True)
            proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
        result=dict(name=name,reused=False,exit_code=proc.returncode,seconds=time.perf_counter()-start)
        print("END",json.dumps(result),flush=True)
        return result
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(one,task) for task in tasks]):
            status["results"].append(future.result());status["finished"]+=1
            status["status"]="complete" if status["finished"]==len(tasks) else "running"
            (CASE/"logs/pimc_scan_status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    if any(r["exit_code"] for r in status["results"]):raise SystemExit("Some chains failed; see per-chain logs")


if __name__=="__main__":main()
