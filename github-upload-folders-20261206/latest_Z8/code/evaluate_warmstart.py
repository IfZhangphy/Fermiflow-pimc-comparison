"""Isolated evaluator with explicit fresh seeds and checkpoint provenance."""
import argparse
import json
from pathlib import Path
import sys

import jax
from evaluate_point import evaluate
from experiment_io import digest,write_json


def main():
    sys.stdout.reconfigure(encoding="utf-8",errors="backslashreplace")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--repeats",type=int,default=16)
    p.add_argument("--steps",type=int,default=16);p.add_argument("--batch",type=int,default=2048)
    p.add_argument("--mcmc",type=int,default=4096);p.add_argument("--microbatch",type=int,default=8)
    p.add_argument("--require-gpu",action="store_true");args=p.parse_args()
    if args.require_gpu and jax.default_backend()!="gpu":raise RuntimeError("GPU evaluation required")
    summary=evaluate(args.checkpoint,args.output,args.repeats,args.batch,args.mcmc,args.microbatch,args.steps,args.seed)
    summary.update(evaluation_seed=args.seed,checkpoint_sha256=digest(args.checkpoint))
    write_json(args.output/"summary.json",summary)
    write_json(args.output/"COMPLETE.json",dict(Z=summary["Z"],flow_steps=args.steps,
        evaluation_seed=args.seed,checkpoint_sha256=digest(args.checkpoint)))


if __name__=="__main__":main()
