"""Sample Z8 geometry from an archived checkpoint without local-energy AD."""
import argparse
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"FermiFlow-code"))
import fermiflow_jax as ff
from experiment_io import finite, load_checkpoint
from joint_observables import signed_geometry
from occupation_model import OccupationSpace
from ode_kernels import make_kernels


def scale_from_history(history, count=20):
    kinetic = np.mean([row["K"] for row in history[-count:]])
    trap = np.mean([row["Vtrap"] for row in history[-count:]])
    coulomb = np.mean([row["Vee"] for row in history[-count:]])
    low = 0.0
    high = max(1.0, ((2*kinetic+coulomb)/(2*trap))**(1/3))
    for _ in range(80):
        scale = (low+high)/2
        if 2*trap*scale**4-coulomb*scale-2*kinetic > 0:
            high = scale
        else:
            low = scale
    return (low+high)/2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--mcmc-steps", type=int, default=65536)
    args = parser.parse_args()

    saved = load_checkpoint(args.checkpoint)
    epoch = saved["completed_epochs"]
    scale = scale_from_history(saved["history"])
    cfg = ff.Config(**saved["config"])
    cfg = cfg.__class__(**{**saved["config"], "batch": args.batch, "microbatch": 8,
                            "mcmc_steps": args.mcmc_steps})
    params = jax.tree_util.tree_map(jnp.asarray, saved["params"])
    states = jnp.asarray(saved["states"])
    space = OccupationSpace.build(states, saved["logits"])
    phi = space.init(jax.random.PRNGKey(0), "table", 32)
    draw, _, _ = make_kernels(cfg, states, space, "table", 0.)
    edges = np.linspace(0., 6., 41)
    per_repeat = []
    coordinates = []
    started = time.perf_counter()
    for repeat in range(args.repeats):
        key = jax.random.fold_in(jax.random.PRNGKey(93077), repeat)
        labels, _, x, _, acceptance = draw(params, phi, key)
        jax.block_until_ready(x)
        x = np.asarray(x)
        finite(x, "sampled coordinates")
        x = x*scale
        radii = np.linalg.norm(x, axis=-1)
        geom = signed_geometry(x[:, None], np.ones(args.batch), cfg.z_strength)
        density = np.histogram(radii, edges)[0]/(args.batch*np.diff(edges))
        cdf = np.r_[0., np.histogram(radii, edges)[0].cumsum()]/(args.batch*cfg.nup)
        rank_shell = np.asarray(geom["rank_shell_counts"])/args.batch
        peak = ((radii >= .6) & (radii < .9)).sum()/(args.batch*.3)
        valley = ((radii >= 1.2) & (radii < 1.5)).sum()/(args.batch*.3)
        per_repeat.append({
            "shell": float(geom["shell_count"]/args.batch),
            "shell_first": float(rank_shell[0]),
            "shell_second": float(rank_shell[1]),
            "double_inner": float(geom["inner_occupancy"][2]/args.batch),
            "Q5": float(geom["outer_fivefold_order"]/args.batch),
            "radial_gap": float(geom["radial_gap"]/args.batch),
            "peak": float(peak),
            "valley": float(valley),
            "peak_minus_valley": float(peak-valley),
        })
        coordinates.append(x)
        np.savez_compressed(args.output.with_name(f"{args.output.stem}_samples.npz"),
                            x=np.asarray(coordinates), edges=edges, scale=scale)
        print(f"repeat={repeat+1}/{args.repeats} acceptance={float(acceptance):.4f} "
              f"shell={per_repeat[-1]['shell']:.5f} elapsed={time.perf_counter()-started:.1f}s",
              flush=True)

    summary = {}
    for name in per_repeat[0]:
        values = np.array([row[name] for row in per_repeat])
        summary[name] = dict(mean=float(values.mean()),
                             SE=float(values.std(ddof=1)/np.sqrt(len(values))))
    with np.load(args.reference_dir/"pimc_radial_reference.npz") as ref:
        radial_reference = {
            "edges": ref["radial_edges"],
            "density": ref["density"],
            "density_SE": ref["density_SE"],
            "cdf": ref["cdf"],
            "cdf_SE": ref["cdf_SE"],
        }
    with np.load(args.reference_dir/"pimc_joint_reference.npz") as ref:
        joint = {
            key: float(ref["group1_"+key]) for key in (
                "shell_count", "outer_fivefold_order", "radial_gap")
        }
        joint.update({
            key+"_SE": float(ref["group1_"+key+"_SE"]) for key in (
                "shell_count", "outer_fivefold_order", "radial_gap")
        })
        joint["shell_second"] = float(ref["group1_rank_shell_counts"][1])
        joint["shell_second_SE"] = float(ref["group1_rank_shell_counts_SE"][1])
        joint["double_inner"] = float(ref["group1_inner_occupancy"][2])
        joint["double_inner_SE"] = float(ref["group1_inner_occupancy_SE"][2])
    report = dict(epoch=epoch, scale=scale, scale_method="virial optimum from final 20 checkpoint training rows",
                  repeats=args.repeats, batch=args.batch, samples=args.repeats*args.batch,
                  mcmc_steps=args.mcmc_steps, elapsed_seconds=time.perf_counter()-started,
                  flow=summary, PIMC_primitive_M56=joint,
                  PIMC_radial_SC_P16=radial_reference,
                  note="No independent local-energy evaluation was run. Free energy is not re-estimated.")
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: {"mean": v["mean"], "SE": v["SE"]} for k, v in summary.items()},
                     indent=2), flush=True)
    print(f"scale={scale:.8f}; report={args.output}", flush=True)


if __name__ == "__main__":
    main()
