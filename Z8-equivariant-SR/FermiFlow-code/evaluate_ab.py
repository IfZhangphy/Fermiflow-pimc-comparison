"""Evaluate the initial checkpoint and both arms with common random seeds."""
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import fermiflow_jax as ff
from breathing import compare, summarize
from experiment_io import finite, load_checkpoint, write_json, write_table
from joint_observables import signed_geometry
from occupation_model import OccupationSpace, entropy
from ode_kernels import make_kernels


def evaluate(checkpoint, output, smoke):
    saved = load_checkpoint(checkpoint)
    repeats, batch, steps, mcmc = (4, 8, 2, 16) if smoke else (16, 2048, 16, 65536)
    cfg = replace(ff.Config(**saved["config"]), batch=batch, microbatch=min(batch, 8),
        mcmc_steps=mcmc, flow_steps=steps)
    params = jax.tree_util.tree_map(jnp.asarray, saved["params"])
    states = jnp.asarray(saved["states"])
    space = OccupationSpace.build(states, saved["logits"])
    phi = space.init(jax.random.PRNGKey(0), "table", 32)
    S = float(entropy(space.log_probs(phi, "table")))
    draw, energy, _ = make_kernels(cfg, states, space, "table", 0.)
    output.mkdir()
    rows, coords, components, state_ids = [], [], [], []
    for repeat in range(repeats):
        key = jax.random.fold_in(jax.random.PRNGKey(93077), repeat)
        labels, _, x, _, acceptance = draw(params, phi, key)
        c = np.asarray(energy(params, labels, x))
        x = np.asarray(x)
        finite((c, x), "held-out evaluation")
        obs = signed_geometry(x[:, None], np.ones(batch), cfg.z_strength)
        rank = obs["rank_shell_counts"]/batch
        e, k, trap, vee = c.mean(axis=0)
        row = dict(repeat=repeat, E=float(e), F=float(e-S/cfg.beta), S=S,
            K=float(k), Vtrap=float(trap), Vee=float(vee),
            shell=float(obs["shell_count"]/batch), shell_first=float(rank[0]),
            shell_second=float(rank[1]), double_inner=float(obs["inner_occupancy"][2]/batch),
            Q5=float(obs["outer_fivefold_order"]/batch), close_pair=float(obs["close_pair_count"]/batch),
            radial_gap=float(obs["radial_gap"]/batch), acceptance=float(acceptance))
        rows.append(row)
        coords.append(x)
        state_ids.append(np.asarray(labels))
        components.append(c[:, 1:].mean(axis=0))
        print(f"eval {repeat+1}/{repeats} F={row['F']:.7f} shell={row['shell']:.5f}", flush=True)
        write_table(output/"repeats.tsv", rows)
    coords = np.asarray(coords)
    with np.load(Path(__file__).parent/"references/pimc_radial_reference.npz", allow_pickle=False) as ref:
        edges, reference = ref["radial_edges"], ref["cdf"]
    dilation_rows, cdfs = compare(coords, np.ones(coords.shape[:2]), np.asarray(components),
        S, 0., np.zeros_like(edges), edges)
    for row in dilation_rows:
        batch_x = coords[row["repeat"]] * row["scale"]
        obs = signed_geometry(batch_x[:, None], np.ones(batch), cfg.z_strength)
        row.update(shell_first=float(obs["rank_shell_counts"][0]/batch),
                   shell_second=float(obs["rank_shell_counts"][1]/batch),
                   double_inner=float(obs["inner_occupancy"][2]/batch),
                   radial_gap=float(obs["radial_gap"]/batch),
                   Q5=float(obs["outer_fivefold_order"]/batch))
        radii = np.linalg.norm(batch_x, axis=-1)
        for name, lo, hi in (("inner_peak_density", .6, .9), ("valley_density", 1.2, 1.5)):
            row[name] = float(np.sum((radii >= lo) & (radii < hi))/(batch*(hi-lo)))
        row["peak_minus_valley"] = row["inner_peak_density"] - row["valley_density"]
    write_table(output/"breathing_repeats.tsv", dilation_rows)
    write_json(output/"breathing.json", summarize(dilation_rows, cdfs, edges, reference))
    np.savez_compressed(output/"samples.npz", x=coords, state_indices=state_ids, edges=edges, cdf_before=cdfs[0],
        cdf_scaled=cdfs[1], PIMC_cdf=reference)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output, args.smoke)
