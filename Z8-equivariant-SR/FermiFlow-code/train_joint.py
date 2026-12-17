"""Joint ODE/occupation training with exact initial prior and exploration correction."""

import argparse
import csv
from dataclasses import asdict, replace
from pathlib import Path
import shutil
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import fermiflow_jax as ff
import correlation_field
import equivariant_field
from occupation_model import OccupationSpace, entropy, state_gradient
from ode_kernels import make_kernels, adam_init, adam_update, physical_observables
from sr import make_update, score_moments
from experiment_io import (ARCHITECTURE, MATH_FILES, compile_checked, digest, finite,
    load_checkpoint, save_checkpoint, timed, validate_old_checkpoint, write_json, write_table)

PREVIOUS_SR_SOURCES = {
    "sr.py": "58c77ee081d2528259401052c708a529ed8c9bbe2cc3a5eec7a13ac246f28268",
    "train_joint.py": "9e3bb7c94882cb2305b146df5629d254e681b3ce16dc19c40c063b88b5ed5028",
}


def flow_trust_cap(settings, epoch):
    cap = settings["sr_max_norm"]
    schedule = settings.get("sr_flow_schedule")
    if schedule is None:
        return cap
    phase = np.clip((epoch-schedule["first"])/(schedule["last"]-schedule["first"]), 0., 1.)
    end = schedule["final_radius_fraction"]
    return cap*(end + .5*(1-end)*(1+np.cos(np.pi*phase)))**2


def export_samples(root, flow, phi, kind, space, states, cfg, total, steps, seed):
    cfg = replace(cfg, mcmc_steps=steps)
    draw, _, _ = make_kernels(cfg, states, space, kind, 0.)
    positions, bases, labels, rates = [], [], [], []
    print(f"Exporting TARGET-distribution samples: {total}, MCMC={steps}", flush=True)
    for i, offset in enumerate(range(0, total, cfg.batch)):
        indices, z, x, weights, acceptance = draw(flow, phi, jax.random.fold_in(jax.random.PRNGKey(seed), i))
        jax.block_until_ready(x)
        finite((z, x), "export")
        take = min(cfg.batch, total-offset)
        positions.append(np.asarray(x)[:take]); bases.append(np.asarray(z)[:take]); labels.append(np.asarray(indices)[:take])
        rates.append(float(acceptance))
    x, z, ids = map(np.concatenate, (positions, bases, labels))
    logp = np.asarray(space.log_probs(phi, kind))
    np.savez_compressed(root / "samples.npz", x=x, z=z, state_indices=ids, states=np.asarray(states),
        logits=logp, config_json=__import__("json").dumps(asdict(cfg)),
        metadata_json=__import__("json").dumps(dict(architecture=ARCHITECTURE, state_model=kind,
            sampling_seed=seed, acceptance=float(np.mean(rates)), sampling_SE_only=True,
            exploration=0., sampled_from="target occupation model; no importance correction needed")))
    write_table(root / "sample_statistics.tsv", [dict(observable=n, mean=float(v.mean()),
        sampling_SE=float(v.std(ddof=1)/np.sqrt(len(v)))) for n, v in physical_observables(x).items()])


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--state-model", choices=("table", "autoregressive"), default="autoregressive")
    parser.add_argument("--target-epochs", type=int, default=200)
    parser.add_argument("--mode", choices=("pilot", "train"), default="pilot")
    for name, default in (("ar-width", 32), ("batch", 2048), ("grad-accum", 4), ("microbatch", 8),
                          ("mcmc-steps", 512), ("samples", 100000), ("sample-mcmc-steps", 8192),
                          ("seed", 7241), ("sample-seed", 43)):
        parser.add_argument("--"+name, type=int, default=default)
    for name, default in (("flow-lr", 1e-4), ("state-lr", 1e-3), ("exploration", .2),
                          ("baseline-decay", .9), ("max-compiled-gib", 24.)):
        parser.add_argument("--"+name, type=float, default=default)
    parser.add_argument("--laplacian-backend", choices=("fwdlap", "jvp", "auto"), default="fwdlap")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--require-n6", action="store_true")
    parser.add_argument("--flow-lr-end", type=float)
    parser.add_argument("--ode-steps", type=int)
    parser.add_argument("--optimizer", choices=("adam", "sr"))
    parser.add_argument("--append-post", choices=("shape_post", "free_post", equivariant_field.KIND))
    parser.add_argument("--inward-feature", action="store_true")
    parser.add_argument("--sr-damping", type=float, default=1e-3)
    parser.add_argument("--sr-max-norm", type=float, default=1e-4)
    parser.add_argument("--sr-step-size", type=float, default=.1)
    parser.add_argument("--sr-final-radius-fraction", type=float,
                        help="Cosine schedule for the flow SR radius over the new training segment")
    args = parser.parse_args()
    if min(args.target_epochs, args.batch, args.grad_accum, args.microbatch, args.mcmc_steps,
           args.samples, args.sample_mcmc_steps, args.ar_width) < 1 or (args.ode_steps is not None and args.ode_steps < 1):
        parser.error("positive sizes/epochs/steps required")
    if not (0 < args.exploration < 1 and 0 <= args.baseline_decay < 1):
        parser.error("exploration must be in (0,1), baseline decay in [0,1)")
    if not all(np.isfinite(v) and v > 0 for v in (args.flow_lr, args.state_lr, args.max_compiled_gib)):
        parser.error("positive finite learning rates/memory budget required")
    if args.flow_lr_end is not None and not 0 < args.flow_lr_end <= args.flow_lr:
        parser.error("Final flow learning rate must be positive and no larger than the initial rate")
    if not all(np.isfinite(v) and v > 0 for v in (args.sr_damping, args.sr_max_norm, args.sr_step_size)):
        parser.error("Positive finite SR damping, squared norm cap and step size required")
    if args.sr_final_radius_fraction is not None and not 0 < args.sr_final_radius_fraction <= 1:
        parser.error("SR final radius fraction must be in (0, 1]")
    if args.require_gpu and jax.default_backend() != "gpu":
        raise RuntimeError("CUDA required but not selected")
    root = args.output_dir.resolve()
    if root.exists():
        raise FileExistsError(root)
    if args.resume_checkpoint:
        if args.flow_lr_end is not None or args.ode_steps is not None or args.optimizer is not None or args.append_post or args.inward_feature:
            parser.error("Resume inherits optimizer and ODE settings")
        saved = load_checkpoint(args.resume_checkpoint)
        if saved.get("architecture") != ARCHITECTURE:
            raise ValueError("Resume requires this joint-training checkpoint schema")
        for name in MATH_FILES:
            archived_hash = saved["metadata"]["source_files"][name]
            if (archived_hash != digest(Path(__file__).with_name(name)) and
                    archived_hash != PREVIOUS_SR_SOURCES.get(name)):
                raise ValueError(f"Mathematical source changed: {name}")
        cfg = ff.Config(**saved["config"])
        start = saved["completed_epochs"]
        settings = dict(saved["metadata"]["settings"])
        if args.target_epochs <= start:
            raise ValueError("Absolute target must increase")
        if settings.get("optimizer") != "sr" and any(int(saved[k]["step"]) != start
                for k in ("optimizer_flow", "optimizer_state")):
            raise ValueError("Adam counters must match completed epochs")
        kind = saved["state_model_kind"]
        prior = saved["reference_logits"]
        flow = jax.tree_util.tree_map(jnp.asarray, saved["params"])
        phi = jax.tree_util.tree_map(jnp.asarray, saved["state_model_params"])
        opt_flow = jax.tree_util.tree_map(jnp.asarray, saved["optimizer_flow"])
        opt_state = jax.tree_util.tree_map(jnp.asarray, saved["optimizer_state"])
        key = jnp.asarray(saved["training_key"])
        baselines = np.asarray(saved["baselines"]).copy()
        seen = np.asarray(saved["baseline_counts"]).copy()
        global_baseline = float(saved["global_baseline"])
        metric_baseline = np.asarray(saved["metric_baseline"]).copy()
        history = list(saved["history"])
        if [row["epoch"] for row in history] != list(range(1, start+1)):
            raise ValueError("Incomplete resume history")
        original_initial = args.resume_checkpoint.parent / "initial_checkpoint.pkl"
        initial = load_checkpoint(original_initial)
        if initial["config"] != saved["config"] or initial["completed_epochs"] != 0:
            raise ValueError("Original initial joint checkpoint is missing or incompatible")
        reference_info = dict(resume_from=str(args.resume_checkpoint.resolve()), source_sha256=digest(args.resume_checkpoint))
    else:
        saved = load_checkpoint(args.checkpoint)
        old_cfg = validate_old_checkpoint(saved)
        cfg = replace(old_cfg, batch=args.batch, grad_accum=args.grad_accum, microbatch=args.microbatch,
                      flow_steps=args.ode_steps if args.ode_steps is not None else old_cfg.flow_steps,
                      mcmc_steps=args.mcmc_steps, laplacian_backend=args.laplacian_backend, state_samples_per_state=0)
        settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        if args.mode == "pilot":
            args.target_epochs = min(args.target_epochs, 5)
            settings["samples"] = min(args.samples, 1024)
        start = 0; kind = args.state_model; prior = np.asarray(saved["logits"])
        flow = jax.tree_util.tree_map(jnp.asarray, saved["params"])
        key = jax.random.PRNGKey(args.seed)
        if args.inward_feature:
            head = flow["environment"]["one"]
            w1, w2 = head["weights"]
            head["weights"] = (jnp.concatenate((w1, jnp.zeros_like(w1[:1])), axis=0), w2)
        if args.append_post:
            head_key = jax.random.fold_in(key, 1701)
            head = (equivariant_field.init_parameters(head_key) if args.append_post == equivariant_field.KIND
                    else correlation_field.init_parameters(head_key, width=8))
            flow = {"source": flow, args.append_post: head}
        history = []
        initial = None
        opt_flow = adam_init(flow)
        finite(saved["logits"], "reference probabilities")
        fallback = float(saved.get("history", [{}])[-1].get("E", np.mean(saved["state_energies"]))) if saved.get("history") else float(np.mean(saved["state_energies"]))
        baselines = np.full(len(prior), fallback)
        seen = np.zeros(len(prior), dtype=np.int64)
        global_baseline = fallback
        metric_baseline = np.array([fallback, 0., 0., fallback])
        reference_info = dict(source=str(args.checkpoint.resolve()), sha256=digest(args.checkpoint),
                              flow_weights_loaded=True, old_Adam_loaded=False)
    if args.require_n6 and (cfg.nup, cfg.ndown, cfg.beta, cfg.delta_e, cfg.hidden_layers) != (6, 0, 6., 4., 1):
        raise ValueError("Expected one-hidden-layer N6 beta6 deltaE4 composite ODE checkpoint")
    if not 0 <= cfg.z_strength <= 8:
        raise ValueError("Coupling ladder requires 0 <= Z <= 8")
    states, energies = np.asarray(saved["states"]), np.asarray(saved["state_energies"])
    if args.require_n6 and len(states) != 524:
        raise ValueError("The matched N6 deltaE4 comparison requires exactly 524 reference states")
    space = OccupationSpace.build(states, prior)
    use_sr = settings.get("optimizer") == "sr"
    if use_sr and (kind != "table" or settings.get("flow_lr_end") is not None):
        parser.error("SR uses table occupations and its own step-size control")
    if args.sr_final_radius_fraction is not None:
        if not use_sr or args.target_epochs-start < 2:
            parser.error("SR radius schedule requires SR and at least two new updates")
        settings["sr_flow_schedule"] = dict(first=start+1, last=args.target_epochs,
                                           final_radius_fraction=args.sr_final_radius_fraction)
    if not args.resume_checkpoint:
        phi = space.init(jax.random.PRNGKey(args.seed+1), kind, args.ar_width)
        opt_state = adam_init(phi)
        difference = np.max(abs(np.asarray(space.log_probs(phi, kind))-np.asarray(jax.nn.log_softmax(jnp.asarray(prior)))))
        if difference > 1e-10:
            raise RuntimeError("AR initialization does not preserve reference mixture")
    root.mkdir(parents=True, exist_ok=False)
    (root / "code").mkdir()
    for path in Path(__file__).parent.glob("*.py"):
        shutil.copy2(path, root / "code" / path.name)
    settings.setdefault("schedule_epochs", args.target_epochs)
    settings.update(target_epochs=args.target_epochs, output_dir=str(root))
    metadata = dict(architecture=ARCHITECTURE, config=asdict(cfg), settings=settings,
        reference=reference_info, shared_ODE_across_states=True, state_model=kind,
        initial_distribution="exact reference conditional prior plus zero neural residual",
        exploration_corrected=True, per_state_baseline="previous updates only, exact state-gradient correction",
        entropy="exact on the enumerated common support", optimizer="block-diagonal SR" if use_sr else "independent Adam for flow and occupations",
        source_files={p.name: digest(p) for p in sorted((root / "code").glob("*.py"))},
        devices=[str(d) for d in jax.devices()], jax=jax.__version__)
    write_json(root / "run.json", metadata)

    def snapshot(epoch):
        return dict(architecture=ARCHITECTURE, config=asdict(cfg), metadata=metadata,
            state_model_kind=kind, reference_logits=prior, states=states, state_energies=energies,
            params=flow, state_model_params=phi, logits=space.log_probs(phi, kind),
            optimizer_flow=opt_flow, optimizer_state=opt_state, training_key=key,
            completed_epochs=epoch, history=history, baselines=baselines,
            baseline_counts=seen, global_baseline=global_baseline, metric_baseline=metric_baseline)
    if initial is None:
        save_checkpoint(root / "initial_checkpoint.pkl", snapshot(0))
    else:
        shutil.copy2(original_initial, root / "initial_checkpoint.pkl")
    print(f"state_model={kind} devices={jax.devices()} ODE={cfg.flow_solver} steps={cfg.flow_steps} "
          f"MLP_hidden_layers={cfg.hidden_layers} N={cfg.nup} states={len(states)} "
          f"effective_batch={cfg.batch*cfg.grad_accum} updates={start}->{args.target_epochs} "
          f"flow_parameters={sum(v.size for v in jax.tree_util.tree_leaves(flow))} "
          f"occupation_parameters={sum(v.size for v in jax.tree_util.tree_leaves(phi))}", flush=True)
    draw, energy, flow_gradient = make_kernels(cfg, states, space, kind, settings["exploration"])
    phi_gradient = jax.jit(lambda pp, ee, ii, ww, bb: state_gradient(space, pp, kind, ee, ii, ww, bb, cfg.beta))
    @jax.jit
    def update_flow(pp, gg, oo, rate):
        updated, opt, norm = adam_update(pp, gg, oo, rate)
        delta = jax.tree_util.tree_map(lambda a, b: a-b, updated, pp)
        step_norm = jnp.sqrt(sum(jnp.sum(v*v) for v in jax.tree_util.tree_leaves(delta)))
        return updated, opt, norm, step_norm
    update_state = jax.jit(lambda pp, gg, oo: adam_update(pp, gg, oo, settings["state_lr"]))
    limit = settings["max_compiled_gib"]
    shape_x = jax.ShapeDtypeStruct((cfg.batch, cfg.nup, 2), jnp.float64)
    shape_i = jax.ShapeDtypeStruct((cfg.batch,), jnp.int32)
    shape_v = jax.ShapeDtypeStruct((cfg.batch,), jnp.float64)
    draw = compile_checked(draw, (flow, phi, key), root, "draw", limit)
    energy = compile_checked(energy, (flow, shape_i, shape_x), root, "energy", limit)
    phi_gradient = compile_checked(phi_gradient, (phi, shape_v, shape_i, shape_v, jnp.asarray(baselines)), root, "state_gradient", limit)
    if use_sr:
        nflow = sum(v.size for v in jax.tree_util.tree_leaves(flow))
        metric_batch = compile_checked(score_moments(cfg, states), (flow, shape_i, shape_x, shape_v, shape_v),
            root, "sr_score_moments", limit)
        vector = jax.ShapeDtypeStruct((nflow,), jnp.float64)
        update_sr = compile_checked(make_update(settings["sr_damping"], settings["sr_max_norm"], settings["sr_step_size"]),
            (flow, phi, vector, jax.tree_util.tree_map(jnp.zeros_like, phi),
             jax.ShapeDtypeStruct((), jnp.float64), vector, jax.ShapeDtypeStruct((nflow, nflow), jnp.float64),
             jax.ShapeDtypeStruct((), jnp.float64)),
            root, "sr_update", limit)
    else:
        flow_gradient = compile_checked(flow_gradient, (flow, shape_i, shape_x, shape_v), root, "flow_gradient", limit)
        update_flow = compile_checked(update_flow, (flow, jax.tree_util.tree_map(jnp.zeros_like, flow), opt_flow,
            jnp.asarray(settings["flow_lr"], dtype=jnp.float64)), root, "flow_update", limit)
        update_state = compile_checked(update_state, (phi, jax.tree_util.tree_map(jnp.zeros_like, phi), opt_state), root, "state_update", limit)
    fields = ["epoch", "F", "E", "K", "Vtrap", "Vee", "S", "top_probability", "visited_this_update", "visited_total",
              "importance_ESS_fraction", "acceptance", "flow_gradient_norm", "state_gradient_norm", "seconds",
              "flow_lr", "flow_clip_multiplier", "flow_update_norm", "virial", "state_update_norm",
              "sr_flow_multiplier", "sr_state_multiplier", "sr_flow_damped_norm2", "sr_state_damped_norm2",
              "sr_flow_metric_norm2", "sr_state_metric_norm2", "sr_flow_cap"]
    with (root / "training.tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader(); writer.writerows(history); handle.flush()
        for epoch in range(start+1, args.target_epochs+1):
            begin = time.perf_counter()
            g_flow = jax.tree_util.tree_map(jnp.zeros_like, flow)
            g_state = jax.tree_util.tree_map(jnp.zeros_like, phi)
            moments = None
            logp = space.log_probs(phi, kind)
            S = float(entropy(logp))
            sums = np.zeros(4); counts = np.zeros(len(states), dtype=np.int64); state_sum = np.zeros(len(states))
            rates = []; weights_all = []
            baseline_array = jnp.asarray(baselines)
            for _ in range(cfg.grad_accum):
                key, subkey = jax.random.split(key)
                (indices, z, x, weights, acceptance), _ = timed(draw, flow, phi, subkey)
                finite(x, "sampled coordinates")
                components, _ = timed(energy, flow, indices, x)
                finite(components, "local energy")
                residual = components[:, 0]-baseline_array[indices]
                if use_sr:
                    batch_moments = metric_batch(flow, indices, x, weights, residual)
                    moments = batch_moments if moments is None else tuple(a+b for a,b in zip(moments, batch_moments))
                else:
                    gf, _ = timed(flow_gradient, flow, indices, x, jax.lax.stop_gradient(weights*residual))
                    finite(gf, "flow gradient")
                    g_flow = jax.tree_util.tree_map(jnp.add, g_flow, gf)
                gs, _ = timed(phi_gradient, phi, components[:, 0], indices, weights, baseline_array)
                finite(gs, "occupation gradient")
                g_state = jax.tree_util.tree_map(jnp.add, g_state, gs)
                host_c, host_i, host_w = np.asarray(components), np.asarray(indices), np.asarray(weights)
                # Exact constant control variate: sum_n p(n)=1. The baseline is
                # from previous updates, so this removes mass-noise without bias.
                sums += np.mean((host_c-metric_baseline)*host_w[:, None], axis=0)
                counts += np.bincount(host_i, minlength=len(states))
                state_sum += np.bincount(host_i, weights=host_c[:, 0], minlength=len(states))
                rates.append(float(acceptance)); weights_all.append(host_w)
            g_state = jax.tree_util.tree_map(lambda v: v/cfg.grad_accum, g_state)
            if use_sr:
                grad_flow, mass, first, second = moments
                flow_cap = float(flow_trust_cap(settings, epoch))
                flow, phi, diagnostics = update_sr(flow, phi, grad_flow/cfg.grad_accum,
                    g_state, mass, first, second, jnp.asarray(flow_cap, dtype=jnp.float64))
                finite(diagnostics, "SR step")
                update_fields = {name: float(value) for name, value in diagnostics.items()}
                update_fields["sr_flow_cap"] = flow_cap
                if (update_fields["sr_flow_damped_norm2"] > flow_cap*(1+1e-8) or
                        update_fields["sr_state_damped_norm2"] > settings["sr_max_norm"]*(1+1e-8)):
                    raise RuntimeError("SR update exceeded the configured trust region")
            else:
                g_flow = jax.tree_util.tree_map(lambda v: v/cfg.grad_accum, g_flow)
                last_rate = settings.get("flow_lr_end")
                rate = settings["flow_lr"]
                if last_rate is not None:
                    phase = min((epoch-1)/max(settings["schedule_epochs"]-1, 1), 1.)
                    rate = last_rate + .5*(rate-last_rate)*(1+np.cos(np.pi*phase))
                flow, opt_flow, flow_norm, step_norm = update_flow(flow, g_flow, opt_flow, jnp.asarray(rate, dtype=jnp.float64))
                phi, opt_state, state_norm = update_state(phi, g_state, opt_state)
                update_fields = dict(flow_gradient_norm=float(flow_norm), state_gradient_norm=float(state_norm),
                    flow_lr=float(rate), flow_clip_multiplier=min(1.,1./(float(flow_norm)+1e-12)),
                    flow_update_norm=float(step_norm))
            jax.block_until_ready((flow, phi))
            finite((flow, phi), "updated joint parameters")
            values = metric_baseline+sums/cfg.grad_accum
            observed = counts>0
            estimates = state_sum/np.maximum(counts, 1)
            decay = settings["baseline_decay"]
            baselines = np.where(observed, np.where(seen>0, decay*baselines+(1-decay)*estimates, estimates), baselines)
            seen += counts
            global_baseline = decay*global_baseline+(1-decay)*values[0]
            baselines = np.where(seen>0, baselines, global_baseline)
            weights = np.concatenate(weights_all)
            row = dict(epoch=epoch, F=values[0]-S/cfg.beta, E=values[0], K=values[1], Vtrap=values[2], Vee=values[3],
                S=S, top_probability=float(jnp.exp(logp).max()), visited_this_update=int(observed.sum()), visited_total=int((seen>0).sum()),
                importance_ESS_fraction=float(weights.sum()**2/np.sum(weights**2)/len(weights)), acceptance=float(np.mean(rates)),
                seconds=time.perf_counter()-begin, virial=float(2*values[2]-values[3]-2*values[1]), **update_fields)
            history.append(row); writer.writerow(row); handle.flush()
            metric_baseline = values.copy()
            if epoch <= 5 or epoch % 10 == 0 or epoch == args.target_epochs:
                print(f"epoch={epoch:04d} F={row['F']:.6f} E={row['E']:.6f} S={S:.6f} "
                      f"R={row['virial']:+.4f} update={row['flow_update_norm']:.3g} seconds={row['seconds']:.2f}", flush=True)
            if epoch % 50 == 0:
                save_checkpoint(root / f"checkpoint_epoch_{epoch:04d}.pkl", snapshot(epoch))
    save_checkpoint(root / "checkpoint.pkl", snapshot(args.target_epochs))
    export_samples(root, flow, phi, kind, space, states, cfg, settings["samples"], settings["sample_mcmc_steps"], settings["sample_seed"])
    p = np.asarray(jnp.exp(space.log_probs(phi, kind)))
    write_table(root / "state_probabilities.tsv", [dict(state=i, HO_energy=float(energies[i]), probability=float(p[i]),
        energy_baseline=float(baselines[i]), observations=int(seen[i])) for i in range(len(states))])
    write_json(root / "COMPLETE.json", dict(completed_epochs=args.target_epochs, state_model=kind,
        note="Execution complete; final independent suite evaluation still required"))
    print(f"TRAIN COMPLETE: {root}", flush=True)


if __name__ == "__main__":main()
