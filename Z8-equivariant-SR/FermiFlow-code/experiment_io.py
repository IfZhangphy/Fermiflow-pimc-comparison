"""Experiment I/O, source validation and compiler buffer checks."""

import csv
import hashlib
import json
from pathlib import Path
import pickle
import time

import jax
import numpy as np

import fermiflow_jax as ff

ARCHITECTURE = "n6-z-scan-composite-ode-v1"
MATH_FILES = ("fermiflow_jax.py", "environment_field.py", "correlation_field.py", "post_field.py",
              "occupation_model.py", "ode_kernels.py", "sr.py", "train_joint.py", "equivariant_field.py")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_table(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(rows)


def save_checkpoint(path, value):
    value = jax.tree_util.tree_map(lambda v: np.asarray(v) if isinstance(v, jax.Array) else v, value)
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def load_checkpoint(path):
    with Path(path).open("rb") as handle:
        return pickle.load(handle)  # Explicitly selected, trusted project checkpoints only.


def finite(value, label):
    if not all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(value)):
        raise RuntimeError(f"Nonfinite {label}; last completed checkpoint is retained")


def timed(function, *args):
    start = time.perf_counter()
    result = function(*args)
    jax.block_until_ready(result)
    return result, time.perf_counter()-start


def compile_checked(function, arguments, root, label, max_gib):
    print(f"Compiling FULL-SHAPE {label}", flush=True)
    start = time.perf_counter()
    compiled = function.lower(*arguments).compile()
    memory = compiled.memory_analysis()
    if memory is None:
        raise RuntimeError(f"Compiler buffer analysis missing: {label}")
    fields = ("argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes", "alias_size_in_bytes")
    report = {f: int(getattr(memory, f)) for f in fields}
    report["estimated_buffer_bytes"] = sum(report[f] for f in fields[:3])-report[fields[3]]
    report.update(seconds=time.perf_counter()-start, limit_gib=max_gib,
                  note="Compiler buffer estimate, not measured total GPU peak")
    write_json(root / f"compiled_{label}.json", report)
    print(f"{label}: compile={report['seconds']:.1f}s buffers={report['estimated_buffer_bytes']/1024**3:.3f} GiB", flush=True)
    if report["estimated_buffer_bytes"] > max_gib*1024**3:
        raise RuntimeError(f"Compiled {label} exceeds memory budget")
    return compiled


def validate_old_checkpoint(saved):
    cfg = ff.Config(**saved["config"])
    if cfg.ndown != 0 or not cfg.x64 or cfg.flow_solver != "rk4":
        raise ValueError("This experiment requires polarized, x64 RK4 ODE checkpoint")
    if cfg.hidden_layers != 1:
        raise ValueError("A one-hidden-layer ODE checkpoint is required for this comparison")
    template = ff.init_parameters(jax.random.PRNGKey(0), cfg)
    import environment_field, correlation_field
    template["environment"] = environment_field.init_parameters(jax.random.PRNGKey(1), 16)
    template["shape_post"] = correlation_field.init_parameters(jax.random.PRNGKey(2), 8)
    if jax.tree_util.tree_structure(saved["params"]) != jax.tree_util.tree_structure(template):
        raise ValueError("Checkpoint is not the Z-scan composite ODE architecture")
    for a, b in zip(jax.tree_util.tree_leaves(saved["params"]), jax.tree_util.tree_leaves(template)):
        if np.shape(a) != np.shape(b):
            raise ValueError("ODE checkpoint parameter shapes differ from config")
    states, energies, logits = map(np.asarray, (saved["states"], saved["state_energies"], saved["logits"]))
    finite((saved["params"], energies, logits), "source checkpoint")
    np.testing.assert_array_equal(energies, states.sum(axis=(1, 2))+cfg.nup)
    if states.shape[1:] != (cfg.nup, 2) or len(logits) != len(states):
        raise ValueError("Invalid Slater basis")
    if np.any(states < 0) or np.max(states.sum(axis=-1)) > cfg.max_shell or np.max(energies)-np.min(energies) > cfg.delta_e+1e-10:
        raise ValueError("Reference orbitals or many-body energies exceed the recorded support")
    if any(len(np.unique(state, axis=0)) != cfg.nup for state in states):
        raise ValueError("Pauli-forbidden reference state")
    return cfg
