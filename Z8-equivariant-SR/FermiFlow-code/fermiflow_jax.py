"""Core JAX implementation of the finite-temperature FermiFlow model.

The implementation deliberately keeps the physics in small pure functions:
orbitals -> finite-temperature base distribution -> reversible RK4 flow ->
local energy and free-energy score estimator.  This makes every operation
compatible with JAX transformations and avoids the PyTorch custom backward
path that caused the original memory bottleneck.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import environment_field
import correlation_field
import post_field

try:
    import fwdlap
except ImportError:  # pragma: no cover - only used when the optional backend is absent
    fwdlap = None

try:
    import diffrax as dfx
except ImportError:  # pragma: no cover - exercised only before dependency install
    dfx = None

# The finite-temperature kinetic estimator uses second spatial derivatives.
# Enable 64-bit before any JAX arrays are created; users can still set
# ``Config.x64=False`` for a deliberately faster float32 experiment.
jax.config.update("jax_enable_x64", True)


Array = jax.Array


def _jax_version_at_least(major: int, minor: int) -> bool:
    parts = jax.__version__.split(".")
    current = (int(parts[0]), int(parts[1]))
    return current >= (major, minor)


# The upstream fwdlap tracer relies on the JAX 0.9 internal AD protocol.
# JAX 0.10 changes the tangent pytree contract; use the tested JVP fallback
# there unless a future fwdlap port is validated separately.
_FWDLAP_SUPPORTED = not _jax_version_at_least(0, 10)


@dataclass(frozen=True)
class Config:
    beta: float = 10.0
    nup: int = 3
    ndown: int = 0
    z_strength: float = 2.0
    delta_e: float = 4.0
    hidden_dim: int = 32
    time_dependent: bool = False
    mcmc_steps: int = 32
    mcmc_tau: float = 0.10
    flow_steps: int = 8
    epochs: int = 100
    batch: int = 128
    learning_rate: float = 1e-3
    grad_clip: float = 1.0
    seed: int = 42
    x64: bool = True
    use_mu: bool = False
    distance_eps: float = 1e-6
    samples: int = 20000
    output_dir: str = "fermiflow_jax_results"
    state_samples_per_state: int = 0
    flow_solver: str = "adaptive"
    rtol: float = 1e-6
    atol: float = 1e-8
    max_steps: int = 4096
    flow_adjoint: str = "direct"
    # Number of samples evaluated together inside the expensive coordinate
    # Hessian/ODE path.  Smaller chunks reduce XLA peak memory without
    # changing the Monte Carlo estimator.
    microbatch: int = 16
    laplacian_backend: str = "auto"
    grad_accum: int = 1
    hidden_layers: int = 1
    max_shell: int = 8


def _activation(x: Array) -> Array:
    # Match the upstream MLP's sigmoid activation.
    return jax.nn.sigmoid(x)


def _init_mlp(
    key: Array, hidden_dim: int, dtype: Any, input_dim: int = 1, hidden_layers: int = 1,
) -> dict[str, tuple[Array, ...]]:
    fan_ins = (input_dim,) + (hidden_dim,) * (hidden_layers - 1)
    weights = tuple(
        jax.random.normal(layer_key, (fan_in, hidden_dim), dtype=dtype) * math.sqrt(2.0 / fan_in)
        for layer_key, fan_in in zip(jax.random.split(key, hidden_layers), fan_ins)
    )
    # The upstream MLP has no output bias and is initialized to zero output.
    output = jnp.zeros((hidden_dim, 1), dtype=dtype)
    biases = tuple(jnp.zeros((hidden_dim,), dtype=dtype) for _ in fan_ins)
    return {"weights": weights + (output,), "biases": biases}


def init_parameters(key: Array, cfg: Config) -> dict[str, Any]:
    k_eta, k_mu = jax.random.split(key)
    dtype = jnp.float64 if cfg.x64 else jnp.float32
    if cfg.hidden_dim < 1 or cfg.hidden_layers < 1:
        raise ValueError("hidden_dim and hidden_layers must be positive")
    input_dim = 2 if cfg.time_dependent else 1
    params: dict[str, Any] = {"eta": _init_mlp(k_eta, cfg.hidden_dim, dtype, input_dim, cfg.hidden_layers)}
    if cfg.use_mu:
        params["mu"] = _init_mlp(k_mu, cfg.hidden_dim, dtype, input_dim, cfg.hidden_layers)
    return params


def _mlp(params: dict[str, tuple[Array, ...]], x: Array) -> Array:
    *hidden, output = params["weights"]
    for weight, bias in zip(hidden, params["biases"]):
        x = _activation(x @ weight + bias)
    return x @ output


def _mlp_with_derivative(
    params: dict[str, tuple[Array, ...]], x: Array
) -> tuple[Array, Array]:
    """Evaluate the MLP and its radial derivative at fixed time."""
    w1, *hidden, output = params["weights"]
    b1, *biases = params["biases"]
    h = _activation(x @ w1 + b1)
    dh_dx = h * (1.0 - h) * w1[0]
    for weight, bias in zip(hidden, biases):
        h = _activation(h @ weight + bias)
        dh_dx = h * (1.0 - h) * (dh_dx @ weight)
    return h @ output, dh_dx @ output


def _safe_radius(x: Array, axis: int = -1, eps: float = 1e-6) -> Array:
    return jnp.sqrt(jnp.sum(x * x, axis=axis) + eps * eps)


def _pair_radius(delta: Array) -> Array:
    """Return exact off-diagonal pair distances with finite self-pair AD.

    The diagonal of a pair-displacement tensor is exactly zero.  Differentiating
    ``sqrt(sum(delta**2))`` there produces an undefined ``0/0`` derivative even
    when the diagonal is later masked out.  Following FermiNet's ``safe_norm``,
    shift only the diagonal by a unit vector before taking the norm and then
    multiply it back to zero.  Off-diagonal distances remain the exact
    ``sqrt(r**2)`` values, so this does not soften the Coulomb interaction.
    """
    n = delta.shape[-2]
    prefix = (1,) * (delta.ndim - 3)
    eye = jnp.eye(n, dtype=delta.dtype)
    eye_vec = eye.reshape(prefix + (n, n, 1))
    mask = (1.0 - eye).reshape(prefix + (n, n))
    return jnp.linalg.norm(delta + eye_vec, axis=-1) * mask


def _radial_input(params: dict[str, Any], radius: Array, t: Array | float) -> Array:
    radial = radius[..., None]
    if params["weights"][0].shape[0] == 2:
        return jnp.concatenate((radial, jnp.full_like(radial, t)), axis=-1)
    return radial


def _radial_velocity(params: dict[str, Any], x: Array, eps: float = 1e-6, t: Array | float = 0.0) -> Array:
    """Permutation-equivariant and rotationally covariant velocity field."""
    n = x.shape[0]
    delta = x[:, None, :] - x[None, :, :]
    distances = _pair_radius(delta)
    mask = 1.0 - jnp.eye(n, dtype=x.dtype)
    eta = _mlp(params["eta"], _radial_input(params["eta"], distances, t))[..., 0] * mask
    output = jnp.sum(eta[..., None] * delta, axis=1)
    if "mu" in params:
        radii = _safe_radius(x, eps=eps)
        output = output + _mlp(params["mu"], _radial_input(params["mu"], radii, t)) * x
    return output


def _radial_divergence(params: dict[str, Any], x: Array, eps: float = 1e-6, t: Array | float = 0.0) -> Array:
    """Analytic divergence of the equivariant backflow field.

    This is the same pairwise formula used in the upstream implementation and
    avoids constructing an N-dimensional spatial Jacobian at every ODE stage.
    """
    n, dim = x.shape
    delta = x[:, None, :] - x[None, :, :]
    distances = _pair_radius(delta)
    eta, d_eta = _mlp_with_derivative(params["eta"], _radial_input(params["eta"], distances, t))
    upper = jnp.triu(jnp.ones((n, n), dtype=x.dtype), k=1)
    div = 2.0 * jnp.sum(
        upper * (d_eta[..., 0] * distances + dim * eta[..., 0])
    )
    if "mu" in params:
        radii = _safe_radius(x, eps=eps)
        mu, d_mu = _mlp_with_derivative(params["mu"], _radial_input(params["mu"], radii, t))
        radial_factor = jnp.sum(x * x, axis=-1) / radii
        div = div + jnp.sum(d_mu[..., 0] * radial_factor + dim * mu[..., 0])
    return div


def backflow_velocity(params: dict[str, Any], x: Array, eps: float = 1e-6, t: Array | float = 0.0) -> Array:
    value = _radial_velocity(params, x, eps, t)
    if "environment" in params:
        value = value + environment_field.value_and_divergence(params["environment"], x, t)[0]
    for kind in ("radial_control", "triangle"):
        if kind in params:
            value = value + correlation_field.value_and_divergence(params[kind], x, t, kind)[0]
    return value


def divergence(params: dict[str, Any], x: Array, eps: float = 1e-6, t: Array | float = 0.0) -> Array:
    value = _radial_divergence(params, x, eps, t)
    if "environment" in params:
        value = value + environment_field.value_and_divergence(params["environment"], x, t)[1]
    for kind in ("radial_control", "triangle"):
        if kind in params:
            value = value + correlation_field.value_and_divergence(params[kind], x, t, kind)[1]
    return value


def backflow_rhs(params, x, eps=1e-6, t=0.):
    velocity, trace = _radial_velocity(params, x, eps, t), _radial_divergence(params, x, eps, t)
    if "environment" in params:
        residual, residual_trace = environment_field.value_and_divergence(params["environment"], x, t)
        velocity, trace = velocity+residual, trace+residual_trace
    for kind in ("radial_control", "triangle"):
        if kind in params:
            residual, residual_trace = correlation_field.value_and_divergence(params[kind], x, t, kind)
            velocity, trace = velocity+residual, trace+residual_trace
    return velocity, trace


def _rk4_step(params: dict[str, Any], x: Array, logdet: Array, dt: float, eps: float, t: float = 0.0):
    def rhs(time: float, y: Array):
        return backflow_rhs(params, y, eps, time)

    k1x, k1l = rhs(t, x)
    k2x, k2l = rhs(t + 0.5 * dt, x + 0.5 * dt * k1x)
    k3x, k3l = rhs(t + 0.5 * dt, x + 0.5 * dt * k2x)
    k4x, k4l = rhs(t + dt, x + dt * k3x)
    return (
        x + dt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0,
        logdet + dt * (k1l + 2.0 * k2l + 2.0 * k3l + k4l) / 6.0,
    )


def _flow_rhs(params: dict[str, Any], eps: float):
    def rhs(t: Array, y: tuple[Array, Array], args: Any):
        x, logdet = y
        del logdet, args
        return backflow_rhs(params, x, eps, t)

    return rhs


def _adaptive_flow(
    params: dict[str, Any],
    initial: Array,
    t0: float,
    t1: float,
    dt0: float,
    eps: float,
    rtol: float,
    atol: float,
    max_steps: int,
    adjoint_name: str = "direct",
) -> tuple[Array, Array]:
    if dfx is None:
        raise ImportError(
            "Adaptive JAX flow requires diffrax. Install it with "
            "python -m pip install diffrax. Use --flow-solver rk4 only as a fallback."
        )
    y0 = (initial, jnp.asarray(0.0, dtype=initial.dtype))
    if adjoint_name == "direct":
        # The local-energy estimator uses jacfwd/jacfwd-grad through the ODE.
        # DirectAdjoint supports forward-mode and higher-order derivatives.
        adjoint = dfx.DirectAdjoint()
    elif adjoint_name == "recursive":
        # RecursiveCheckpointAdjoint is memory efficient for first-order
        # reverse-mode gradients, but it cannot be traversed by jacfwd.
        adjoint = dfx.RecursiveCheckpointAdjoint()
    else:
        raise ValueError(f"Unknown Diffrax adjoint: {adjoint_name}")
    solution = dfx.diffeqsolve(
        dfx.ODETerm(_flow_rhs(params, eps)),
        # torchdiffeq's default in the upstream NeuralODE is Dormand-Prince
        # 5(4); Diffrax's Dopri5 is the corresponding adaptive solver here.
        dfx.Dopri5(),
        t0=t0,
        t1=t1,
        dt0=dt0,
        y0=y0,
        saveat=dfx.SaveAt(t1=True),
        stepsize_controller=dfx.PIDController(rtol=rtol, atol=atol),
        adjoint=adjoint,
        max_steps=max_steps,
    )
    # ``solution.result`` is a JAX tracer under jit/vmap and cannot be used
    # in a Python ``if``. Diffrax propagates solver failures through its
    # result object; the numerical state is the differentiable output used
    # below.
    return solution.ys[0][0], solution.ys[1][0]


def _source_flow_forward(
    params: dict[str, Any], z: Array, steps: int, eps: float,
    solver: str = "adaptive", rtol: float = 1e-6, atol: float = 1e-8,
    max_steps: int = 4096, adjoint: str = "direct",
) -> Array:
    if steps < 1:
        raise ValueError("flow steps must be at least 1")
    if solver == "adaptive":
        x, _ = _adaptive_flow(params, z, 0.0, 1.0, 1.0 / max(steps, 1), eps, rtol, atol, max_steps, adjoint)
        return x
    if solver != "rk4":
        raise ValueError(f"Unknown flow solver: {solver}")
    x, logdet = z, jnp.asarray(0.0, dtype=z.dtype)
    dt = 1.0 / steps
    for i in range(steps):
        x, logdet = _rk4_step(params, x, logdet, dt, eps, i * dt)
    return x


def _source_flow_inverse(
    params: dict[str, Any], x: Array, steps: int, eps: float,
    solver: str = "adaptive", rtol: float = 1e-6, atol: float = 1e-8,
    max_steps: int = 4096, adjoint: str = "direct",
) -> tuple[Array, Array]:
    if steps < 1:
        raise ValueError("flow steps must be at least 1")
    if solver == "adaptive":
        return _adaptive_flow(params, x, 1.0, 0.0, -1.0 / max(steps, 1), eps, rtol, atol, max_steps, adjoint)
    if solver != "rk4":
        raise ValueError(f"Unknown flow solver: {solver}")
    z, logdet = x, jnp.asarray(0.0, dtype=x.dtype)
    dt = -1.0 / steps
    for i in range(steps):
        z, logdet = _rk4_step(params, z, logdet, dt, eps, 1.0 + i * dt)
    return z, logdet


def flow_forward(params, z, steps, eps, solver="adaptive", rtol=1e-6, atol=1e-8,
                 max_steps=4096, adjoint="direct"):
    if "source" in params:
        kind = post_field.key(params)
        x = flow_forward(params["source"], z, steps, eps, solver, rtol, atol, max_steps, adjoint)
        return post_field.integrate(params[kind], x, max(steps//2, 1), kind)[0]
    names=[name for name in ("free_post","shape_post") if name in params]
    if not names:
        return _source_flow_forward(params,z,steps,eps,solver,rtol,atol,max_steps,adjoint)
    if len(names)!=1 or solver!="rk4":
        raise ValueError("Postcomposition requires one branch and RK4")
    kind=names[0]
    source={k:v for k,v in params.items() if k!=kind}
    x=_source_flow_forward(source,z,steps,eps,solver,rtol,atol,max_steps,adjoint)
    return post_field.integrate(params[kind],x,max(steps//2,1),kind)[0]


def flow_inverse(params, x, steps, eps, solver="adaptive", rtol=1e-6, atol=1e-8,
                 max_steps=4096, adjoint="direct"):
    if "source" in params:
        kind = post_field.key(params)
        y, outer_ld = post_field.integrate(params[kind], x, max(steps//2, 1), kind, reverse=True)
        z, inner_ld = flow_inverse(params["source"], y, steps, eps, solver, rtol, atol, max_steps, adjoint)
        return z, outer_ld + inner_ld
    names=[name for name in ("free_post","shape_post") if name in params]
    if not names:
        return _source_flow_inverse(params,x,steps,eps,solver,rtol,atol,max_steps,adjoint)
    if len(names)!=1 or solver!="rk4":
        raise ValueError("Postcomposition requires one branch and RK4")
    kind=names[0]
    source={k:v for k,v in params.items() if k!=kind}
    y,post_ld=post_field.integrate(params[kind],x,max(steps//2,1),kind,reverse=True)
    z,source_ld=_source_flow_inverse(source,y,steps,eps,solver,rtol,atol,max_steps,adjoint)
    return z,post_ld+source_ld


def _hermite_table(x: Array, max_order: int = 16) -> Array:
    """Return H_0(x), ..., H_max_order(x) without Python branching on tracers."""
    values = [jnp.ones_like(x), 2.0 * x]
    for k in range(1, max_order):
        values.append(2.0 * x * values[-1] - 2.0 * k * values[-2])
    return jnp.stack(values[: max_order + 1], axis=0)


def orbital_value(qnums: Array, x: Array) -> Array:
    """Return an (N particles, N orbitals) Slater matrix."""
    hx_table = _hermite_table(x[:, 0])
    hy_table = _hermite_table(x[:, 1])

    def one_orbital(q: Array) -> Array:
        nx, ny = q[0], q[1]
        hx = hx_table[nx]
        hy = hy_table[ny]
        norm = 1.0 / jnp.sqrt(jnp.pi * (2.0 ** (nx + ny)) * jnp.exp(jax.scipy.special.gammaln(nx + 1) + jax.scipy.special.gammaln(ny + 1)))
        return norm * jnp.exp(-0.5 * jnp.sum(x * x, axis=-1)) * hx * hy

    return jax.vmap(one_orbital)(qnums).T


def _orbital_polynomial_value(qnums: Array, x: Array) -> Array:
    """Slater matrix with each particle's common HO Gaussian factored out."""
    hx_table = _hermite_table(x[:, 0])
    hy_table = _hermite_table(x[:, 1])

    def one_orbital(q: Array) -> Array:
        nx, ny = q[0], q[1]
        norm = 1.0 / jnp.sqrt(
            jnp.pi * (2.0 ** (nx + ny))
            * jnp.exp(jax.scipy.special.gammaln(nx + 1) + jax.scipy.special.gammaln(ny + 1))
        )
        return norm * hx_table[nx] * hy_table[ny]

    return jax.vmap(one_orbital)(qnums).T


def logprob_state(qnums: Array, x: Array) -> Array:
    """Exact log |Slater|^2 without a non-normalizable additive density floor."""
    _, logabsdet_polynomial = jnp.linalg.slogdet(_orbital_polynomial_value(qnums, x))
    return 2.0 * logabsdet_polynomial - jnp.sum(x * x)


def _state_combinations(nup: int, delta_e: float, max_shell: int = 8):
    orbitals = [(nx, shell - nx) for shell in range(max_shell + 1) for nx in range(shell + 1)]
    energies = [nx + ny + 1 for nx, ny in orbitals]
    ground = sum(sorted(energies)[:nup])
    cutoff = ground + delta_e + 1e-9
    found: list[tuple[tuple[int, ...], float]] = []

    def visit(start: int, left: int, total: float, chosen: tuple[int, ...]):
        if left == 0:
            found.append((chosen, total))
            return
        if len(energies) - start < left:
            return
        for i in range(start, len(energies) - left + 1):
            new_total = total + energies[i]
            if new_total > cutoff:
                break
            if left > 1 and new_total + sum(energies[i + 1 : i + left]) > cutoff:
                continue
            visit(i + 1, left - 1, new_total, chosen + (i,))

    visit(0, nup, 0.0, ())
    found.sort(key=lambda item: item[1])
    states = np.asarray([[orbitals[i] for i in indices] for indices, _ in found], dtype=np.int32)
    state_energies = np.asarray([energy for _, energy in found], dtype=np.float64)
    return states, state_energies


def make_states(cfg: Config) -> tuple[Array, Array]:
    if cfg.ndown != 0:
        raise ValueError("JAX 版第一阶段与上游实现一致，只支持 ndown=0。")
    states, energies = _state_combinations(cfg.nup, cfg.delta_e, cfg.max_shell)
    return jnp.asarray(states), jnp.asarray(energies)


def _selected_logprob(states: Array, state_indices: Array, x: Array) -> Array:
    qnums = states[state_indices]
    return jax.vmap(logprob_state)(qnums, x)


def _map_samples(fn, xs: Any, chunk: int):
    """Map over samples while bounding the peak memory of expensive paths."""
    if chunk <= 0:
        return jax.vmap(fn)(xs)
    return jax.lax.map(fn, xs, batch_size=chunk)


def sample_base(
    key: Array, states: Array, state_indices: Array, cfg: Config,
    return_acceptance: bool = False,
) -> Array | tuple[Array, Array]:
    batch, n = state_indices.shape[0], states.shape[1]
    key, init_key = jax.random.split(key)
    dtype = jnp.float64 if cfg.x64 else jnp.float32
    x = jax.random.normal(init_key, (batch, n, 2), dtype=dtype)
    logp = _selected_logprob(states, state_indices, x)

    def step(carry, _):
        key, x, logp = carry
        key, proposal_key, accept_key = jax.random.split(key, 3)
        proposal = x + cfg.mcmc_tau * jax.random.normal(proposal_key, x.shape, dtype=x.dtype)
        new_logp = _selected_logprob(states, state_indices, proposal)
        log_accept = jnp.minimum(0.0, new_logp - logp)
        accept = jnp.log(jax.random.uniform(accept_key, (batch,))) < log_accept
        accept = accept[:, None, None]
        next_state = (key, jnp.where(accept, proposal, x),
                      jnp.where(accept[:, 0, 0], new_logp, logp))
        return next_state, jnp.mean(accept.astype(x.dtype))

    (_, x, _), acceptance = jax.lax.scan(step, (key, x, logp), None, length=cfg.mcmc_steps)
    if return_acceptance:
        return x, jnp.mean(acceptance)
    return x


def _local_energy_fn(params: dict[str, Any], states: Array, state_indices: Array, x: Array, cfg: Config):
    def one(xx: Array, idx: Array):
        def lp(yy: Array) -> Array:
            z, reverse_logdet = flow_inverse(
                params, yy, cfg.flow_steps, cfg.distance_eps,
                cfg.flow_solver, cfg.rtol, cfg.atol, cfg.max_steps, cfg.flow_adjoint,
            )
            return logprob_state(states[idx], z) + reverse_logdet

        backend = cfg.laplacian_backend
        if backend not in {"auto", "fwdlap", "jvp"}:
            raise ValueError(f"Unknown Laplacian backend: {backend}")
        if backend == "fwdlap" and not _FWDLAP_SUPPORTED:
            raise RuntimeError(
                f"fwdlap is validated with JAX < 0.10, but this process uses "
                f"JAX {jax.__version__}. Pin jax==0.9.0.1 for the fwdlap backend."
            )
        use_fwdlap = backend == "fwdlap" or (
            backend == "auto" and _FWDLAP_SUPPORTED and fwdlap is not None
            and cfg.flow_solver == "rk4"
        )
        if use_fwdlap:
            if fwdlap is None:
                raise ImportError("fwdlap backend requested but fwdlap.py is unavailable")
            eye = jnp.eye(xx.size, dtype=xx.dtype).reshape(xx.size, *xx.shape)
            value, jacobian, lap = fwdlap.lap(
                lp, (xx,), (eye,), (jnp.zeros_like(xx),)
            )
            grad = jnp.moveaxis(jacobian, -1, 0).reshape(xx.shape)
            return value, grad, lap

        # The JVP path is the compatibility fallback for adaptive Diffrax
        # flows, whose custom differentiation primitives are not accepted by
        # fwdlap's internal forward-laplacian interpreter.
        lp = jax.checkpoint(lp)
        grad_fn = jax.grad(lp)
        grad = grad_fn(xx)

        def lap_body(i, total):
            tangent = jax.nn.one_hot(i, xx.size, dtype=xx.dtype).reshape(xx.shape)
            _, tangent_grad = jax.jvp(grad_fn, (xx,), (tangent,))
            return total + tangent_grad.reshape(-1)[i]

        lap = jax.lax.fori_loop(
            0, xx.size, lap_body, jnp.zeros((), dtype=xx.dtype)
        )
        return lp(xx), grad, lap

    return _map_samples(lambda pair: one(pair[0], pair[1]), (x, state_indices), cfg.microbatch)


def _flow_logprob_fn(
    params: dict[str, Any], states: Array, state_indices: Array, x: Array, cfg: Config
) -> Array:
    """Evaluate transformed base log density without coordinate derivatives."""
    def one(pair: tuple[Array, Array]) -> Array:
        xx, idx = pair
        z, reverse_logdet = flow_inverse(
            params, xx, cfg.flow_steps, cfg.distance_eps,
            cfg.flow_solver, cfg.rtol, cfg.atol, cfg.max_steps, cfg.flow_adjoint,
        )
        return logprob_state(states[idx], z) + reverse_logdet

    return _map_samples(one, (x, state_indices), cfg.microbatch)


def make_train_step(cfg: Config, states: Array, state_energies: Array):
    nstates = states.shape[0]

    def loss_and_metrics(params: dict[str, Any], logits: Array, key: Array):
        state_key, sample_key = jax.random.split(key)
        state_indices = jax.random.categorical(state_key, logits, shape=(cfg.batch,))
        z = sample_base(sample_key, states, state_indices, cfg)
        x = _map_samples(lambda zz: flow_forward(
            params, zz, cfg.flow_steps, cfg.distance_eps,
            cfg.flow_solver, cfg.rtol, cfg.atol, cfg.max_steps, cfg.flow_adjoint,
        ), z, cfg.microbatch)
        # The score-function estimator differentiates log q_theta(x) at the
        # sampled coordinates.  Treating x(theta) as a constant here prevents
        # an unintended pathwise derivative from being mixed into the VMC
        # estimator.  Coordinate derivatives inside _local_energy_fn remain
        # active because they are taken with respect to its local argument.
        x_fixed = jax.lax.stop_gradient(x)
        # The local energy is a numerical weight in the score estimator.  Its
        # coordinate derivatives must remain active, but differentiating those
        # derivatives with respect to flow parameters creates unnecessary
        # higher-order AD through the zero-initialized backflow and can produce
        # 0 * NaN at the identity map.
        energy_params = jax.tree_util.tree_map(jax.lax.stop_gradient, params)
        _, grad_x, lap = _local_energy_fn(
            energy_params, states, state_indices, x_fixed, cfg
        )
        score_logp = _flow_logprob_fn(params, states, state_indices, x_fixed, cfg)

        delta = x[:, :, None, :] - x[:, None, :, :]
        pair_dist = _pair_radius(delta)
        pair_mask = 1.0 - jnp.eye(x.shape[1], dtype=x.dtype)
        pair_dist_safe = jnp.where(pair_mask > 0.0, pair_dist, 1.0)
        coulomb = 0.5 * cfg.z_strength * jnp.sum(
            pair_mask / pair_dist_safe, axis=(1, 2)
        )
        harmonic = 0.5 * jnp.sum(x * x, axis=(1, 2))
        eloc = -0.25 * lap - 0.125 * jnp.sum(grad_x * grad_x, axis=(1, 2)) + harmonic + coulomb

        log_state_all = jax.nn.log_softmax(logits)
        log_state = log_state_all[state_indices]
        free_local = eloc + log_state / cfg.beta
        free_energy = jnp.mean(free_local)
        onehot = jax.nn.one_hot(state_indices, nstates)
        counts = jnp.sum(onehot, axis=0)
        state_means = jnp.sum(onehot * eloc[:, None], axis=0) / jnp.maximum(counts, 1.0)
        state_means = jax.lax.stop_gradient(state_means)

        entropy = -jnp.sum(jnp.exp(log_state_all) * log_state_all)
        metrics = {
            "F": free_energy,
            "E": jnp.mean(eloc),
            "S": entropy,
            "F_std": jnp.std(free_local),
            "E_std": jnp.std(eloc),
            "n_states": jnp.asarray(nstates),
        }

        theta_surrogate = jnp.mean(
            jax.lax.stop_gradient(eloc - state_means[state_indices]) * score_logp
        )
        if cfg.state_samples_per_state > 0:
            # Estimate E_i for every retained Slater state. This gives the
            # categorical logits a deterministic finite-temperature gradient,
            # even when beta is large and excited states are rarely sampled.
            all_indices = jnp.repeat(jnp.arange(nstates, dtype=jnp.int32), cfg.state_samples_per_state)
            state_key, all_sample_key = jax.random.split(sample_key)
            z_all = sample_base(all_sample_key, states, all_indices, cfg)
            x_all = _map_samples(lambda zz: flow_forward(
                params, zz, cfg.flow_steps, cfg.distance_eps,
                cfg.flow_solver, cfg.rtol, cfg.atol, cfg.max_steps, cfg.flow_adjoint,
            ), z_all, cfg.microbatch)
            x_all = jax.lax.stop_gradient(x_all)
            _, grad_all, lap_all = _local_energy_fn(
                energy_params, states, all_indices, x_all, cfg
            )
            delta_all = x_all[:, :, None, :] - x_all[:, None, :, :]
            distance_all = _pair_radius(delta_all)
            mask_all = 1.0 - jnp.eye(x_all.shape[1], dtype=x_all.dtype)
            distance_all_safe = jnp.where(mask_all > 0.0, distance_all, 1.0)
            coulomb_all = 0.5 * cfg.z_strength * jnp.sum(
                mask_all / distance_all_safe, axis=(1, 2)
            )
            harmonic_all = 0.5 * jnp.sum(x_all * x_all, axis=(1, 2))
            eloc_all = -0.25 * lap_all - 0.125 * jnp.sum(grad_all * grad_all, axis=(1, 2)) + harmonic_all + coulomb_all
            state_energy_estimates = jnp.mean(
                jnp.reshape(eloc_all, (nstates, cfg.state_samples_per_state)), axis=1
            )
            metrics["state_energy_estimates"] = state_energy_estimates
            probabilities = jnp.exp(log_state_all)
            state_free = state_energy_estimates + log_state_all / cfg.beta
            deterministic_free = jnp.sum(probabilities * state_free)
            logits_coefficient = jax.lax.stop_gradient(
                probabilities * (state_free - deterministic_free)
            )
            phi_surrogate = jnp.sum(logits_coefficient * log_state_all)
            metrics["F_all_states"] = deterministic_free
            metrics["E_all_states"] = jnp.sum(probabilities * state_energy_estimates)
            metrics["S_all_states"] = -jnp.sum(probabilities * log_state_all)
        else:
            phi_surrogate = jnp.mean(jax.lax.stop_gradient(free_local - free_energy) * log_state)
        loss = theta_surrogate + phi_surrogate
        return loss, metrics

    return jax.jit(jax.value_and_grad(loss_and_metrics, argnums=(0, 1), has_aux=True))


def adam_init(params: Any):
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    return {"m": zeros, "v": zeros, "step": jnp.asarray(0, dtype=jnp.int32)}


def adam_update(params: Any, grads: Any, state: dict[str, Any], lr: float, grad_clip: float):
    step = state["step"] + 1
    grads = jax.tree_util.tree_map(lambda g: jnp.clip(g, -grad_clip, grad_clip), grads)
    m = jax.tree_util.tree_map(lambda m, g: 0.9 * m + 0.1 * g, state["m"], grads)
    v = jax.tree_util.tree_map(lambda v, g: 0.999 * v + 0.001 * g * g, state["v"], grads)
    mhat = jax.tree_util.tree_map(lambda x: x / (1.0 - 0.9**step), m)
    vhat = jax.tree_util.tree_map(lambda x: x / (1.0 - 0.999**step), v)
    params = jax.tree_util.tree_map(lambda p, mm, vv: p - lr * mm / (jnp.sqrt(vv) + 1e-8), params, mhat, vhat)
    return params, {"m": m, "v": v, "step": step}


def run(cfg: Config, *, initial: dict[str, Any] | None = None) -> dict[str, Any]:
    if cfg.grad_accum < 1:
        raise ValueError("grad_accum must be at least 1")
    if cfg.x64:
        jax.config.update("jax_enable_x64", True)
    key = jax.random.PRNGKey(cfg.seed)
    key, parameter_key = jax.random.split(key)
    states, state_energies = make_states(cfg)
    params = init_parameters(parameter_key, cfg)
    logits = -cfg.beta * (state_energies - state_energies[0])
    if initial is not None:
        if not np.array_equal(initial["states"], states):
            raise ValueError("initial checkpoint must contain the exact requested basis")
        initial_params = jax.tree_util.tree_map(jnp.asarray, initial["params"])
        expected = jax.tree_util.tree_leaves(params)
        supplied = jax.tree_util.tree_leaves(initial_params)
        if (jax.tree_util.tree_structure(initial_params) != jax.tree_util.tree_structure(params)
                or any(a.shape != b.shape for a, b in zip(expected, supplied))):
            raise ValueError("initial checkpoint does not match the requested network")
        params = jax.tree_util.tree_map(lambda a, b: a.astype(b.dtype), initial_params, params)
        logits = jnp.asarray(initial["logits"], dtype=logits.dtype)
        if logits.shape != state_energies.shape or not np.isfinite(logits).all():
            raise ValueError("initial logits must be finite and match the requested basis")
    opt_state = adam_init((params, logits))
    train_step = make_train_step(cfg, states, state_energies)
    history: list[dict[str, float]] = []
    for epoch in range(1, cfg.epochs + 1):
        grad_sum = None
        metric_sum = None
        loss_sum = jnp.asarray(0.0, dtype=jnp.result_type(state_energies))
        for _ in range(cfg.grad_accum):
            key, step_key = jax.random.split(key)
            (loss_i, metrics_i), grads_i = train_step(params, logits, step_key)
            loss_sum = loss_sum + loss_i
            grad_sum = grads_i if grad_sum is None else jax.tree_util.tree_map(
                lambda a, b: a + b, grad_sum, grads_i
            )
            metric_sum = metrics_i if metric_sum is None else {
                name: metric_sum[name] + metrics_i[name] for name in metric_sum
            }

        accum = jnp.asarray(cfg.grad_accum, dtype=loss_sum.dtype)
        loss = loss_sum / accum
        metrics = {name: value / accum for name, value in metric_sum.items()}
        grads = jax.tree_util.tree_map(lambda value: value / accum, grad_sum)
        (grad_params, grad_logits) = grads
        state_energy_estimates = metrics.get("state_energy_estimates")
        if cfg.state_samples_per_state > 0 and state_energy_estimates is not None:
            # For fixed flow parameters, minimizing sum_i p_i E_i + beta^-1
            # sum_i p_i log p_i has the exact solution p_i ∝ exp(-beta E_i).
            # Use this coordinate update for the categorical weights; unlike a
            # noisy score update it does not get stuck when excited states are
            # initially rare.
            logits = -cfg.beta * jax.lax.stop_gradient(state_energy_estimates)
            logits = logits - jnp.max(logits)
        logits_grad = jnp.zeros_like(logits) if state_energy_estimates is not None else grad_logits
        (updated_params, opt_state) = adam_update(
            (params, logits), (grad_params, logits_grad), opt_state,
            cfg.learning_rate, cfg.grad_clip
        )
        params, logits_adam = updated_params
        if state_energy_estimates is None:
            logits = logits_adam
        record = {name: float(value) for name, value in metrics.items()
                  if name not in ("n_states", "state_energy_estimates")}
        record["loss"] = float(loss)
        history.append(record)
        if epoch == 1 or epoch % max(1, cfg.epochs // 10) == 0:
            suffix = ""
            if "S_all_states" in record:
                suffix = f" F_all={record['F_all_states']:.6f} E_all={record['E_all_states']:.6f} S_all={record['S_all_states']:.6f}"
            print(f"epoch={epoch:04d} loss={record['loss']:.6f} F={record['F']:.6f} E={record['E']:.6f} S={record['S']:.6f}{suffix}")
    return {"params": params, "logits": logits, "states": states, "state_energies": state_energies, "history": history}


def sample_flow(result: dict[str, Any], cfg: Config, seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    key = jax.random.PRNGKey(seed)
    states = result["states"]
    logits = result["logits"]
    idx = jax.random.categorical(key, logits, shape=(cfg.samples,))
    key, sample_key = jax.random.split(key)
    z = sample_base(sample_key, states, idx, cfg)
    x = _map_samples(lambda zz: flow_forward(
        result["params"], zz, cfg.flow_steps, cfg.distance_eps,
        cfg.flow_solver, cfg.rtol, cfg.atol, cfg.max_steps, cfg.flow_adjoint,
    ), z, cfg.microbatch)
    return np.asarray(z), np.asarray(x)
