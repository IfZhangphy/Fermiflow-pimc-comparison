"""ODE sampling, separated local energy and bounded-memory score gradients."""

import jax
import jax.numpy as jnp
import numpy as np

import fermiflow_jax as ff


def make_kernels(cfg, states, space, kind, exploration):
    states = jnp.asarray(states)
    K = len(states)
    @jax.jit
    def draw(flow, phi, key):
        state_key, uniform_key, mix_key, base_key = jax.random.split(key, 4)
        sampled = space.sample(state_key, phi, cfg.batch, kind)
        uniform = jax.random.randint(uniform_key, (cfg.batch,), 0, K, dtype=jnp.int32)
        choose_uniform = jax.random.uniform(mix_key, (cfg.batch,)) < exploration
        indices = jnp.where(choose_uniform, uniform, sampled)
        p = jnp.exp(space.log_probs(phi, kind))
        proposal = (1-exploration)*p+exploration/K
        importance = p[indices]/proposal[indices]
        z, acceptance = ff.sample_base(base_key, states, indices, cfg, return_acceptance=True)
        x = ff._map_samples(lambda value: ff.flow_forward(flow, value, cfg.flow_steps, cfg.distance_eps,
            cfg.flow_solver, cfg.rtol, cfg.atol, cfg.max_steps, cfg.flow_adjoint), z, cfg.microbatch)
        return indices, z, x, importance, acceptance

    @jax.jit
    def energy(flow, indices, x):
        _, gradient, lap = ff._local_energy_fn(flow, states, indices, x, cfg)
        i, j = np.triu_indices(cfg.nup, 1)
        vee = cfg.z_strength*jnp.sum(1/jnp.linalg.norm(x[:, i]-x[:, j], axis=-1), axis=1)
        trap = .5*jnp.sum(x*x, axis=(1, 2))
        kinetic = -.25*lap-.125*jnp.sum(gradient*gradient, axis=(1, 2))
        return jnp.stack((kinetic+trap+vee, kinetic, trap, vee), axis=1)

    @jax.jit
    def score_gradient(flow, indices, x, coefficient):
        batch = len(x)
        chunk = min(cfg.microbatch, batch)
        pad = (-batch) % chunk
        xx = jnp.pad(x, ((0, pad), (0, 0), (0, 0)), mode="edge").reshape(-1, chunk, cfg.nup, 2)
        ii = jnp.pad(indices, (0, pad), mode="edge").reshape(-1, chunk)
        cc = jnp.pad(coefficient, (0, pad)).reshape(-1, chunk)
        def step(total, values):
            positions, labels, weights = values
            def objective(parameters):
                lp = ff._flow_logprob_fn(parameters, states, labels, positions, cfg)
                return jnp.sum(weights*lp)/batch
            gradient = jax.grad(objective)(flow)
            return jax.tree_util.tree_map(jnp.add, total, gradient), None
        result, _ = jax.lax.scan(step, jax.tree_util.tree_map(jnp.zeros_like, flow), (xx, ii, cc))
        return result
    return draw, energy, score_gradient


def adam_init(params):
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    return dict(m=zeros, v=zeros, step=jnp.array(0, dtype=jnp.int32))


def adam_update(params, gradient, state, rate, clip=1.):
    norm = jnp.sqrt(sum(jnp.sum(g*g) for g in jax.tree_util.tree_leaves(gradient)))
    gradient = jax.tree_util.tree_map(lambda g: g*jnp.minimum(1., clip/(norm+1e-12)), gradient)
    step = state["step"]+1
    m = jax.tree_util.tree_map(lambda old, g: .9*old+.1*g, state["m"], gradient)
    v = jax.tree_util.tree_map(lambda old, g: .999*old+.001*g*g, state["v"], gradient)
    result = jax.tree_util.tree_map(lambda p, a, b: p-rate*(a/(1-.9**step))/(jnp.sqrt(b/(1-.999**step))+1e-8), params, m, v)
    return result, dict(m=m, v=v, step=step), norm


def physical_observables(x):
    radius = np.linalg.norm(x, axis=-1)
    i, j = np.triu_indices(x.shape[1], 1)
    result = dict(shell=((radius>1)&(radius<2)).sum(1),
                  shoulder=((radius>1)&(radius<1.65)).sum(1), tail=(radius>3.3).sum(1),
                  mean_r=radius.mean(1), COM_R2=(x.mean(1)**2).sum(1),
                  close_pairs=(np.linalg.norm(x[:, i]-x[:, j], axis=-1)<1).sum(1))
    if x.shape[1]>1:
        angles = np.arctan2(x[:, :, 1], x[:, :, 0])
        outer = np.take_along_axis(angles, np.argsort(radius, axis=1)[:, 1:], axis=1)
        result["Q5"] = abs(np.exp(5j*outer).mean(1))**2
    return result
