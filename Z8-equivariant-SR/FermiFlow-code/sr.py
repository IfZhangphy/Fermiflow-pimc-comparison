"""Single-device block-diagonal SR for table occupations and a real flow."""
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

import fermiflow_jax as ff


def score_moments(cfg, states):
    """Collect importance-weighted moments and the existing energy gradient."""
    states = jnp.asarray(states)

    def log_amplitude(flow, label, x):
        z, logdet = ff.flow_inverse(flow, x, cfg.flow_steps, cfg.distance_eps,
            cfg.flow_solver, cfg.rtol, cfg.atol, cfg.max_steps, cfg.flow_adjoint)
        return .5*(ff.logprob_state(states[label], z) + logdet)

    differentiate = jax.grad(log_amplitude)

    @jax.jit
    def moments(flow, labels, x, weights, residual):
        def score(pair):
            label, point = pair
            return ravel_pytree(differentiate(flow, label, point))[0]

        scores = ff._map_samples(score, (labels, x), cfg.microbatch)
        weighted = scores * weights[:, None]
        # The same score supplies the free-energy gradient and the metric.
        # The density score is twice the log-amplitude score for real states.
        gradient = 2*(residual @ weighted)/len(labels)
        return gradient, weights.sum(), weighted.sum(axis=0), weighted.T @ scores

    return moments


def covariance(mass, first, second):
    mean = first/mass
    matrix = second/mass-jnp.outer(mean, mean)
    return .5*(matrix + matrix.T)


def table_fisher(probability):
    return jnp.diag(probability)-jnp.outer(probability, probability)


def trust_step(metric, gradient, damping, max_norm, step_size):
    regularized = metric + damping*jnp.eye(metric.shape[0], dtype=metric.dtype)
    direction = jnp.linalg.solve(regularized, gradient)
    squared_norm = step_size**2*jnp.maximum(gradient @ direction, 0.)
    multiplier = jnp.minimum(1., jnp.sqrt(max_norm/jnp.maximum(squared_norm, 1e-300)))
    step = -step_size*multiplier*direction
    return step, multiplier, (step @ regularized @ step), (step @ metric @ step)


def make_update(damping, max_norm, step_size):
    @jax.jit
    def update(flow, occupations, grad_flow, grad_state, mass, first, second, flow_max_norm):
        flow_values, unravel = ravel_pytree(flow)
        logits = occupations["logits"]
        probability = jax.nn.softmax(logits)
        step_flow, factor_flow, damped_flow, metric_flow = trust_step(
            covariance(mass, first, second), grad_flow, damping, flow_max_norm, step_size)
        step_state, factor_state, damped_state, metric_state = trust_step(
            table_fisher(probability), grad_state["logits"], damping, max_norm, step_size)
        diagnostics = dict(flow_gradient_norm=jnp.linalg.norm(grad_flow),
            state_gradient_norm=jnp.linalg.norm(grad_state["logits"]),
            flow_update_norm=jnp.linalg.norm(step_flow), state_update_norm=jnp.linalg.norm(step_state),
            sr_flow_multiplier=factor_flow, sr_state_multiplier=factor_state,
            sr_flow_damped_norm2=damped_flow, sr_state_damped_norm2=damped_state,
            sr_flow_metric_norm2=metric_flow, sr_state_metric_norm2=metric_state)
        return unravel(flow_values+step_flow), dict(logits=logits+step_state), diagnostics

    return update
