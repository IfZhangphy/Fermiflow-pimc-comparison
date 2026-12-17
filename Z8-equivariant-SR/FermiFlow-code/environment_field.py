"""Small invariant neighborhood descriptors and their analytic directional AD.

Lengths are fixed in oscillator units. The pair descriptors exclude BOTH pair
endpoints from their neighbor sums, so their environment dependence comes from
third and subsequent particles, rather than duplicating the pair distance.
"""

import math

import jax
import jax.numpy as jnp

NEIGHBOR_LENGTHS = (.75, 1.5, 3., 5.)
ORIGIN_LENGTH = 2.7
PAIR_LENGTH = 3.
ONE_FEATURES = 6
PAIR_FEATURES = 12


def init_parameters(key, width=16, dtype=jnp.float64):
    if width < 1:
        raise ValueError("Environment width must be positive")
    one_key, pair_key = jax.random.split(key)
    def head(k, inputs):
        return dict(weights=(jax.random.normal(k, (inputs, width), dtype=dtype)*math.sqrt(2./inputs),
                             jnp.zeros((width, 1), dtype=dtype)),
                    biases=(jnp.zeros((width,), dtype=dtype),))
    return dict(one=head(one_key, ONE_FEATURES), pair=head(pair_key, PAIR_FEATURES))


def features_and_tangents(x, t=0., include_inward=False):
    """Features plus only the contractions needed for divergence.

    One-body tangent: x_i dot grad_i.
    Pair tangent: (x_i-x_j) dot (grad_i-grad_j).
    No full feature Jacobian, stochastic trace or stop-gradient is used.
    """
    n, _ = x.shape
    delta = x[:, None, :]-x[None, :, :]
    d2 = jnp.sum(delta*delta, axis=-1)
    r2 = jnp.sum(x*x, axis=-1)
    inv_l2 = 1/jnp.square(jnp.asarray(NEIGHBOR_LENGTHS, dtype=x.dtype))
    mask = 1-jnp.eye(n, dtype=x.dtype)
    gaussian = jnp.exp(-.5*d2[..., None]*inv_l2)*mask[..., None]
    sums = gaussian.sum(axis=1)
    # derivative of sum_k g(|x_i-x_k|) with respect to x_i
    self_gradient = -jnp.sum(gaussian[..., None]*delta[:, :, None, :]*inv_l2[None, None, :, None], axis=1)
    rho = r2/(ORIGIN_LENGTH**2+r2)
    rho_one_dot = 2*ORIGIN_LENGTH**2*r2/(ORIGIN_LENGTH**2+r2)**2
    neighbors = sums/max(n-1, 1)
    neighbors_dot = jnp.einsum("id,icd->ic", x, self_gradient)/max(n-1, 1)
    one = jnp.concatenate((rho[:, None], neighbors, jnp.full((n, 1), t, dtype=x.dtype)), axis=-1)
    one_dot = jnp.concatenate((rho_one_dot[:, None], neighbors_dot, jnp.zeros((n, 1), dtype=x.dtype)), axis=-1)
    if include_inward:
        # Both vectors point away from their physical directions, so their dot
        # equals the neighbor direction projected toward the trap center.
        length = 3.
        soft2 = .25**2
        weight = gaussian[:, :, NEIGHBOR_LENGTHS.index(length)]
        mass = weight.sum(axis=1) + 1e-12
        dot = jnp.einsum("id,ijd->ij", x, delta)
        denom = jnp.sqrt((r2[:, None]+soft2)*(d2+soft2))
        cosine = dot / denom
        inward = (weight*cosine).sum(axis=1)/mass
        # Directional derivative x_i . grad_i, with all neighbors held fixed.
        cosine_dot = (r2[:, None]+dot)/denom - cosine*(
            r2[:, None]/(r2[:, None]+soft2) + dot/(d2+soft2))
        weight_dot = -weight*dot/length**2
        inward_dot = (weight*cosine_dot + weight_dot*(cosine-inward[:, None])).sum(axis=1)/mass
        one = jnp.concatenate((one, inward[:, None]), axis=1)
        one_dot = jnp.concatenate((one_dot, inward_dot[:, None]), axis=1)

    den = max(n-2, 1)
    hi = (sums[:, None, :]-gaussian)/den
    hj = (sums[None, :, :]-gaussian)/den
    correction = gaussian*d2[..., None]*inv_l2
    hi_dot = (jnp.einsum("ijd,icd->ijc", delta, self_gradient)+correction)/den
    hj_dot = (-jnp.einsum("ijd,jcd->ijc", delta, self_gradient)+correction)/den
    rho_i_dot = (2*ORIGIN_LENGTH**2*jnp.sum(x[:, None, :]*delta, axis=-1)
                 /(ORIGIN_LENGTH**2+r2[:, None])**2)
    rho_j_dot = (-2*ORIGIN_LENGTH**2*jnp.sum(x[None, :, :]*delta, axis=-1)
                 /(ORIGIN_LENGTH**2+r2[None, :])**2)
    radial_mean = .5*(rho[:, None]+rho[None, :])
    radial_diff = rho[:, None]-rho[None, :]
    pair = jnp.concatenate((
        (d2/(PAIR_LENGTH**2+d2))[..., None], radial_mean[..., None], (radial_diff**2)[..., None],
        .5*(hi+hj), (hi-hj)**2, jnp.full((n, n, 1), t, dtype=x.dtype)), axis=-1)
    pair_dot = jnp.concatenate((
        (4*PAIR_LENGTH**2*d2/(PAIR_LENGTH**2+d2)**2)[..., None],
        (.5*(rho_i_dot+rho_j_dot))[..., None],
        (2*radial_diff*(rho_i_dot-rho_j_dot))[..., None],
        .5*(hi_dot+hj_dot), 2*(hi-hj)*(hi_dot-hj_dot), jnp.zeros((n,n,1), dtype=x.dtype)), axis=-1)
    return one, one_dot, pair, pair_dot


def head_value_and_tangent(params, features, tangents):
    w1, w2 = params["weights"]
    hidden = jax.nn.sigmoid(features@w1+params["biases"][0])
    hidden_dot = hidden*(1-hidden)*(tangents@w1)
    return (hidden@w2)[..., 0], (hidden_dot@w2)[..., 0]


def value_and_divergence(params, x, t=0.):
    include_inward = params["one"]["weights"][0].shape[0] == ONE_FEATURES+1
    one, one_dot, pair, pair_dot = features_and_tangents(x, t, include_inward)
    mu, mu_dot = head_value_and_tangent(params["one"], one, one_dot)
    eta, eta_dot = head_value_and_tangent(params["pair"], pair, pair_dot)
    n, dim = x.shape
    delta = x[:, None, :]-x[None, :, :]
    mask = 1-jnp.eye(n, dtype=x.dtype)
    value = mu[:, None]*x+jnp.sum((eta*mask)[..., None]*delta, axis=1)
    # eta_ij == eta_ji; each unordered pair contributes once to the trace.
    upper = jnp.triu(jnp.ones((n,n), dtype=x.dtype), k=1)
    trace = jnp.sum(dim*mu+mu_dot)+jnp.sum(upper*(2*dim*eta+eta_dot))
    return value, trace


def specification():
    return dict(neighbor_lengths=list(NEIGHBOR_LENGTHS), origin_length=ORIGIN_LENGTH,
                pair_length=PAIR_LENGTH, one_features=ONE_FEATURES, pair_features=PAIR_FEATURES,
                hidden_layers=1, pair_environment_excludes_endpoints=True,
                initialization="zero output residual; exact source velocity and divergence",
                divergence="analytic chain rule including all neighborhood derivatives")
