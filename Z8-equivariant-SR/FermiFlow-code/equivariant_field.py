"""Two rounds of O(2)-equivariant scalar and vector messages."""

import jax
import jax.numpy as jnp


KIND = "equivariant_post"
SCALARS = 6
VECTORS = 3


def init_parameters(key):
    keys = jax.random.split(key, 2)
    layers = []
    for inputs, outputs, subkey in zip((5, 2*SCALARS + 1 + 4*VECTORS),
                                       (SCALARS+VECTORS, SCALARS+2*VECTORS), keys):
        hidden = jax.random.normal(subkey, (inputs, SCALARS), dtype=jnp.float64) / inputs**.5
        bias = jnp.zeros((SCALARS,), dtype=hidden.dtype)
        output = jax.random.normal(jax.random.fold_in(subkey, 1),
                                  (SCALARS, outputs), dtype=hidden.dtype) / SCALARS**.5
        layers.append((hidden, bias, output))
    return dict(layers=tuple(layers), readout=jnp.zeros((2 + SCALARS + VECTORS + 1, 1), dtype=jnp.float64))


def velocity(params, x, t):
    n = len(x)
    q = x - x.mean(axis=0)
    radius2 = jnp.sum(q*q, axis=-1)
    radius = radius2 / (9 + radius2)
    delta = q[None, :, :] - q[:, None, :]
    distance2 = jnp.sum(delta*delta, axis=-1)
    dr = delta / jnp.sqrt(9 + distance2[..., None])
    distance = distance2 / (9 + distance2)
    mask = (1 - jnp.eye(n, dtype=x.dtype)) / (n-1)
    first = jnp.stack((jnp.broadcast_to(radius[:, None], (n, n)),
                       jnp.broadcast_to(radius[None, :], (n, n)),
                       distance, jnp.exp(-distance2/18), jnp.full((n,n), t, dtype=x.dtype)), axis=-1)
    w, b, out = params["layers"][0]
    message = jnp.tanh(jnp.tanh(first @ w + b) @ out)
    h = jnp.einsum("ij,ijc->ic", mask, message[..., :SCALARS])
    vec = jnp.einsum("ij,ijc,ijd->icd", mask, message[..., SCALARS:SCALARS+VECTORS], dr)

    angular = jnp.einsum("icd,jcd->ijc", vec, vec)
    features = jnp.concatenate((jnp.broadcast_to(h[:, None, :], (n, n, SCALARS)),
                                jnp.broadcast_to(h[None, :, :], (n, n, SCALARS)),
                                distance[..., None], angular,
                                jnp.einsum("ijd,icd->ijc", dr, vec),
                                jnp.einsum("ijd,jcd->ijc", dr, vec),
                                jnp.broadcast_to(jnp.sum(vec*vec, axis=-1)[None, :, :],
                                                 (n, n, VECTORS))), axis=-1)
    w, b, out = params["layers"][1]
    message = jnp.tanh(jnp.tanh(features @ w + b) @ out)
    h = h + jnp.einsum("ij,ijc->ic", mask, message[..., :SCALARS])
    # Mix the neighbor vector channels carried from the first layer.
    neighbor_vec = jnp.einsum("ij,ijc,jcd->icd", mask, message[..., -VECTORS:], vec)
    pair_vec = jnp.einsum("ij,ijc,ijd->icd", mask, message[..., SCALARS:SCALARS+VECTORS], dr)
    vec = vec + pair_vec + neighbor_vec

    radial = q / jnp.sqrt(9 + radius2[:, None])
    coefficients = params["readout"]
    radial_input = jnp.concatenate((h, radius[:, None],
                                    jnp.full((n, 1), t, dtype=x.dtype)), axis=-1)
    u = (radial_input @ coefficients[:SCALARS+2])*radial
    u = u + jnp.einsum("icd,c->id", vec, coefficients[SCALARS+2:SCALARS+2+VECTORS, 0])
    u = u + coefficients[-1, 0] * jnp.sum(vec*radial[:, None, :], axis=(1, 2))[:, None] * radial
    u = u - u.mean(axis=0)
    inertia = jnp.sum(q*q)
    return (inertia*u - jnp.sum(q*u)*q) / (inertia+1)


def exact_divergence(field, x):
    def with_value(y):
        v = field(y)
        return v, v
    jacobian, v = jax.jacfwd(with_value, has_aux=True)(x)
    return v, jnp.trace(jacobian.reshape(x.size, x.size))


def value_and_divergence(params, x, t):
    return exact_divergence(lambda y: velocity(params, y, t), x)
