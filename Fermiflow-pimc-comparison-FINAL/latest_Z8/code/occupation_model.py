"""Causal orbital-occupation MLP and a tabular control on identical finite support.

The prefix tree enforces Pauli/order/cutoff constraints and provides an exact
teacher prior. No trainable per-state lookup table is hidden in the AR branch.
This first controlled experiment deliberately retains enumeration of the support.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


@dataclass
class OccupationSpace:
    sequences: np.ndarray
    orbitals: np.ndarray
    features: jax.Array
    base_logits: jax.Array
    action_mask: jax.Array
    children: jax.Array
    terminal_ids: jax.Array
    path_nodes: jax.Array
    choices: jax.Array
    reference_logits: jax.Array

    @classmethod
    def build(cls, states, reference_logits):
        states, logits = np.asarray(states), np.asarray(reference_logits, dtype=np.float64)
        if states.ndim != 3 or states.shape[-1] != 2 or logits.shape != (len(states),):
            raise ValueError("Expected states (K,N,2) and one finite logit per state")
        if not np.isfinite(logits).all() or not np.issubdtype(states.dtype, np.integer):
            raise ValueError("Finite logits and integer orbital quantum numbers required")
        orbitals = sorted({tuple(q) for state in states for q in state}, key=lambda q: (sum(q), q[0]))
        mapping = {q: i for i, q in enumerate(orbitals)}
        sequences = np.sort(np.array([[mapping[tuple(q)] for q in state] for state in states], dtype=np.int32), axis=1)
        if np.any(np.diff(sequences, axis=1) <= 0) or len(set(map(tuple, sequences))) != len(states):
            raise ValueError("Unique states with strictly ordered, distinct occupied orbitals required")
        K, N = sequences.shape
        M = len(orbitals)
        prefixes = {(): 0}
        paths = np.zeros_like(sequences)
        for row, sequence in enumerate(sequences):
            prefix = ()
            for k, choice in enumerate(sequence):
                paths[row, k] = prefixes[prefix]
                prefix += (int(choice),)
                if prefix not in prefixes:
                    prefixes[prefix] = len(prefixes)
        node_count = len(prefixes)
        children = np.full((node_count, M), -1, dtype=np.int32)
        terminal = np.full(node_count, -1, dtype=np.int32)
        features = np.zeros((node_count, M+N), dtype=np.float64)
        for prefix, node in prefixes.items():
            features[node, list(prefix)] = 1.
            if len(prefix) < N:
                features[node, M+len(prefix)] = 1.
                for choice in range((prefix[-1]+1) if prefix else 0, M):
                    if prefix+(choice,) in prefixes:
                        children[node, choice] = prefixes[prefix+(choice,)]
        mass = np.full(node_count, -np.inf)
        for row, sequence in enumerate(sequences):
            for k in range(N+1):
                node = prefixes[tuple(int(v) for v in sequence[:k])]
                mass[node] = np.logaddexp(mass[node], logits[row])
            terminal[node] = row
        valid = children >= 0
        prior = np.full((node_count, M), -np.inf)
        for node, choice in zip(*np.where(valid)):
            prior[node, choice] = mass[children[node, choice]]-mass[node]
        # A dummy leaf action prevents all-masked softmax NaNs. Sampling ends
        # after exactly N choices, so it never becomes an extra physical choice.
        leaves = terminal >= 0
        prior[leaves, 0] = 0.
        valid[leaves, 0] = True
        children[leaves, 0] = np.where(leaves)[0]
        if not valid.any(axis=1).all():
            raise ValueError("A reachable nonterminal prefix has no completion")
        return cls(sequences, np.array(orbitals, dtype=np.int32), jnp.asarray(features),
                   jnp.asarray(prior), jnp.asarray(valid), jnp.asarray(children),
                   jnp.asarray(terminal), jnp.asarray(paths), jnp.asarray(sequences), jnp.asarray(logits))

    @property
    def state_count(self):
        return self.sequences.shape[0]

    def init(self, key, kind="autoregressive", width=32):
        if kind == "table":
            return {"logits": self.reference_logits}
        if kind != "autoregressive" or width < 1:
            raise ValueError("Unknown occupation model or invalid width")
        inputs, outputs = self.features.shape[1], len(self.orbitals)
        return dict(w1=jax.random.normal(key, (inputs, width), dtype=jnp.float64)/np.sqrt(inputs),
                    b1=jnp.zeros(width), w2=jnp.zeros((width, outputs)), b2=jnp.zeros(outputs))

    def node_log_probs(self, params):
        hidden = jnp.tanh(self.features@params["w1"]+params["b1"])
        residual = hidden@params["w2"]+params["b2"]
        logits = jnp.where(self.action_mask, self.base_logits+residual, -jnp.inf)
        return jax.nn.log_softmax(logits, axis=-1)

    def log_probs(self, params, kind):
        if kind == "table":
            return jax.nn.log_softmax(params["logits"])
        node_logp = self.node_log_probs(params)
        return node_logp[self.path_nodes, self.choices].sum(axis=1)

    def sample(self, key, params, batch, kind):
        if kind == "table":
            return jax.random.categorical(key, params["logits"], shape=(batch,)).astype(jnp.int32)
        node_logp = self.node_log_probs(params)
        nodes = jnp.zeros(batch, dtype=jnp.int32)
        def step(carry, _):
            rng, node = carry
            rng, subkey = jax.random.split(rng)
            choice = jax.random.categorical(subkey, node_logp[node], axis=-1)
            return (rng, self.children[node, choice]), None
        (_, nodes), _ = jax.lax.scan(step, (key, nodes), None, length=self.sequences.shape[1])
        return self.terminal_ids[nodes]


def entropy(logp):
    return -jnp.sum(jnp.exp(logp)*logp)


def state_gradient(space, params, kind, energies, indices, importance, baselines, beta):
    """Unbiased importance score plus exact per-state baseline and entropy terms.

    baselines must come from earlier independent draws. Their state dependence
    is corrected by differentiating the exact sum p(n)*baseline(n).
    """
    residual = jax.lax.stop_gradient(importance*(energies-baselines[indices]))
    def objective(phi):
        logp = space.log_probs(phi, kind)
        p = jnp.exp(logp)
        return jnp.sum(p*jax.lax.stop_gradient(baselines))+jnp.mean(residual*logp[indices])-entropy(logp)/beta
    return jax.grad(objective)(params)
