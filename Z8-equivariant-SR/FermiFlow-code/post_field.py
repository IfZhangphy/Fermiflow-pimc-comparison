"""A postcomposition transport: free residual versus fixed-size shape residual.

For a translation-invariant central pair field u, define q=x-mean(x),
I=sum(q^2), a=sum(q*u), D=(N-1)*dim. Both branches have the same head.
The shape field (I*u-a*q)/(I+c) preserves COM and I in the continuous ODE.
Its trace includes the complete projection derivative, not just trace(u).
"""

import jax
import jax.numpy as jnp

import correlation_field as corr
import equivariant_field

REGULARIZER=1.


def value_and_divergence(params,x,t=0.,kind="shape_post"):
    if kind == equivariant_field.KIND:
        return equivariant_field.value_and_divergence(params, x, t)
    if kind not in ("free_post","shape_post"):
        raise ValueError(f"Unknown post field {kind}")
    features,pair_tangent,scale_tangent=corr.features_and_tangents(x,t,include_scaling=True)
    w1,w2=params["weights"]
    h=jax.nn.sigmoid(features@w1+params["biases"][0])
    derivative=h*(1-h)
    eta=(h@w2)[...,0]
    pair_derivative=((derivative*(pair_tangent@w1))@w2)[...,0]
    scale_derivative=((derivative*(scale_tangent@w1))@w2)[...,0]
    n,dim=x.shape
    mask=1-jnp.eye(n,dtype=x.dtype)
    delta=x[:,None]-x[None,:]
    u=jnp.sum((eta*mask)[...,None]*delta,axis=1)
    upper=jnp.triu(jnp.ones((n,n),dtype=x.dtype),k=1)
    trace=jnp.sum(upper*(2*dim*eta+pair_derivative))
    q=x-jnp.mean(x,axis=0)
    inertia=jnp.sum(q*q)
    dilation=jnp.sum(q*u)
    denominator=inertia+REGULARIZER
    if kind=="free_post":
        # Same smooth amplitude factor in both arms; only projection differs.
        return inertia*u/denominator, inertia*trace/denominator+2*REGULARIZER*dilation/denominator**2
    scale_eta=jnp.sum(upper*jnp.sum(delta*delta,axis=-1)*scale_derivative)
    internal_dimension=(n-1)*dim
    value=(inertia*u-dilation*q)/denominator
    divergence=(inertia*trace-internal_dimension*dilation-scale_eta)/denominator
    return value,divergence


def integrate(head,x,steps,kind,reverse=False):
    dt=(-1. if reverse else 1.)/steps
    time=1. if reverse else 0.
    logdet=jnp.asarray(0.,dtype=x.dtype)
    for i in range(steps):
        t=time+i*dt
        k1,l1=value_and_divergence(head,x,t,kind)
        k2,l2=value_and_divergence(head,x+.5*dt*k1,t+.5*dt,kind)
        k3,l3=value_and_divergence(head,x+.5*dt*k2,t+.5*dt,kind)
        k4,l4=value_and_divergence(head,x+dt*k3,t+dt,kind)
        x=x+dt*(k1+2*k2+2*k3+k4)/6
        logdet=logdet+dt*(l1+2*l2+2*l3+l4)/6
    return x,logdet


def key(params):
    choices=[name for name in ("free_post","shape_post",equivariant_field.KIND) if name in params]
    if len(choices)!=1:raise ValueError("Exactly one postcomposition field is required")
    return choices[0]


def specification(kind):
    return dict(kind=kind,head=corr.specification("triangle"),regularizer=REGULARIZER,
        formula="(I*u-a*q)/(I+c)" if kind=="shape_post" else "I*u/(I+c)",
        source_frozen=True,occupations_frozen=True,composition="post(source(z))",
        post_steps="max(source_flow_steps//2,1)",
        preserves_COM=True,preserves_size=kind=="shape_post",
        trace="analytic, includes projection and uniform-scaling derivatives")
