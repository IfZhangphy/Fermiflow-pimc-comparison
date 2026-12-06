"""Joint triangles and a parameter-matched radial control, with analytic trace.

All descriptors are smooth and symmetric in pair endpoints. The triangle
channels jointly read the SAME third particle; triangle area retains shape
information beyond a same-scale common-neighbor Gaussian product.
"""

import jax
import jax.numpy as jnp

from environment_field import head_value_and_tangent

LENGTHS=(1.5,3.,5.)
FEATURES=8


def init_parameters(key,width=8,dtype=jnp.float64):
    if width<1:raise ValueError("Correlation width must be positive")
    return dict(weights=(jax.random.normal(key,(FEATURES,width),dtype=dtype)*jnp.sqrt(2./FEATURES),
                         jnp.zeros((width,1),dtype=dtype)),biases=(jnp.zeros(width,dtype=dtype),))


def features_and_tangents(x,t=0.,kind="triangle",include_scaling=False):
    """Return pair features and D_ij=(x_i-x_j).(grad_i-grad_j) features."""
    n,_=x.shape
    delta=x[:,None]-x[None,:]
    d2=jnp.sum(delta*delta,axis=-1)
    q=d2/(9.+d2)
    dq=36.*d2/(9.+d2)**2
    time=jnp.full((n,n,1),t,dtype=x.dtype)
    zero=jnp.zeros((n,n,1),dtype=x.dtype)
    if kind=="radial_control":
        if include_scaling:
            raise ValueError("Uniform scaling tangent is implemented for triangle features")
        r2=jnp.sum(x*x,axis=-1)
        rho=r2/(7.29+r2)
        di=14.58*jnp.sum(x[:,None]*delta,axis=-1)/(7.29+r2[:,None])**2
        dj=-14.58*jnp.sum(x[None,:]*delta,axis=-1)/(7.29+r2[None,:])**2
        m=.5*(rho[:,None]+rho[None,:]);dm=.5*(di+dj)
        diff=rho[:,None]-rho[None,:]
        diff2=diff*diff;ddiff2=2*diff*(di-dj)
        product=rho[:,None]*rho[None,:]
        dproduct=di*rho[None,:]+rho[:,None]*dj
        f=jnp.stack((q,m,diff2,product,q*q,m*m,q*m),axis=-1)
        df=jnp.stack((dq,dm,ddiff2,dproduct,2*q*dq,2*m*dm,dq*m+q*dm),axis=-1)
        return jnp.concatenate((f,time),axis=-1),jnp.concatenate((df,zero),axis=-1)
    if kind!="triangle":raise ValueError(f"Unknown correlation kind: {kind}")
    # u=x_i-x_k, v=x_j-x_k. Pair direction moves only i,j, never k.
    u=delta[:,None,:,:];v=delta[None,:,:,:]
    a=d2[:,None,:,None];b=d2[None,:,:,None]
    length2=jnp.square(jnp.asarray(LENGTHS,dtype=x.dtype))
    mask=1-jnp.eye(n,dtype=x.dtype)
    triple_mask=mask[:,:,None]*mask[:,None,:]*mask[None,:,:]
    weight=jnp.exp(-.5*(a+b)/length2)*triple_mask[...,None]
    # D_ij(a+b)=2 r_ij^2; D_ij cross(u,v)=2 cross(u,v).
    dlog_weight=-d2[:,:,None,None]/length2
    cross=u[...,0]*v[...,1]-u[...,1]*v[...,0]
    area=cross[...,None]**2/((length2+a)*(length2+b))
    da=2*jnp.sum(u*delta[:,:,None,:],axis=-1)[...,None]
    db=-2*jnp.sum(v*delta[:,:,None,:],axis=-1)[...,None]
    dlog_den=da/(length2+a)+db/(length2+b)
    darea=area*(4-dlog_den)
    divisor=max(n-2,1)
    joint=weight.sum(axis=2)/divisor
    joint_dot=(weight*dlog_weight).sum(axis=2)/divisor
    shape=(weight*area).sum(axis=2)/divisor
    shape_dot=(weight*(darea+area*dlog_weight)).sum(axis=2)/divisor
    f=jnp.concatenate((q[...,None],joint,shape,time),axis=-1)
    df=jnp.concatenate((dq[...,None],joint_dot,shape_dot,zero),axis=-1)
    if include_scaling:
        scale_log_weight=-(a+b)/length2
        scale_area=area*(4-2*a/(length2+a)-2*b/(length2+b))
        scale_joint=(weight*scale_log_weight).sum(axis=2)/divisor
        scale_shape=(weight*(scale_area+area*scale_log_weight)).sum(axis=2)/divisor
        scale_df=jnp.concatenate(((.5*dq)[...,None],scale_joint,scale_shape,zero),axis=-1)
        return f,df,scale_df
    return f,df


def value_and_divergence(params,x,t=0.,kind="triangle"):
    features,tangents=features_and_tangents(x,t,kind)
    eta,deta=head_value_and_tangent(params,features,tangents)
    n,dim=x.shape
    mask=1-jnp.eye(n,dtype=x.dtype)
    delta=x[:,None]-x[None,:]
    value=jnp.sum((eta*mask)[...,None]*delta,axis=1)
    upper=jnp.triu(jnp.ones((n,n),dtype=x.dtype),k=1)
    trace=jnp.sum(upper*(2*dim*eta+deta))
    return value,trace


def specification(kind):
    return dict(kind=kind,features=FEATURES,lengths=list(LENGTHS),hidden_layers=1,
                triangle_channels="three joint-neighbor overlaps and three smooth squared-area channels",
                third_particle_excludes_endpoints=True,initialization="zero output residual",
                control="same input dimension, hidden width and parameter count; radial-only additional head",
                divergence="exact directional chain rule; no stochastic trace")
