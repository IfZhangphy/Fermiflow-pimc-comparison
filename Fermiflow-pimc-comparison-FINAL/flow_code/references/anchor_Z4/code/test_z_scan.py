"""Targeted software checks; small N3 training is not an N6 physics result."""
from dataclasses import replace
from pathlib import Path
import json
import jax
import jax.numpy as jnp
import numpy as np
import fermiflow_jax as ff
from prepare_initial import make_initial
from experiment_io import validate_old_checkpoint
from ideal_reference import canonical
from occupation_model import OccupationSpace,state_gradient
from ode_kernels import make_kernels,adam_init,adam_update
import environment_field
import correlation_field


def main():
    source=make_initial(0)
    for z in range(8):
        value=make_initial(z);validate_old_checkpoint(value)
        assert value["config"]["z_strength"]==z
        np.testing.assert_array_equal(value["states"],source["states"])
        for a,b in zip(jax.tree_util.tree_leaves(source["params"]),jax.tree_util.tree_leaves(value["params"])):
            np.testing.assert_array_equal(a,b)
    ref=canonical();logits=source["logits"]
    p=np.exp(logits-logits.max());p/=p.sum()
    truncation_error=float(p@source["state_energies"]-ref["E"])
    assert abs(truncation_error)<1e-8
    cfg=replace(ff.Config(**source["config"]),nup=3,delta_e=1.,hidden_dim=8,batch=8,
        grad_accum=1,microbatch=2,mcmc_steps=16,flow_steps=2,z_strength=1.)
    states,energies=ff.make_states(cfg)
    params=ff.init_parameters(jax.random.PRNGKey(5),cfg)
    params["environment"]=environment_field.init_parameters(jax.random.PRNGKey(6),4)
    params["shape_post"]=correlation_field.init_parameters(jax.random.PRNGKey(7),8)
    space=OccupationSpace.build(states,-cfg.beta*(np.asarray(energies)-float(energies[0])))
    phi=space.init(jax.random.PRNGKey(8),"table",8)
    draw,energy,score=make_kernels(cfg,states,space,"table",.2)
    ids,z,x,w,acc=draw(params,phi,jax.random.PRNGKey(9))
    np.testing.assert_array_equal(np.asarray(z),np.asarray(x))
    c=energy(params,ids,x)
    g=score(params,ids,x,jax.lax.stop_gradient(w*(c[:,0]-energies[ids])))
    gs=state_gradient(space,phi,"table",c[:,0],ids,w,energies,cfg.beta)
    new,opt,norm=adam_update(params,g,adam_init(params),1e-3)
    assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves((c,g,gs,new)))
    per_branch={k:float(np.sqrt(sum(np.sum(np.asarray(v)**2) for v in jax.tree_util.tree_leaves(g[k])))) for k in g}
    assert per_branch["environment"]>0 and per_branch["shape_post"]>0
    report=dict(status="passed",n6_states=len(source["states"]),flow_parameters=sum(v.size for v in jax.tree_util.tree_leaves(source["params"])),
        identical_Z_initial_parameters=True,ideal_E=ref["E"],finite_basis_energy_error=truncation_error,
        N3_small_shape_joint_training_gradient_norm=float(norm),per_branch_gradient_norm=per_branch,
        limitations="CPU small-shape checks only; N6 full-shape GPU compilation and physical agreement not yet tested")
    path=Path(__file__).resolve().parents[1]/"VALIDATION.json"
    path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":main()
