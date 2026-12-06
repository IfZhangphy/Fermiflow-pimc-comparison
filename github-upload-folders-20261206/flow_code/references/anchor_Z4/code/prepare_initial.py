"""Create identity source+environment+shape ODE and ideal thermal occupations for one Z."""
from dataclasses import asdict
from pathlib import Path
import pickle
import jax
import numpy as np
import fermiflow_jax as ff
import environment_field
import correlation_field


def make_initial(z, seed=42):
    if not 0 <= z <= 7:
        raise ValueError("This controlled scan uses 0 <= Z <= 7")
    cfg=ff.Config(nup=6,ndown=0,beta=6.,z_strength=float(z),delta_e=4.,
        max_shell=8,hidden_dim=100,hidden_layers=1,time_dependent=True,use_mu=True,
        flow_solver="rk4",flow_steps=8,laplacian_backend="fwdlap",x64=True,
        batch=2048,grad_accum=4,microbatch=8,mcmc_steps=512,seed=seed)
    states,energies=ff.make_states(cfg)
    k0,k1,k2=jax.random.split(jax.random.PRNGKey(seed),3)
    params=ff.init_parameters(k0,cfg)
    params["environment"]=environment_field.init_parameters(k1,16)
    params["shape_post"]=correlation_field.init_parameters(k2,8)
    logits=-cfg.beta*(energies-energies[0])
    return dict(config=asdict(cfg),params=jax.tree_util.tree_map(np.asarray,params),
        states=np.asarray(states),state_energies=np.asarray(energies),logits=np.asarray(logits),
        history=[],initialization="identity composite ODE plus ideal HO Boltzmann occupations",
        z_scan=dict(Z=float(z),seed=seed,all_flow_parameters_trainable=True,
                    source_environment_shape_widths=[100,16,8],hidden_layers=1))


def save_initial(path,z,seed=42):
    path=Path(path);value=make_initial(z,seed)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    with path.open("wb") as handle:pickle.dump(value,handle,protocol=pickle.HIGHEST_PROTOCOL)
    return value
