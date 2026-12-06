"""Paired Z8 evaluation on common labels/base coordinates with bounded weights."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import fermiflow_jax as ff
from occupation_model import OccupationSpace,entropy
from ode_kernels import make_kernels,physical_observables
from experiment_io import load_checkpoint,finite,timed,digest,write_json,write_table


def evaluate(paths,names,output,steps,repeats,batch,mcmc,microbatch,seed,require_gpu):
    if require_gpu and jax.default_backend()!='gpu':raise RuntimeError('CUDA evaluation required')
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    models=[load_checkpoint(p) for p in paths];base=models[0]
    for model in models:
        c=model['config']
        if (c['z_strength'],c['nup'],c['ndown'],c['beta'],c['delta_e'])!=(8.,6,0,6.,4.):raise ValueError('All final comparisons must use the same Z8 Hamiltonian')
        for key in ['states','state_energies']:np.testing.assert_array_equal(model[key],base[key])
    cfg=replace(ff.Config(**base['config']),batch=batch,microbatch=microbatch,mcmc_steps=mcmc,flow_steps=steps)
    states=jnp.asarray(base['states']);prob=[];entropies=[]
    for model in models:
        lp=jax.nn.log_softmax(jnp.asarray(model['logits']));prob.append(np.asarray(jnp.exp(lp)));entropies.append(float(entropy(lp)))
    prob=np.asarray(prob);q=.8*prob.mean(0)+.2/prob.shape[1]
    space=OccupationSpace.build(base['states'],base['logits']);_,energy,_=make_kernels(cfg,states,space,'table',.2)
    transform=jax.jit(lambda parameters,z:ff._map_samples(lambda v:ff.flow_forward(parameters,v,cfg.flow_steps,cfg.distance_eps,
        cfg.flow_solver,cfg.rtol,cfg.atol,cfg.max_steps,cfg.flow_adjoint),z,cfg.microbatch))
    draw=jax.jit(lambda key,ids:ff.sample_base(key,states,ids,cfg,return_acceptance=True))
    def draw_repeat(key):
        k1,k2=jax.random.split(key);ids=jax.random.categorical(k1,jnp.log(jnp.asarray(q)),shape=(batch,)).astype(jnp.int32)
        z,acceptance=draw(k2,ids);return ids,z,acceptance
    edges=np.linspace(0,6,41);width=np.diff(edges);calibration=[]
    ids,z,_=draw_repeat(jax.random.fold_in(jax.random.PRNGKey(seed),1000000))
    for i,model in enumerate(models):
        flow=jax.tree_util.tree_map(jnp.asarray,model['params']);x=transform(flow,z);components,_=timed(energy,flow,ids,x)
        finite((x,components),'independent calibration');x=np.asarray(x);c=np.asarray(components);w=prob[i,np.asarray(ids)]/q[np.asarray(ids)]
        geom=physical_observables(x);r=np.linalg.norm(x,axis=-1)
        calibration.append(dict(components=np.sum(c*w[:,None],axis=0)/w.sum(),
            radial=np.histogram(r.ravel(),edges,weights=np.repeat(w,6))[0]/w.sum()/width,
            **{k:float(np.dot(w,v)/w.sum()) for k,v in geom.items()}))
    output.mkdir(parents=True)
    write_json(output/'control_variates.json',dict(independent_calibration_fold_in=1000000,
        constants=[{k:np.asarray(v).tolist() for k,v in values.items()} for values in calibration],
        note='Calibration constants use separate draws; final observable estimates are not self-normalized.'))
    rows=[];xx=[];cc=[];ww=[];ii=[];zz=[];profiles=[]
    for repeat in range(repeats):
        ids,z,acceptance=draw_repeat(jax.random.fold_in(jax.random.PRNGKey(seed),repeat));one_x=[];one_c=[];one_w=[];one_r=[]
        for i,(name,model) in enumerate(zip(names,models)):
            flow=jax.tree_util.tree_map(jnp.asarray,model['params']);x=transform(flow,z);c,_=timed(energy,flow,ids,x)
            finite((x,c),'final evaluation');x=np.asarray(x);c=np.asarray(c);w=prob[i,np.asarray(ids)]/q[np.asarray(ids)]
            b=calibration[i]['components'];mean=b+np.mean(w[:,None]*(c-b),axis=0)
            row=dict(repeat=repeat,model=name,E=float(mean[0]),F=float(mean[0]-entropies[i]/6),K=float(mean[1]),Vtrap=float(mean[2]),Vee=float(mean[3]),
                     S=entropies[i],acceptance=float(acceptance),importance_ESS_fraction=float(w.sum()**2/np.sum(w*w)/batch))
            for key,values in physical_observables(x).items():
                b=calibration[i][key];row[key]=float(b+np.mean(w*(values-b)))
            r=np.linalg.norm(x,axis=-1);raw=np.histogram(r.ravel(),edges,weights=np.repeat(w,6))[0]/batch/width
            radial=calibration[i]['radial']+raw-calibration[i]['radial']*w.mean()
            rows.append(row);one_x.append(x);one_c.append(c);one_w.append(w);one_r.append(radial)
        xx.append(one_x);cc.append(one_c);ww.append(one_w);profiles.append(one_r);ii.append(np.asarray(ids));zz.append(np.asarray(z))
        print(f'Z8 RK4={steps} eval={repeat+1}/{repeats} '+' '.join(f'{r["model"]}_F={r["F"]:.7f}' for r in rows[-len(names):]),flush=True)
    metrics=[k for k in rows[0] if k not in ['repeat','model']];summary=[];contrasts=[]
    for name in names:
        for key in metrics:
            values=np.array([r[key] for r in rows if r['model']==name]);summary.append(dict(model=name,observable=key,mean=float(values.mean()),SE=float(values.std(ddof=1)/np.sqrt(repeats))))
    for name in names[1:]:
        for key in metrics:
            a=np.array([r[key] for r in rows if r['model']==names[0]]);b=np.array([r[key] for r in rows if r['model']==name]);d=a-b
            contrasts.append(dict(comparison=f'{names[0]}_minus_{name}',observable=key,delta=float(d.mean()),paired_SE=float(d.std(ddof=1)/np.sqrt(repeats)),
                note='Historical training budgets are not matched; SE is paired evaluation Monte Carlo only.'))
    write_table(output/'repeats.tsv',rows);write_table(output/'summary.tsv',summary);write_table(output/'paired_differences.tsv',contrasts)
    np.savez_compressed(output/'evaluation.npz',x=np.asarray(xx),z=np.asarray(zz),components=np.asarray(cc),importance=np.asarray(ww),
                        state_indices=np.asarray(ii),model_names=np.array(names),probabilities=prob,proposal=q,entropies=np.asarray(entropies),
                        radial_edges=edges,radial_profiles=np.asarray(profiles),seed=seed)
    marker=dict(target_Z=8,flow_steps=steps,repeats=repeats,batch=batch,mcmc=mcmc,evaluation_seed=seed,
                model_names=names,checkpoint_sha256={n:digest(p) for n,p in zip(names,paths)},
                sampling='Common state labels and base coordinates; fixed proposal is .8 mean(p_model)+.2/K',
                uncertainty='Monte Carlo repeat SE; excludes training seed, residual base MCMC, ODE and PIMC continuum errors',
                historical_budget_matched=False,
                source_sha256={n:digest(Path(__file__).with_name(n)) for n in ['evaluate_final.py','fermiflow_jax.py','ode_kernels.py','occupation_model.py']},
                PIMC_reference_sha256=digest(Path(__file__).resolve().parents[1]/'references/PIMC_Z8_reference.npz'))
    if repeats>=2:plot(output,np.asarray(profiles),names,edges,summary)
    write_json(output/'COMPLETE.json',marker)
    return marker


def plot(output,profiles,names,edges,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained');centers=(edges[:-1]+edges[1:])/2
    colors=['#C05A35','#6584A3','#8A6CA8']
    for i,(name,color) in enumerate(zip(names,colors)):
        y=profiles[:,i].mean(0);se=profiles[:,i].std(0,ddof=1)/np.sqrt(len(profiles))
        axes[0].plot(centers,y,color=color,lw=1.8,label=name);axes[0].fill_between(centers,y-se,y+se,color=color,alpha=.12)
        f=next(r for r in summary if r['model']==name and r['observable']=='F');axes[1].errorbar(i,f['mean'],yerr=f['SE'],fmt='o',capsize=4,color=color)
    pimc=Path(__file__).resolve().parents[1]/'references/PIMC_Z8_reference.npz'
    with np.load(pimc,allow_pickle=False) as d:
        axes[0].plot(centers,d['density'],color='#176F7B',lw=1.8,label='PIMC finite-step radial reference')
        axes[0].fill_between(centers,d['density']-d['density_SE'],d['density']+d['density_SE'],color='#176F7B',alpha=.12)
    axes[0].set(xlabel='r',ylabel='dN/dr',xlim=(0,5.4),title='Z=8 paired independent radial profiles');axes[0].legend(fontsize=7,frameon=False)
    axes[1].set(xticks=range(len(names)),xticklabels=names,ylabel='Independent F',title='Historical references; budgets not matched')
    for tick in axes[1].get_xticklabels():tick.set_rotation(15)
    for ax in axes:ax.grid(alpha=.15)
    fig.savefig(output/'Z8_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoints',type=Path,nargs='+',required=True);p.add_argument('--names',nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=16);p.add_argument('--repeats',type=int,default=16)
    p.add_argument('--batch',type=int,default=2048);p.add_argument('--mcmc',type=int,default=4096);p.add_argument('--microbatch',type=int,default=8);p.add_argument('--seed',type=int,default=931008)
    p.add_argument('--require-gpu',action='store_true');a=p.parse_args()
    if len(a.names)!=len(a.checkpoints) or a.repeats<2:p.error('Model names must match checkpoints; repeats>=2')
    evaluate(a.checkpoints,a.names,a.output,a.steps,a.repeats,a.batch,a.mcmc,a.microbatch,a.seed,a.require_gpu)
