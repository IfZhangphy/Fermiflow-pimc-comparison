"""Exact adjacent-coupling transfer; source checkpoints remain untouched."""
from copy import deepcopy
from pathlib import Path
import json

import jax
import numpy as np

import fermiflow_jax as ff
import environment_field
import correlation_field
from experiment_io import ARCHITECTURE,load_checkpoint,save_checkpoint,validate_old_checkpoint,digest,write_json

jax.config.update('jax_enable_x64',True)

HERE=Path(__file__).resolve().parent
PHYSICS_FILES=('fermiflow_jax.py','environment_field.py','correlation_field.py','post_field.py',
               'occupation_model.py','ode_kernels.py','fwdlap.py')


def copy_tree(value,zeros=False):
    return jax.tree_util.tree_map(lambda x:np.zeros_like(x) if zeros else np.array(x,copy=True),value)


def fresh_adam(value):
    return dict(m=copy_tree(value,True),v=copy_tree(value,True),step=np.asarray(0,dtype=np.int32))


def verify_training_source(path,saved,expected_Z,expected_epochs):
    cfg=validate_old_checkpoint(saved)
    if saved.get('architecture')!=ARCHITECTURE or saved.get('state_model_kind')!='table':
        raise ValueError('Expected the trained composite ODE + table occupation checkpoint')
    if (cfg.nup,cfg.ndown,cfg.beta,cfg.delta_e,cfg.hidden_layers)!=(6,0,6.,4.,1) or len(saved['states'])!=524:
        raise ValueError('Physical setting, network depth or 524-state basis differs')
    if cfg.z_strength!=expected_Z or saved['completed_epochs']!=expected_epochs:
        raise ValueError('Source coupling/update budget does not match the actual preceding stage')
    for name in ['optimizer_flow','optimizer_state']:
        if int(saved[name]['step'])!=expected_epochs:raise ValueError('Source Adam counter mismatch')
    for name in PHYSICS_FILES:
        recorded=saved['metadata']['source_files'][name]
        if recorded!=digest(HERE/name):raise ValueError(f'Physics/gradient source changed: {name}')
        original=Path(path).parent/'code'/name
        if not original.exists() or digest(original)!=recorded:raise ValueError(f'Original source missing or modified: {original}')
    snapshot=json.loads((HERE.parent/'SOURCE_SNAPSHOT.json').read_text(encoding='utf-8'))
    accepted={snapshot['source_files']['train_joint.py']['source_sha256'],digest(HERE/'train_joint.py')}
    if saved['metadata']['source_files']['train_joint.py'] not in accepted:
        raise ValueError('Unknown training entrypoint; only original Z<=7 and guard-only Z<=8 versions accepted')
    return cfg


def make_stage(source_path,target_Z,settings,expected_source_epochs):
    source_path=Path(source_path);source=load_checkpoint(source_path)
    source_Z=float(source['config']['z_strength'])
    if target_Z!=source_Z+1 or target_Z not in (5,6,7,8):raise ValueError('The ladder must use the immediately previous trained coupling')
    verify_training_source(source_path,source,source_Z,expected_source_epochs)
    lineage=deepcopy(source['metadata'].get('settings',{}).get('ladder_lineage',[]))
    if [x['target_Z'] for x in lineage]!=list(range(5,int(source_Z)+1)):
        raise ValueError('Broken lineage: independent per-Z scan models cannot replace trained ladder stages')
    inherited=(lineage[-1]['inherited_updates']+source['completed_epochs']) if lineage else source['completed_epochs']
    lineage.append(dict(source_Z=source_Z,target_Z=int(target_Z),source_checkpoint=str(source_path.resolve()),
                        source_sha256=digest(source_path),source_stage_updates=int(source['completed_epochs']),
                        inherited_updates=int(inherited),planned_stage_updates=settings['target_epochs']))
    settings=deepcopy(settings);settings['ladder_lineage']=lineage
    cfg=deepcopy(source['config']);cfg.update(z_strength=float(target_Z),epochs=settings['target_epochs'],
        seed=settings['seed'],batch=settings['batch'],grad_accum=settings['grad_accum'],microbatch=settings['microbatch'],
        mcmc_steps=settings['mcmc_steps'],samples=settings['samples'],learning_rate=settings['flow_lr'])
    flow=copy_tree(source['params']);phi=copy_tree(source['state_model_params']);logits=np.array(source['logits'],copy=True)
    logp=phi['logits']-np.logaddexp.reduce(phi['logits'])
    np.testing.assert_allclose(logp,logits,atol=1e-12,rtol=0)
    # Any independently fixed constant is a valid control variate. Rescale the
    # old Coulomb component for a sensible target-H constant, not a state update.
    baseline=np.array(source['metric_baseline'],dtype=float,copy=True)
    if baseline.shape!=(4,) or not np.isfinite(baseline).all():raise ValueError('Invalid source baseline')
    baseline[3]*=target_Z/source_Z;baseline[0]=baseline[1:].sum()
    metadata=dict(architecture=ARCHITECTURE,config=cfg,settings=settings,
                  transfer=lineage[-1],source_files={p.name:digest(p) for p in sorted(HERE.glob('*.py'))})
    result=dict(architecture=ARCHITECTURE,config=cfg,metadata=metadata,state_model_kind='table',
        reference_logits=logits.copy(),states=np.array(source['states'],copy=True),state_energies=np.array(source['state_energies'],copy=True),
        params=flow,state_model_params=phi,logits=logits,optimizer_flow=fresh_adam(flow),optimizer_state=fresh_adam(phi),
        training_key=np.asarray(jax.random.PRNGKey(settings['seed'])),completed_epochs=0,history=[],
        baselines=np.full(len(logits),baseline[0]),baseline_counts=np.zeros(len(logits),dtype=np.int64),
        global_baseline=float(baseline[0]),metric_baseline=baseline)
    validate_old_checkpoint(result)
    return result


def write_stage(folder,value):
    folder=Path(folder)
    if folder.exists():raise FileExistsError(folder)
    folder.mkdir(parents=True)
    save_checkpoint(folder/'initial_checkpoint.pkl',value)
    write_json(folder/'transfer.json',value['metadata']['transfer'])
    check=load_checkpoint(folder/'initial_checkpoint.pkl')
    assert check['completed_epochs']==int(check['optimizer_flow']['step'])==int(check['optimizer_state']['step'])==0
    return folder/'initial_checkpoint.pkl'


def historical_reference(raw_path,anchor):
    raw_path=Path(raw_path)
    snapshot=json.loads((HERE.parent/'SOURCE_SNAPSHOT.json').read_text(encoding='utf-8'))
    if digest(raw_path)!=snapshot['source_files'][raw_path.name]['sha256']:raise ValueError('Bundled Z8 reference changed')
    old=load_checkpoint(raw_path);cfg=ff.Config(**old['config'])
    if (cfg.z_strength,cfg.nup,cfg.ndown,cfg.beta,cfg.delta_e,cfg.hidden_layers)!=(8.,6,0,6.,4.,1):
        raise ValueError('Historical model does not represent the same Z8 physical system')
    for name in ['states','state_energies']:np.testing.assert_array_equal(old[name],anchor[name])
    params=copy_tree(old['params']);added=[]
    if 'environment' not in params:
        params['environment']=copy_tree(environment_field.init_parameters(jax.random.PRNGKey(1),16));added.append('environment')
    if 'shape_post' not in params:
        params['shape_post']=copy_tree(correlation_field.init_parameters(jax.random.PRNGKey(2),8));added.append('shape_post')
    for name in added:
        heads=[params[name]['one'],params[name]['pair']] if name=='environment' else [params[name]]
        for head in heads:np.testing.assert_array_equal(head['weights'][-1],np.zeros_like(head['weights'][-1]))
    value=deepcopy(old);value['params']=params;value['architecture']=ARCHITECTURE
    value['metadata']=dict(old['metadata'],reference_adapter=dict(raw_file=raw_path.name,raw_sha256=digest(raw_path),
        original_architecture=old.get('architecture'),added_identity_heads=added,evaluation_only=True,
        note='No historical parameter or occupation is retrained; identity heads preserve the transport.'))
    validate_old_checkpoint(value)
    return value
