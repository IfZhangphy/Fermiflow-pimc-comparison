"""Train Z5,Z6,Z7,Z8 serially from the actual preceding model, 500 updates each."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import jax
import numpy as np

from experiment_io import load_checkpoint,save_checkpoint,digest,write_json,write_table
from ladder_io import make_stage,write_stage,historical_reference,verify_training_source

HERE=Path(__file__).resolve().parent


def launch(command,log,env,label):
    print('START',label,flush=True)
    with log.open('w',encoding='utf-8') as f:
        p=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='backslashreplace',env=env)
        for line in p.stdout:f.write(line);f.flush();print(line,end='',flush=True)
        code=p.wait()
    if code:raise RuntimeError(f'{label} failed ({code}); all checkpoints retained in the output. See {log}')
    print('END',label,flush=True)


def main():
    sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--anchor',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=500);p.add_argument('--flow-lr',type=float,default=.001);p.add_argument('--state-lr',type=float,default=.001)
    p.add_argument('--batch',type=int,default=2048);p.add_argument('--grad-accum',type=int,default=4);p.add_argument('--microbatch',type=int,default=8)
    p.add_argument('--mcmc',type=int,default=512);p.add_argument('--samples',type=int,default=100000);p.add_argument('--sample-mcmc',type=int,default=8192)
    p.add_argument('--stage-eval-repeats',type=int,default=4);p.add_argument('--eval-repeats',type=int,default=16);p.add_argument('--eval-batch',type=int,default=2048)
    p.add_argument('--eval-mcmc',type=int,default=4096);p.add_argument('--seed',type=int,default=946021);p.add_argument('--max-compiled-gib',type=float,default=24.)
    p.add_argument('--cpu-smoke',action='store_true');a=p.parse_args()
    if a.cpu_smoke:
        a.epochs=1;a.batch=2;a.grad_accum=1;a.microbatch=1;a.mcmc=4;a.samples=4;a.sample_mcmc=8;a.eval_repeats=2;a.eval_batch=2;a.eval_mcmc=8
    elif jax.default_backend()!='gpu':raise RuntimeError('Scientific ladder requires CUDA; --cpu-smoke is software validation only')
    if min(a.epochs,a.batch,a.grad_accum,a.microbatch,a.mcmc,a.samples,a.sample_mcmc,a.eval_batch,a.eval_mcmc)<1 or min(a.eval_repeats,a.stage_eval_repeats)<2:
        p.error('Positive sizes, >=2 evaluation repeats required')
    root=a.output.resolve();root.mkdir(parents=True,exist_ok=True);(root/'logs').mkdir(exist_ok=True)
    anchor=a.anchor.resolve();saved=load_checkpoint(anchor);verify_training_source(anchor,saved,4.,500)
    plan={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    plan.update(anchor_sha256=digest(anchor),targets=[5,6,7,8],new_training_updates=4*a.epochs,
                training='All flow and occupation parameters; fresh Adam and control variates at each new coupling',
                comparison='Final same-H Z8 versus bundled historical Z8 models; historical budgets not matched',
                physics_sha256={n:digest(HERE/n) for n in ['fermiflow_jax.py','environment_field.py','correlation_field.py','post_field.py','ode_kernels.py','train_joint.py']})
    settings_file=root/'ladder_settings.json'
    if settings_file.exists() and json.loads(settings_file.read_text(encoding='utf-8'))!=plan:raise ValueError('Existing ladder settings or anchor changed')
    if not settings_file.exists():write_json(settings_file,plan)
    env=dict(os.environ,JAX_PLATFORMS='cpu' if a.cpu_smoke else 'cuda',JAX_ENABLE_X64='true',XLA_PYTHON_CLIENT_PREALLOCATE='false',PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    previous=anchor;stage_rows=[]
    for z in [5,6,7,8]:
        stage=root/f'Z{z}';stage.mkdir(exist_ok=True)
        settings=dict(flow_lr=a.flow_lr,state_lr=a.state_lr,exploration=.2,baseline_decay=.9,max_compiled_gib=a.max_compiled_gib,
            samples=a.samples,sample_mcmc_steps=a.sample_mcmc,sample_seed=45000+z,seed=a.seed+100*z,target_epochs=a.epochs,
            mode='train',state_model='table',ar_width=32,batch=a.batch,grad_accum=a.grad_accum,microbatch=a.microbatch,mcmc_steps=a.mcmc,software_smoke=a.cpu_smoke)
        initial=stage/'input/initial_checkpoint.pkl'
        if not initial.exists():write_stage(initial.parent,make_stage(previous,z,settings,500 if z==5 else a.epochs))
        prepared=load_checkpoint(initial)
        if prepared['metadata']['transfer']['source_sha256']!=digest(previous):raise ValueError('Stage no longer uses the preceding trained checkpoint')
        train=stage/'training';marker=train/'COMPLETE.json'
        if not marker.exists():
            if train.exists():raise FileExistsError(f'Partial stage preserved: {train}. Do not restart from the independent scan; recover its saved checkpoint into a new folder.')
            command=[sys.executable,'-u',str(HERE/'train_joint.py'),'--resume-checkpoint',str(initial),'--output-dir',str(train),
                     '--state-model','table','--target-epochs',str(a.epochs),'--mode','train','--require-n6']
            if not a.cpu_smoke:command+=['--require-gpu']
            launch(command,root/'logs'/f'Z{z}_training.log',env,f'Z={z}: train {a.epochs} updates from Z={z-1}')
        previous=train/'checkpoint.pkl';trained=load_checkpoint(previous)
        verify_training_source(previous,trained,float(z),a.epochs)
        with np.load(train/'samples.npz',allow_pickle=False) as d:
            if d['x'].shape!=(a.samples,6,2) or not np.isfinite(d['x']).all():raise ValueError('Invalid stage sample export')
        evaluation=stage/'evaluation_rk4_8'
        if not a.cpu_smoke and not (evaluation/'COMPLETE.json').exists():
            command=[sys.executable,'-u',str(HERE/'evaluate_warmstart.py'),'--checkpoint',str(previous),'--output',str(evaluation),
                     '--seed',str(932000+z),'--steps','8','--repeats',str(a.stage_eval_repeats),'--batch',str(a.eval_batch),
                     '--mcmc',str(a.eval_mcmc),'--microbatch',str(a.microbatch),'--require-gpu']
            launch(command,root/'logs'/f'Z{z}_stage_evaluation.log',env,f'Z={z}: independent stage evaluation')
        transfer=prepared['metadata']['transfer'];row=dict(Z=z,source_Z=z-1,stage_updates=a.epochs,
            total_inherited_updates=transfer['inherited_updates']+a.epochs,checkpoint=str(previous),checkpoint_sha256=digest(previous),
            actual_parent_sha256=transfer['source_sha256'],samples=str(train/'samples.npz'))
        if evaluation.exists():
            stats=json.loads((evaluation/'summary.json').read_text(encoding='utf-8'))
            for name in ['F','E','S','shell']:row[name]=stats[name]['mean'];row[name+'_SE']=stats[name]['SE']
        stage_rows.append(row);write_json(stage/'STAGE_COMPLETE.json',row)
        write_json(root/'progress.json',dict(completed_targets=[r['Z'] for r in stage_rows],final_target=8,status='training' if z<8 else 'final_evaluation'))
    # Final comparison uses the actual Z8 endpoint, never a new independent Z8 initialization.
    references=root/'historical_references';references.mkdir(exist_ok=True);paths=[previous];names=['ladder_Z8']
    for name in ['historical_Z8_radial_joint200','historical_Z8_shape1000']:
        dest=references/(name+'.pkl');raw=HERE.parent/'references'/(name+'.pkl')
        if not dest.exists():save_checkpoint(dest,historical_reference(raw,saved))
        paths.append(dest);names.append(name)
    for steps in ([8] if a.cpu_smoke else [8,16]):
        out=root/f'final_Z8_rk4_{steps}'
        if not (out/'COMPLETE.json').exists():
            if out.exists():raise FileExistsError(f'Incomplete final evaluation preserved: {out}')
            command=[sys.executable,'-u',str(HERE/'evaluate_final.py'),'--checkpoints',*[str(p) for p in paths],'--names',*names,
                     '--output',str(out),'--steps',str(steps),'--repeats',str(a.eval_repeats),'--batch',str(a.eval_batch),'--mcmc',str(a.eval_mcmc),
                     '--microbatch',str(a.microbatch),'--seed','931008']
            if not a.cpu_smoke:command+=['--require-gpu']
            launch(command,root/'logs'/f'final_Z8_rk{steps}.log',env,f'Z8 final paired comparison RK4={steps}')
        marker=json.loads((out/'COMPLETE.json').read_text(encoding='utf-8'))
        if marker['checkpoint_sha256']!={n:digest(p) for n,p in zip(names,paths)}:raise ValueError('Existing final evaluation belongs to different checkpoints')
    if not a.cpu_smoke:
        def read_rows(path):
            import csv
            with path.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
        coarse=read_rows(root/'final_Z8_rk4_8/repeats.tsv');fine=read_rows(root/'final_Z8_rk4_16/repeats.tsv');checks=[]
        for name in names:
            x=[r for r in coarse if r['model']==name];y=[r for r in fine if r['model']==name]
            d=np.array([float(b['E'])-float(a['E']) for a,b in zip(x,y)])
            checks.append(dict(model=name,delta_E_16_minus_8=float(d.mean()),paired_SE=float(d.std(ddof=1)/np.sqrt(len(d)))))
        write_table(root/'integration_check.tsv',checks)
    write_table(root/'ladder_summary.tsv',stage_rows)
    write_json(root/('SOFTWARE_SMOKE_COMPLETE.json' if a.cpu_smoke else 'LADDER_COMPLETE.json'),
        dict(status='complete',scientific_result=not a.cpu_smoke,start_Z=4,target_Z=8,stage_targets=[5,6,7,8],updates_per_stage=a.epochs,
             additional_updates=4*a.epochs,historical_budget_matched=False,note='Final target remains the original Z=8.'))
    write_json(root/'progress.json',dict(completed_targets=[5,6,7,8],final_target=8,status='complete'))
    print('LADDER_COMPLETE',root,flush=True)


if __name__=='__main__':main()
