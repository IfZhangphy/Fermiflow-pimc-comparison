"""Check real anchor transfer, strict lineage, source preservation and Z8 references."""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import unittest

import jax
import jax.numpy as jnp
import numpy as np

import fermiflow_jax as ff
from experiment_io import load_checkpoint,save_checkpoint,digest,write_json
from ladder_io import make_stage,write_stage,historical_reference

ANCHOR=None
OUT=None
HERE=Path(__file__).resolve().parent


def settings(z):
    return dict(flow_lr=.001,state_lr=.001,exploration=.2,baseline_decay=.9,max_compiled_gib=24.,samples=100000,
                sample_mcmc_steps=8192,sample_seed=45000+z,seed=946021+100*z,target_epochs=500,
                mode='train',state_model='table',ar_width=32,batch=2048,grad_accum=4,microbatch=8,mcmc_steps=512,software_smoke=True)


def synthetic_completed(folder,value):
    # Only for unit-testing checkpoint handoff, never a physical training result.
    folder.mkdir();(folder/'code').mkdir()
    for p in HERE.glob('*.py'):shutil.copy2(p,folder/'code'/p.name)
    value=deepcopy(value);value['completed_epochs']=500
    value['optimizer_flow']['step']=np.asarray(500,dtype=np.int32);value['optimizer_state']['step']=np.asarray(500,dtype=np.int32)
    value['params']['mu']['weights'][0][0,0]+=1e-6
    value['metadata']['software_test_only']=True
    save_checkpoint(folder/'checkpoint.pkl',value)
    return folder/'checkpoint.pkl'


class LadderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.anchor=load_checkpoint(ANCHOR);cls.original_sha=digest(ANCHOR)
        cls.first=make_stage(ANCHOR,5,settings(5),500)

    def test_full_parameter_and_occupation_copy(self):
        for key in ['params','state_model_params','states','state_energies','logits']:
            for a,b in zip(jax.tree_util.tree_leaves(self.anchor[key]),jax.tree_util.tree_leaves(self.first[key])):np.testing.assert_array_equal(a,b)
        self.assertEqual(sum(np.asarray(v).size for v in jax.tree_util.tree_leaves(self.first['params'])),1232)

    def test_target_Hamiltonian_and_runtime(self):
        self.assertEqual(self.first['config']['z_strength'],5.)
        self.assertEqual(self.first['config']['hidden_layers'],1)
        self.assertEqual(self.first['config']['samples'],100000)
        self.assertEqual(len(self.first['states']),524)
        self.assertEqual(self.first['metadata']['settings']['ladder_lineage'][0]['inherited_updates'],500)

    def test_optimizer_RNG_and_baseline_reset(self):
        s=self.first
        self.assertEqual(s['completed_epochs'],0);self.assertEqual(s['history'],[])
        for key in ['optimizer_flow','optimizer_state']:
            self.assertEqual(int(s[key]['step']),0)
            for x in jax.tree_util.tree_leaves((s[key]['m'],s[key]['v'])):np.testing.assert_array_equal(x,np.zeros_like(x))
        np.testing.assert_array_equal(s['training_key'],jax.random.PRNGKey(settings(5)['seed']))
        self.assertEqual(s['baseline_counts'].sum(),0)
        b=self.anchor['metric_baseline'];expected=b.copy();expected[3]*=5/4;expected[0]=expected[1:].sum()
        np.testing.assert_array_equal(s['metric_baseline'],expected)

    def test_sequential_handoff_reaches_original_target_Z8(self):
        value=self.first
        for z in [6,7,8]:
            path=synthetic_completed(OUT/f'synthetic_Z{z-1}',value)
            old=load_checkpoint(path);value=make_stage(path,z,settings(z),500)
            np.testing.assert_array_equal(value['params']['mu']['weights'][0],old['params']['mu']['weights'][0])
            self.assertEqual(value['metadata']['transfer']['source_sha256'],digest(path))
        self.assertEqual(value['config']['z_strength'],8.)
        self.assertEqual([r['target_Z'] for r in value['metadata']['settings']['ladder_lineage']],[5,6,7,8])
        self.assertEqual(value['metadata']['transfer']['inherited_updates']+500,2500)

    def test_independent_scan_shortcut_rejected(self):
        with self.assertRaises(ValueError):make_stage(ANCHOR,8,settings(8),500)
        with self.assertRaises(ValueError):make_stage(ANCHOR.parent.parent/'Z5/checkpoint.pkl',6,settings(6),500)

    def test_historical_identity_adapter_preserves_physics(self):
        z=jnp.asarray(np.random.default_rng(19).normal(size=(2,6,2)))
        for name in ['historical_Z8_radial_joint200.pkl','historical_Z8_shape1000.pkl']:
            path=HERE.parent/'references'/name;old=load_checkpoint(path);adapted=historical_reference(path,self.anchor)
            def forward(params):return jax.vmap(lambda x:ff.flow_forward(params,x,8,1e-6,'rk4',1e-6,1e-8,4096,'direct'))(z)
            original=np.asarray(jax.jit(forward)(jax.tree_util.tree_map(jnp.asarray,old['params'])))
            actual=np.asarray(jax.jit(forward)(jax.tree_util.tree_map(jnp.asarray,adapted['params'])))
            np.testing.assert_allclose(actual,original,atol=2e-12,rtol=0)
            x=jnp.asarray(original);ids=jnp.asarray([0,1],dtype=jnp.int32);states=jnp.asarray(old['states']);cfg=ff.Config(**old['config'])
            before=np.asarray(jax.jit(lambda p:ff._flow_logprob_fn(p,states,ids,x,cfg))(jax.tree_util.tree_map(jnp.asarray,old['params'])))
            after=np.asarray(jax.jit(lambda p:ff._flow_logprob_fn(p,states,ids,x,cfg))(jax.tree_util.tree_map(jnp.asarray,adapted['params'])))
            np.testing.assert_allclose(after,before,atol=2e-10,rtol=0)
            np.testing.assert_array_equal(adapted['logits'],old['logits'])

    def test_roundtrip_and_source_preserved(self):
        path=write_stage(OUT/'roundtrip',self.first);s=load_checkpoint(path)
        self.assertEqual(s['config']['z_strength'],5.)
        np.testing.assert_array_equal(s['params']['mu']['weights'][0],self.anchor['params']['mu']['weights'][0])
        self.assertEqual(digest(ANCHOR),self.original_sha)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--anchor',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    ANCHOR=a.anchor;OUT=a.output;OUT.mkdir(parents=True,exist_ok=False)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(LadderTests))
    write_json(OUT/'validation.json',dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        devices=[str(d) for d in jax.devices()],source_anchor_unchanged=digest(ANCHOR)==LadderTests.original_sha))
    if not result.wasSuccessful():raise SystemExit(1)
