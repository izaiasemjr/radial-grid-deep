"""Meaningful checks for local gating, donor provenance and reproducible corruptions."""
import sys
import unittest
import tempfile
import json
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src/deep_learning"))
from local_matcher import LocalMatcher, rejection_distance, reliability_loss
from neutral_corruptions import NeutralCorruptions, fixed_validation_bank
from evaluate_local_matcher import persist_predictions
from train_local_matcher import run_suite


class LocalMatcherTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng=np.random.default_rng(4)
        self.positions=rng.uniform(-1,1,(106,3)).astype(np.float32)
        blocks=rng.uniform(.1,3,(6,106,3,11)).astype(np.float32)
        self.training=(blocks/blocks.sum(-1,keepdims=True)).reshape(6,106,33)
        self.labels=np.array([0,1,2,0,1,2])
        self.ids=np.array([f"bs{i%3:03d}_N_N_{i//3}" for i in range(6)])

    def test_rejection_cost_never_rewards_erasing_everything(self):
        distance=torch.rand(2,3,106)
        torch.testing.assert_close(rejection_distance(distance,torch.zeros_like(distance)),torch.full((2,3),.5))
        torch.testing.assert_close(rejection_distance(distance,torch.ones_like(distance)),distance.mean(-1))
        distance=torch.ones(2,106)*.1
        weight=torch.zeros_like(distance);weight[0,0]=1;weight[1,:40]=1
        distance[0,0]=0
        scores=rejection_distance(distance,weight)
        self.assertGreater(float(scores[0]),float(scores[1]))

    def test_candidate_chunking_preserves_scores_and_gradients(self):
        torch.manual_seed(9)
        model=LocalMatcher(self.positions,np.zeros(33),np.ones(33))
        q=torch.from_numpy(self.training[:2]);g=torch.from_numpy(self.training[2:])
        full=model(q,g)
        loss=full.square().sum();loss.backward()
        expected=[p.grad.clone() for p in model.parameters()]
        model.zero_grad()
        chunked=torch.cat([model(q,g[:2]),model(q,g[2:])],dim=1)
        chunked.square().sum().backward()
        torch.testing.assert_close(full,chunked,rtol=1e-5,atol=1e-6)
        for a,p in zip(expected,model.parameters()):
            torch.testing.assert_close(a,p.grad,rtol=5e-4,atol=2e-5)

    def test_corruption_only_mixes_other_training_identities_and_keeps_l1(self):
        generator=NeutralCorruptions(self.training,self.labels,self.ids,self.positions,17)
        changed,target,trace=generator.apply(self.training[:3],self.labels[:3],"disk",.25)
        for i,t in enumerate(trace):
            self.assertNotEqual(self.labels[t["donor_index"]],self.labels[i])
            mask=np.unpackbits(t["mask"])[:106].astype(bool)
            self.assertEqual(int(mask.sum()),round(106*.25))
            np.testing.assert_array_equal(changed[i,~mask],self.training[i,~mask])
            np.testing.assert_allclose(target[i,mask],1-t["eta"],atol=1e-7)
        np.testing.assert_allclose(changed.reshape(3,106,3,11).sum(-1),1,atol=1e-6)
        invalid=self.ids.copy();invalid[0]="bs000_N_N_2"
        with self.assertRaisesRegex(ValueError,"training neutrals"):
            NeutralCorruptions(self.training,self.labels,invalid,self.positions,1)

    def test_fixed_validation_bank_is_reproducible_and_never_changes_donors(self):
        original=self.training.copy()
        args=(self.training,self.labels,self.ids,self.positions,self.training[:3],self.labels[:3],2026111601)
        a,v,trace=fixed_validation_bank(*args)
        b,w,other=fixed_validation_bank(*args)
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(v,w)
        np.testing.assert_array_equal(self.training,original)
        self.assertEqual(a.shape,(9,3,106,33))
        self.assertEqual(len(trace),27)

    def test_reliability_targets_are_not_classifier_inputs_and_utility_gets_gradients(self):
        model=LocalMatcher(self.positions,np.zeros(33),np.ones(33))
        logits,details=model(torch.from_numpy(self.training[:2]),torch.from_numpy(self.training[2:]),True)
        truth=torch.ones(2,106);truth[:,:30]=.2
        objective=torch.nn.functional.cross_entropy(logits,torch.tensor([0,1]))+.5*reliability_loss(details["reliability"],truth)
        objective.backward()
        self.assertTrue(torch.isfinite(objective))
        self.assertGreater(float(model.gates[-1].weight.grad[0].abs().sum()),0)
        self.assertGreater(float(model.gates[-1].weight.grad[1].abs().sum()),0)
        self.assertTrue(torch.isfinite(reliability_loss(details["reliability"],torch.ones(2,106))))

    def test_local_encoder_can_learn_distinct_neutral_acquisitions(self):
        torch.manual_seed(4)
        rng=np.random.default_rng(3)
        gallery=np.full((3,106,3,11),.01,dtype=np.float32)
        for c in range(3):
            gallery[c,:,:,c]=.9
        gallery/=gallery.sum(-1,keepdims=True)
        query=np.maximum(gallery+rng.normal(0,.001,gallery.shape).astype(np.float32),.001)
        query/=query.sum(-1,keepdims=True)
        model=LocalMatcher(np.zeros((106,3)),np.zeros(33),np.ones(33),gate="utility")
        q,g=torch.from_numpy(query.reshape(3,106,33)),torch.from_numpy(gallery.reshape(3,106,33))
        labels=torch.arange(3);optimizer=torch.optim.AdamW(model.parameters(),lr=.003)
        initial=float(torch.nn.functional.cross_entropy(model(q,g),labels).detach())
        for _ in range(40):
            loss=torch.nn.functional.cross_entropy(model(q,g),labels)
            optimizer.zero_grad();loss.backward();optimizer.step()
        final=float(torch.nn.functional.cross_entropy(model(q,g),labels).detach())
        self.assertLess(final,initial*.5)
        torch.testing.assert_close(model(q,g).argmax(1),labels)

    def test_evaluation_artifacts_keep_common_subjects_and_full_class_space(self):
        classes=["bs000","bs001","bs002"]
        conditions=np.repeat(["N_N","O_MOUTH","O_EYE","O_HAIR","O_GLASSES"],3)
        labels=np.tile(np.arange(3),5)
        test={"y":labels,"conditions":conditions,"subjects":np.array(classes*5),
              "sample_ids":np.array([f"{classes[y]}_{c}_0" for y,c in zip(labels,conditions)])}
        probabilities=np.eye(3)[labels]*.8+.2/3
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            metrics,rows,means=persist_predictions(Path(tmp),"registered","fixture",17,probabilities,test,classes,classes[:2])
            pooled=next(r for r in metrics if r["scope"]=="common_subjects" and r["condition"]=="O_ALL")
            self.assertEqual((pooled["samples"],pooled["correct"]),(8,8))
            folder=Path(tmp)/"registered/fixture/seed_17"
            self.assertEqual(np.loadtxt(folder/"common_subjects_O_HAIR_confusion.csv",delimiter=",").shape,(3,3))
            with np.load(folder/"predictions.npz") as archive:
                np.testing.assert_allclose(archive["probabilities"],probabilities)

    def test_resuming_completed_suite_does_not_rewrite_its_frozen_state(self):
        config_path=ROOT/"configs/deep_learning/local_matcher_suite.json"
        config=json.loads(config_path.read_text())
        with tempfile.TemporaryDirectory(dir=ROOT/"data") as tmp:
            suite=Path(tmp)
            (suite/"config.json").write_text(json.dumps(config))
            (suite/"run.json").write_text('{"status":"complete"}')
            (suite/"frozen_checkpoints.json").write_text('{"checkpoints":[]}')
            (suite/"evaluation").mkdir()
            (suite/"evaluation/summary.json").write_text('{}')
            (suite/"REPORT.md").write_text('completed fixture')
            before={p.name:p.read_bytes() for p in suite.iterdir() if p.is_file()}
            self.assertEqual(run_suite(config_path,str(suite),resume=True),suite)
            self.assertEqual(before,{p.name:p.read_bytes() for p in suite.iterdir() if p.is_file()})


if __name__=="__main__":
    unittest.main()
