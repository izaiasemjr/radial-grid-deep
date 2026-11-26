"""Unseen enrollment: disjoint identities, multiple acquisitions and frozen models."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src/deep_learning"))
from local_matcher import make_model
from predict_local_matcher import predict,load_external_gallery
from protocol import file_hash
from unseen_gallery_protocol import audit_population,subject_bootstrap
from evaluate_unseen_gallery import score_subsets


class UnseenGalleryTests(unittest.TestCase):
    def test_population_keeps_two_hair_acquisitions_and_unused_neutrals(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            experiment=Path(tmp)/"experiment"
            descriptors=experiment/"feature_extraction/sparse_15/descriptors"
            context=experiment/"pipeline/resolved-context.json"
            context.parent.mkdir(parents=True);context.write_text('{}')
            ids=[f"bs000_{c}" for c in ("N_N_0","O_MOUTH_0","O_EYE_0","O_GLASSES_0","O_HAIR_0","O_HAIR_1")]
            ids += [f"bs001_{c}" for c in ("N_N_0","N_N_1","O_MOUTH_0","O_EYE_0","O_GLASSES_0")]
            rng=np.random.default_rng(1)
            for sid in ids:
                path=descriptors/sid.split('_')[0]/(sid+'-desc.pcd')
                path.parent.mkdir(parents=True,exist_ok=True)
                header=b'FIELDS fpfh\nSIZE 4\nTYPE F\nCOUNT 33\nWIDTH 106\nHEIGHT 1\nPOINTS 106\nDATA binary\n'
                path.write_bytes(header+rng.uniform(.1,10,(106,33)).astype('<f4').tobytes())
            config={"expected_subjects":2,"expected_common_subjects":1,
                    "expected_inventory":{"N_N":3,"O_MOUTH":2,"O_EYE":2,"O_GLASSES":2,"O_HAIR":2},
                    "expected_probes":{"O_MOUTH":2,"O_EYE":2,"O_GLASSES":2,"O_HAIR":2}}
            population=audit_population(descriptors,["bs099"],config)
            self.assertEqual((len(population["gallery"]),len(population["probes"])),(2,8))
            self.assertEqual(population["common"],["bs000"])
            self.assertEqual(sum(r["role"]=="unused_neutral" for r in population["records"]),1)
            self.assertTrue(any(r["sample_id"]=="bs000_O_HAIR_1" for r in population["probes"]))

    def test_subject_bootstrap_preserves_multiple_hair_probes_of_same_person(self):
        classes=["a","b","c","d"]
        pairs=[(s,c) for s in classes for c in ("O_MOUTH","O_EYE","O_HAIR","O_GLASSES")]+[("a","O_HAIR")]
        subjects=np.array([s for s,c in pairs]);conditions=np.array([c for s,c in pairs])
        correct=np.ones((2,len(pairs)));correct[:,-1]=0
        weights=np.array([[4,0,0,0],[0,4,0,0]])
        estimates,draws,_=subject_bootstrap(correct,subjects,conditions,classes,{"seed":1,"resamples":2},weights)
        self.assertEqual(estimates["O_HAIR"],80)
        np.testing.assert_array_equal(draws["O_HAIR"],[50,100])
        np.testing.assert_array_equal(draws["O_ALL"],[80,100])

    def test_external_gallery_changes_class_count_without_changing_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root=Path(tmp);torch.manual_seed(2)
            rng=np.random.default_rng(2)
            blocks=rng.uniform(.1,1,(3,106,3,11)).astype(np.float32)
            l1=(blocks/blocks.sum(-1,keepdims=True)).reshape(3,106,33)
            settings={"temperature":.1,"rejection_cost":.5,"cnn":{}}
            model=make_model("mean_n0",np.zeros((106,3)),np.zeros(33),np.ones(33),settings,2)
            cp={"variant":"mean_n0","positions":model.positions,"mean":model.mean.reshape(33),"std":model.std.reshape(33),
                "settings":settings,"classes":["old_a","old_b"],"state_dict":model.state_dict(),
                "gallery_l1":torch.from_numpy(l1[:2]),"gallery_ids":["old_a_N_N_0","old_b_N_N_0"],"arm":"registered","seed":17,"epoch":1}
            path=root/"old.pt";torch.save(cp,path)
            gallery=root/"new.npz"
            np.savez(gallery,l1=l1,classes=np.array(["new_a","new_b","new_c"]),sample_ids=np.array(["a0","b0","c0"]),arm=np.array("registered"))
            before=file_hash(path)
            result,_=predict(path,l1[2]*100,gallery)
            self.assertEqual(result["gallery_subjects"],3)
            self.assertEqual(result["predicted_subject"],"new_c")
            self.assertEqual(file_hash(path),before)
            with self.assertRaisesRegex(ValueError,"registration arm"):
                load_external_gallery(gallery,"unregistered")

    def test_metrics_preserve_true_support_when_one_subject_has_two_hair_scans(self):
        classes=["a","b"]
        probes=[{"subject":s,"condition":c,"class_index":classes.index(s)} for s in classes for c in ("O_MOUTH","O_EYE","O_GLASSES")]
        probes += [{"subject":"a","condition":"O_HAIR","class_index":0}]*2
        probabilities=np.array([[.9,.1] if r["class_index"]==0 else [.1,.9] for r in probes])
        population={"classes":classes,"common":["a"],"probes":probes}
        metrics,_,_=score_subsets(probabilities,population)
        hair=next(r for r in metrics if r["scope"]=="all_available" and r["condition"]=="O_HAIR")
        self.assertEqual((hair["samples"],hair["supported_classes"]),(2,1))
        self.assertEqual(hair["macro_f1_supported"],1)
        self.assertEqual(hair["macro_f1_all_classes"],.5)
        common=next(r for r in metrics if r["scope"]=="common_subjects" and r["condition"]=="O_ALL")
        self.assertEqual(common["samples"],5)


if __name__=="__main__":
    unittest.main()
