#!/usr/bin/env python3
"""Identify raw FPFH with a frozen matcher and its original or newly enrolled gallery."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_local_matcher import load_trained
from protocol import output_path
from run_cnn import write_json


def raw_to_l1(raw):
    raw=np.asarray(raw,dtype=np.float32)
    if raw.shape!=(106,33) or not np.isfinite(raw).all() or (raw<0).any():
        raise ValueError("Expected a finite nonnegative 106x33 raw FPFH array")
    blocks=raw.reshape(106,3,11)
    mass=blocks.sum(-1,keepdims=True)
    if (mass<=0).any():
        raise ValueError("Empty FPFH block")
    return (blocks/mass).reshape(1,106,33).copy()


def load_external_gallery(path, expected_arm):
    """Enrollment changes the gallery, never the encoder or its normalization."""
    with np.load(path,allow_pickle=False) as archive:
        l1=archive["l1"].astype(np.float32)
        classes=archive["classes"].astype(str).tolist()
        ids=archive["sample_ids"].astype(str).tolist()
        arm=str(archive["arm"].item())
    if arm!=expected_arm:
        raise ValueError("Gallery and checkpoint must use the same registration arm")
    if len(classes)<2 or len(set(classes))!=len(classes) or len(set(ids))!=len(ids) or len(ids)!=len(classes):
        raise ValueError("Expected one distinct enrollment acquisition per gallery identity")
    if l1.shape!=(len(classes),106,33) or not np.isfinite(l1).all() or (l1<0).any():
        raise ValueError("Invalid enrolled FPFH tensors")
    if not np.allclose(l1.reshape(-1,106,3,11).sum(-1),1,atol=1e-5):
        raise ValueError("Gallery histograms must already have per-block L1 normalization")
    return torch.from_numpy(l1),classes,ids


def predict(checkpoint,raw,gallery_path=None):
    model,cp=load_trained(checkpoint)
    if gallery_path is not None and not hasattr(model,"encode"):
        raise ValueError("Use a local matcher; the CNN classifier has a fixed identity head")
    gallery,classes,ids=(cp["gallery_l1"],cp["classes"],cp["gallery_ids"]) if gallery_path is None else load_external_gallery(gallery_path,cp["arm"])
    with torch.inference_mode():
        logits,details=model(torch.from_numpy(raw_to_l1(raw)),gallery,return_details=True)
        probabilities=logits.softmax(1)[0].numpy()
    ranked=np.argsort(-probabilities,kind="stable")
    result={"arm":cp["arm"],"variant":cp["variant"],"seed":cp["seed"],"epoch":cp["epoch"],
            "predicted_subject":classes[int(ranked[0])],"gallery_subjects":len(classes),
            "gallery_source":"checkpoint" if gallery_path is None else str(Path(gallery_path).resolve()),
            "top5":[{"subject":classes[int(i)],"probability":float(probabilities[i])} for i in ranked[:5]],
            "scope":"closed set; softmax not calibrated; gates do not constitute physical occlusion masks"}
    weights={key:value[0,int(ranked[0])].numpy() for key,value in details.items()}
    if weights:
        result["predicted_candidate_weight_mass"]=float(weights["weight"].sum())
    return result,weights


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--features",type=Path,required=True)
    parser.add_argument("--gallery",type=Path,help="Optional enrolled gallery.npz; original checkpoint is preserved")
    parser.add_argument("--output")
    parser.add_argument("--weights-output")
    args=parser.parse_args()
    torch.set_num_threads(4)
    result,weights=predict(args.checkpoint,np.load(args.features,allow_pickle=False),args.gallery)
    if args.output:
        path=output_path(args.output);path.parent.mkdir(parents=True,exist_ok=True);write_json(path,result)
    if args.weights_output:
        path=output_path(args.weights_output);path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**weights)
    print(json.dumps(result,indent=2))
