"""NumPy implementation of a one-split decision-tree stump.

It enumerates all midpoint thresholds, computes weighted Gini gain, chooses a
single root split, and exports the root at depth 0 and terminal leaves at depth 1.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from model_utils import load_labeled_csv
from model_utils import impurity,stump_candidates
from param_config import apply_config_defaults


def main()->None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input","--data",dest="input",type=Path,default=ROOT/"archive"/"training.csv")
    parser.add_argument("--target",default="Class")
    parser.add_argument("--depth",type=int,choices=(0,1),default=0,
        help="0 evaluates the root stump; terminal leaves are at depth 1")
    parser.add_argument("--output-dir",type=Path,default=ROOT/"figures"/"decision_tree_numpy")
    apply_config_defaults(parser,"decision_tree_numpy")
    args=parser.parse_args()
    try:
        _,X,y,names=load_labeled_csv(args.input,args.target)
        if not np.isin(y,[0,1]).all():raise ValueError("stump target must contain only binary labels 0 and 1")
        parent=impurity(y,"gini");candidates=stump_candidates(X,y.astype(np.int8),"gini")
        if not candidates:raise ValueError("no feature has a feasible split between distinct values")
        best=max(candidates,key=lambda c:(c["gain"],-c["feature"],-c["threshold"]))
        feature=int(best["feature"]);threshold=float(best["threshold"])
        left=X[:,feature]<=threshold;right=~left
        if not left.any() or not right.any():raise ValueError("selected stump unexpectedly has an empty child")
        leaves=[]
        for node_id,mask,side in ((1,left,"left"),(2,right,"right")):
            labels=y[mask];counts=np.bincount(labels.astype(int),minlength=2)
            leaves.append({"node_id":node_id,"depth":1,"is_leaf":True,"side":side,
                "rows":int(mask.sum()),"class_counts":{"0":int(counts[0]),"1":int(counts[1])},
                "prediction":int(counts[1]>counts[0]),"gini":impurity(labels,"gini")})
        weighted=(left.mean()*impurity(y[left],"gini")+right.mean()*impurity(y[right],"gini"))
        payload={"model":"NumPy decision-tree stump","input":str(args.input.resolve()),
            "matrix_shape":[int(X.shape[0]),int(X.shape[1])],"feature_names":names,
            "criterion":"gini","parent_gini":parent,"selected_split":{"feature_index":feature,
                "feature_name":names[feature],"threshold":threshold,"weighted_child_gini":weighted,
                "gini_gain":parent-weighted,"depth":0,"is_leaf":False},
            "nodes":[{"node_id":0,"depth":0,"is_leaf":False,"feature_index":feature,
                "feature_name":names[feature],"threshold":threshold,"gini":parent},*leaves],
            "candidate_count":len(candidates),"candidates":candidates}
        args.output_dir.mkdir(parents=True,exist_ok=True)
        path=args.output_dir/"decision_tree_numpy.json";path.write_text(json.dumps(payload,indent=2),encoding="utf-8")
        print(f"NumPy stump: matrix={X.shape[0]}x{X.shape[1]}, split={names[feature]} <= {threshold:.8g}, Gini gain={parent-weighted:.8g}")
        print(f"Tree output: {path}")
    except (OSError,ValueError) as exc:parser.error(str(exc))

if __name__=="__main__":main()
