"""Fit a validation-selected Random Forest using the reusable base tree script.

Bootstrap samples come only from a fitting partition of training.csv. The
runner selects a tree-count prefix and decision threshold on validation rows,
then evaluates the selected forest on testing.csv.
"""
from __future__ import annotations
import argparse
import json
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from model_utils import load_labeled_csv,score_metrics,select_f1_threshold,software_versions,threshold_metrics,validation_indices
from param_config import apply_config_defaults


def fraud_probability(model,X:np.ndarray)->np.ndarray:
    """Return the fitted tree's probability for the positive class."""
    return model.predict_proba(X)[:,list(model.classes_).index(1)] if 1 in model.classes_ else np.zeros(len(X))


def main()->None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"archive"/"training.csv")
    parser.add_argument("--test",type=Path,default=ROOT/"archive"/"testing.csv")
    parser.add_argument("--target",default="Class")
    parser.add_argument("-n",type=int,default=1000,help="bootstrap rows sampled for each tree")
    parser.add_argument("-d",type=int,default=3,help="maximum depth per tree")
    parser.add_argument("-t","--trees",type=int,default=50,help="maximum candidate tree count")
    parser.add_argument("--tree-candidates",default="10,25,50",help="tree-count prefixes compared by validation AP")
    parser.add_argument("--validation-fraction",type=float,default=.15)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--current",type=Path,default=ROOT/"figures"/"random_forest"/"current.csv",
                        help="temporary training CSV passed to the base tree script")
    parser.add_argument("--forest-dir",type=Path,default=ROOT/"figures"/"random_forest")
    apply_config_defaults(parser,"random_forest")
    args=parser.parse_args()
    if min(args.n,args.d,args.trees)<1:parser.error("-n, -d, and -t must be positive")
    try:
        frame,X,y,names=load_labeled_csv(args.input,args.target)
        if not np.isin(y,[0,1]).all():raise ValueError("Random Forest labels must be binary 0/1")
        _,Xt,yt,test_names=load_labeled_csv(args.test,args.target)
        if names!=test_names:raise ValueError("training and test feature schemas differ")
        fit_ids,val_ids,split_method=validation_indices(frame,y,args.validation_fraction,args.seed)
        fit_frame=frame.iloc[fit_ids].reset_index(drop=True);Xval=X[val_ids];yval=y[val_ids]
        counts=sorted(set(int(v.strip()) for v in args.tree_candidates.split(",") if v.strip()))
        counts=[v for v in counts if v<=args.trees]
        if args.trees not in counts:counts.append(args.trees)
        if not counts or min(counts)<1:raise ValueError("--tree-candidates must contain positive counts")
        args.current.parent.mkdir(parents=True,exist_ok=True);args.forest_dir.mkdir(parents=True,exist_ok=True)
        selection_dir=args.forest_dir/".selection"
        shutil.rmtree(selection_dir,ignore_errors=True);selection_dir.mkdir(parents=True)
        for old_tree_dir in args.forest_dir.glob("tree_*"):
            if old_tree_dir.is_dir():shutil.rmtree(old_tree_dir)
        tree_script=ROOT/"Decision_tree"/"Decision_tree.py"
        rng=np.random.default_rng(args.seed);models=[];candidate_details=[]
        fit_started=time.perf_counter()
        for tree_id in range(max(counts)):
            ids=rng.integers(0,len(fit_frame),size=args.n)
            fit_frame.iloc[ids].to_csv(args.current,index=False)
            candidate_dir=selection_dir/f"tree_{tree_id+1:03d}"
            command=[sys.executable,str(tree_script),"--input",str(args.current),"--test",str(args.test),"--skip-test","--no-select-depth",
                "--target",args.target,"--depth",str(args.d),"--max-features","sqrt",
                "--output-dir",str(candidate_dir),"--seed",str(args.seed+tree_id)]
            subprocess.run(command,cwd=ROOT,check=True,capture_output=True,text=True)
            with (candidate_dir/"decision_tree.pkl").open("rb") as f:bundle=pickle.load(f)
            model=bundle["model"]
            if list(bundle["feature_names"])!=names:raise ValueError("base tree returned a different feature schema")
            models.append(model)
            candidate_details.append({"tree":tree_id+1,"sample_rows":args.n,"depth":args.d,
                "artifact":str((candidate_dir/"decision_tree.pkl").resolve()),
                "structure":str((candidate_dir/"decision_tree_structure.json").resolve())})
        fit_seconds=time.perf_counter()-fit_started
        validation_started=time.perf_counter()
        prefix_sum=np.zeros(len(yval),dtype=float);candidate_ap={}
        for index,model in enumerate(models,1):
            prefix_sum+=fraud_probability(model,Xval)
            if index in counts:candidate_ap[index]=score_metrics(yval,prefix_sum/index)["average_precision"]
        selected_count=max(counts,key=lambda count:(candidate_ap[count],-count))
        selected_val_scores=np.mean([fraud_probability(m,Xval) for m in models[:selected_count]],axis=0)
        threshold_info=select_f1_threshold(yval,selected_val_scores);threshold=threshold_info["threshold"]
        validation_metrics=score_metrics(yval,selected_val_scores)
        validation_metrics.update(threshold_metrics(yval,selected_val_scores,threshold))
        validation_seconds=time.perf_counter()-validation_started
        selected_models=models[:selected_count]
        # Keep only the accepted prefix in the final forest directory.
        tree_details=[]
        for i in range(selected_count):
            final_dir=args.forest_dir/f"tree_{i+1:03d}"
            shutil.rmtree(final_dir,ignore_errors=True)
            src=selection_dir/f"tree_{i+1:03d}"
            src.rename(final_dir)
            (final_dir/"report.json").unlink(missing_ok=True)
            tree_details.append({"tree":i+1,"sample_rows":args.n,"depth":args.d,
                "artifact":str((final_dir/"decision_tree.pkl").resolve()),
                "structure":str((final_dir/"decision_tree_structure.json").resolve())})
        shutil.rmtree(selection_dir,ignore_errors=True)
        inference_started=time.perf_counter()
        per_tree=[];scores=[]
        for model in selected_models:
            values=fraud_probability(model,Xt);scores.append(values)
            per_tree.append(score_metrics(yt,values) if len(np.unique(yt))==2 else {})
        ensemble=np.mean(scores,axis=0)
        test_inference_seconds=time.perf_counter()-inference_started
        metrics=score_metrics(yt,ensemble) if len(np.unique(yt))==2 else {"average_precision":None,"roc_auc":None}
        forest_path=args.forest_dir/"random_forest.pkl"
        with forest_path.open("wb") as f:pickle.dump({"model_type":"random_forest","trees":selected_models,
            "feature_names":names,"threshold":threshold,
            "parameters":{"trees":selected_count,"sample_rows":args.n,"depth":args.d,"seed":args.seed}},f,pickle.HIGHEST_PROTOCOL)
        report={"model":"Random Forest","input":str(args.input.resolve()),"test_input":str(args.test.resolve()),
            "software_versions":software_versions(),
            "matrix_shape":[int(len(frame)),int(len(names))],"feature_names":names,
            "validation_split":{"method":split_method,"fit_rows":len(fit_ids),"validation_rows":len(val_ids),
                "fit_fraud_rows":int(y[fit_ids].sum()),"validation_fraud_rows":int(yval.sum())},
            "parameters":{"maximum_trees":args.trees,"candidate_tree_counts":counts,"selected_trees":selected_count,
                "sample_rows_per_tree":args.n,"max_depth":args.d,"sampling":"bootstrap with replacement",
                "max_features":"sqrt","seed":args.seed},
            "validation_selection":{"metric":"average precision","candidate_average_precision":
                {str(k):v for k,v in candidate_ap.items()},"threshold_selection":threshold_info,
                "metrics":validation_metrics,"threshold":threshold},
            "individual_tree_test_metrics":per_tree,"ensemble_test_metrics":{**metrics,**threshold_metrics(yt,ensemble,threshold)},
            "fit_seconds":fit_seconds,"validation_scoring_seconds":validation_seconds,
            "test_inference_seconds":test_inference_seconds,"serialized_model_bytes":forest_path.stat().st_size,
            "training_subset_rows":len(fit_ids),"test_rows":len(yt),
            "current_csv":str(args.current.resolve()),"trees":tree_details,"forest_model":str(forest_path)}
        (args.forest_dir/"random_forest_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        pd.DataFrame({"score":ensemble,"prediction":(ensemble>=threshold).astype(int),args.target:yt}).to_csv(
            args.forest_dir/"random_forest_scores.csv",index=False)
    except (OSError,ValueError,subprocess.CalledProcessError,pickle.PickleError) as exc:
        detail=exc.stderr if isinstance(exc,subprocess.CalledProcessError) else str(exc)
        parser.error(str(detail))
    print(f"Random forest: {selected_count} selected trees of at most {args.trees}; sample={args.n}, depth={args.d}, matrix={len(frame)}x{len(names)}")
    print(f"Validation selected AP={candidate_ap[selected_count]:.6g}, threshold={threshold:.6g}; test AP={metrics['average_precision']}; saved under {args.forest_dir}")

if __name__=="__main__":main()
