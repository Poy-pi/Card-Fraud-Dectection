"""NumPy KNN with the same CSV interface and sampling behavior as KNN.py."""
from __future__ import annotations
import argparse
import json
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from model_utils import load_labeled_csv
from model_utils import knn_scores
from model_utils import score_metrics,select_f1_threshold,software_versions,threshold_metrics,validation_indices
from param_config import apply_config_defaults


def main()->None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"archive"/"training.csv")
    parser.add_argument("--test",type=Path,default=ROOT/"archive"/"testing.csv")
    parser.add_argument("--target",default="Class")
    parser.add_argument("-k",type=int,default=5,help="number of nearest neighbors")
    parser.add_argument("-g","--group-size",type=int,default=1000,help="rows in each randomly generated reference group")
    parser.add_argument("-r","--rounds",type=int,default=5,help="number of random-group runs to average")
    parser.add_argument("--mode",choices=("euclidean","manhattan","minkowski"),default="euclidean")
    parser.add_argument("--p",type=float,default=3.0,help="Minkowski order; used only with --mode minkowski")
    parser.add_argument("--k-grid",default=None,help="comma-separated K candidates selected by validation AP")
    parser.add_argument("--validation-fraction",type=float,default=.15)
    parser.add_argument("--weights",choices=("uniform","distance"),default="uniform")
    parser.add_argument("--scale",choices=("standard","none"),default="standard")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"figures"/"knn_numpy")
    apply_config_defaults(parser,"knn_numpy")
    args=parser.parse_args()
    if args.k<1 or args.group_size<1 or args.rounds<1:parser.error("-k, -g, and -r must be positive")
    if args.p<1 or not np.isfinite(args.p):parser.error("--p must be finite and at least 1")
    try:
        fit_started=time.perf_counter()
        frame,X,y,names=load_labeled_csv(args.input,args.target)
        if not np.isin(y,[0,1]).all():raise ValueError("KNN classification labels must be binary 0/1")
        _,Xt,yt,test_names=load_labeled_csv(args.test,args.target)
        if names!=test_names:raise ValueError("training and test feature schemas differ")
        fit_ids,val_ids,split_method=validation_indices(frame,y,args.validation_fraction,args.seed)
        Xfit,Xval,yfit,yval=X[fit_ids],X[val_ids],y[fit_ids],y[val_ids]
        if args.scale=="standard":
            mean=Xfit.mean(axis=0);scale=Xfit.std(axis=0);scale=np.where(scale>0,scale,1.0)
            Xfit=(Xfit-mean)/scale;Xval=(Xval-mean)/scale;Xt=(Xt-mean)/scale
        else:mean=None;scale=None
        group_size=min(args.group_size,len(Xfit))
        k_values=sorted(set(int(k.strip()) for k in args.k_grid.split(","))) if args.k_grid else [args.k]
        if min(k_values)<1 or max(k_values)>group_size:raise ValueError(f"K candidates must be within sampled group size {group_size}")
        p={"euclidean":2.0,"manhattan":1.0,"minkowski":args.p}[args.mode]
        rng=np.random.default_rng(args.seed)
        groups=[rng.choice(len(Xfit),size=group_size,replace=False) for _ in range(args.rounds)]
        fit_seconds=time.perf_counter()-fit_started
        validation_started=time.perf_counter();validation_by_k={k:[] for k in k_values}
        for ids in groups:
            scores_by_k=knn_scores(Xfit[ids],yfit[ids].astype(np.int8),Xval,tuple(k_values),p=p,
                weights=args.weights,epsilon=np.finfo(float).eps,batch_size=32)
            for k in k_values:validation_by_k[k].append(scores_by_k[k])
        val_scores={k:np.mean(parts,axis=0) for k,parts in validation_by_k.items()}
        validation_seconds=time.perf_counter()-validation_started
        validation_ap={k:score_metrics(yval,s)["average_precision"] for k,s in val_scores.items()}
        selected_k=max(k_values,key=lambda k:(validation_ap[k],-k))
        threshold_info=select_f1_threshold(yval,val_scores[selected_k]);threshold=threshold_info["threshold"]
        validation_metrics=score_metrics(yval,val_scores[selected_k])
        validation_metrics.update(threshold_metrics(yval,val_scores[selected_k],threshold))
        inference_started=time.perf_counter();all_scores=[]
        for ids in groups:
            scores=knn_scores(Xfit[ids],yfit[ids].astype(np.int8),Xt,(selected_k,),p=p,weights=args.weights,
                epsilon=np.finfo(float).eps,batch_size=32)[selected_k]
            all_scores.append(scores)
        inference_seconds=time.perf_counter()-inference_started;scores=np.mean(all_scores,axis=0)
        metrics=score_metrics(yt,scores) if len(np.unique(yt))==2 else {"average_precision":None,"roc_auc":None}
        report={"model":"NumPy KNN","backend":"model_utils.knn_scores and NumPy Minkowski distance",
            "software_versions":software_versions(),
            "input":str(args.input.resolve()),"matrix_shape":[int(len(X)),int(len(names))],"feature_names":names,
            "parameters":{"requested_k":args.k,"candidate_ks":k_values,"selected_k":selected_k,
                "group_size":group_size,"rounds":args.rounds,"mode":args.mode,"p":p,
                "weights":args.weights,"scale":args.scale,"seed":args.seed},
            "weighted_voting":"distance mode uses w_i=1/(d_i+epsilon), score=sum(w_i*y_i)/sum(w_i); uniform mode uses the positive-neighbor fraction",
            "validation":{"method":split_method,"fit_rows":len(fit_ids),"validation_rows":len(val_ids),
                "candidate_average_precision":{str(k):v for k,v in validation_ap.items()},
                "metrics":validation_metrics,"threshold_selection":threshold_info},
            "test_metrics":{**metrics,**threshold_metrics(yt,scores,threshold)},"threshold_from_validation":threshold,
            "test_rows":len(yt),"training_subset_rows":len(fit_ids),"fit_seconds":fit_seconds,
            "validation_scoring_seconds":validation_seconds,"inference_seconds":inference_seconds,
            "reference_rows_per_group":group_size,"reference_rows_across_groups":group_size*args.rounds}
        args.output_dir.mkdir(parents=True,exist_ok=True)
        model_path=args.output_dir/"knn_model.pkl"
        with model_path.open("wb") as f:pickle.dump({"feature_names":names,"groups":[{"X":Xfit[i],"y":yfit[i]} for i in groups],
            "scaler_mean":mean,"scaler_scale":scale,"parameters":report["parameters"],"threshold":threshold},f,pickle.HIGHEST_PROTOCOL)
        report["serialized_model_bytes"]=model_path.stat().st_size
        predictions_path=args.output_dir/"knn_predictions.csv"
        pd.DataFrame({"prediction_score":scores,"prediction":(scores>=threshold).astype(int),"Class":yt}).to_csv(predictions_path,index=False)
        report["model_path"]=str(model_path);report["predictions_path"]=str(predictions_path)
        (args.output_dir/"knn_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    except (OSError,ValueError) as exc:parser.error(str(exc))
    print(f"NumPy KNN: input matrix={len(X)}x{len(names)}, test rows={len(yt)}, selected k={selected_k}, threshold={threshold:.6g}, group size={group_size}, rounds={args.rounds}")
    print(f"Test AP={metrics['average_precision']}; model={model_path}")

if __name__=="__main__":main()
