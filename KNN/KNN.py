"""Library-backed KNN classification for labeled CSV matrices.

The feature width is inferred from the CSV schema. Each of --rounds runs
against a seeded random reference group of --group-size training rows; scores
from the groups are averaged. Weighted voting uses 1/(distance + epsilon).
"""
from __future__ import annotations
import argparse
import json
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from param_config import apply_config_defaults
from model_utils import load_labeled_csv,score_metrics,select_f1_threshold,software_versions,threshold_metrics,validation_indices


def distances(query:np.ndarray,train:np.ndarray,mode:str,p:float)->np.ndarray:
    metric={"euclidean":"euclidean","manhattan":"manhattan","minkowski":"minkowski"}[mode]
    return pairwise_distances(query,train,metric=metric,**({"p":p} if mode=="minkowski" else {}))


def predict_group(Xq:np.ndarray,Xg:np.ndarray,yg:np.ndarray,k:int,mode:str,p:float,
                  weights:str,batch_size:int=256)->np.ndarray:
    scores=np.empty(len(Xq),dtype=float);eps=np.finfo(float).eps
    for start in range(0,len(Xq),batch_size):
        block=Xq[start:start+batch_size];D=distances(block,Xg,mode,p)
        ids=np.arange(D.shape[1]);order=np.lexsort((np.broadcast_to(ids,D.shape),D),axis=1)[:,:k]
        near_d=np.take_along_axis(D,order,axis=1);near_y=yg[order]
        if weights=="uniform":scores[start:start+len(block)]=near_y.mean(axis=1)
        else:
            w=1.0/(near_d+eps);scores[start:start+len(block)]=(w*near_y).sum(axis=1)/w.sum(axis=1)
    return scores


def main()->None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"archive"/"training.csv")
    parser.add_argument("--test",type=Path,default=ROOT/"archive"/"testing.csv")
    parser.add_argument("--target",default="Class")
    parser.add_argument("-k",type=int,default=5,help="number of nearest neighbors")
    parser.add_argument("-g", "--group-size",type=int,default=1000,help="rows in each randomly generated reference group")
    parser.add_argument("-r", "--rounds",type=int,default=5,help="number of random-group runs to average")
    parser.add_argument("--mode",choices=("euclidean","manhattan","minkowski"),default="euclidean")
    parser.add_argument("--p",type=float,default=3.0,help="Minkowski order; used only with --mode minkowski")
    parser.add_argument("--k-grid",default=None,help="comma-separated K candidates selected by validation AP")
    parser.add_argument("--validation-fraction",type=float,default=.15)
    parser.add_argument("--weights",choices=("uniform","distance"),default="uniform")
    parser.add_argument("--scale",choices=("standard","none"),default="standard")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"figures"/"knn")
    apply_config_defaults(parser,"knn_library")
    args=parser.parse_args()
    if args.k<1 or args.group_size<1 or args.rounds<1:parser.error("-k, -g, and -r must be positive")
    if args.p<1 or not np.isfinite(args.p):parser.error("--p must be finite and at least 1")
    try:
        fit_started=time.perf_counter()
        fit_started=time.perf_counter()
        frame,X,y,names=load_labeled_csv(args.input,args.target)
        if not np.isin(y,[0,1]).all():raise ValueError("KNN classification labels must be binary 0/1")
        _,Xt,yt,test_names=load_labeled_csv(args.test,args.target)
        if names!=test_names:raise ValueError("training and test feature schemas differ")
        fit_ids,val_ids,split_method=validation_indices(frame,y,args.validation_fraction,args.seed)
        Xfit,Xval,yfit,yval=X[fit_ids],X[val_ids],y[fit_ids],y[val_ids]
        scaler=StandardScaler().fit(Xfit) if args.scale=="standard" else None
        Xfit=scaler.transform(Xfit) if scaler is not None else Xfit
        Xval=scaler.transform(Xval) if scaler is not None else Xval
        Xt=scaler.transform(Xt) if scaler is not None else Xt
        group_size=min(args.group_size,len(Xfit))
        k_values=sorted(set(int(k.strip()) for k in args.k_grid.split(","))) if args.k_grid else [args.k]
        if min(k_values)<1 or max(k_values)>group_size:raise ValueError(f"K candidates must be within sampled group size {group_size}")
        rng=np.random.default_rng(args.seed)
        groups=[rng.choice(len(Xfit),size=group_size,replace=False) for _ in range(args.rounds)]
        fit_seconds=time.perf_counter()-fit_started
        validation_started=time.perf_counter()
        validation_by_k={k:[] for k in k_values}
        for ids in groups:
            for k in k_values:
                validation_by_k[k].append(predict_group(Xval,Xfit[ids],yfit[ids],k,args.mode,args.p,args.weights))
        val_scores={k:np.mean(parts,axis=0) for k,parts in validation_by_k.items()}
        validation_seconds=time.perf_counter()-validation_started
        validation_ap={k:score_metrics(yval,s)["average_precision"] for k,s in val_scores.items()}
        selected_k=max(k_values,key=lambda k:(validation_ap[k],-k))
        threshold_info=select_f1_threshold(yval,val_scores[selected_k]);threshold=threshold_info["threshold"]
        validation_metrics=score_metrics(yval,val_scores[selected_k])
        validation_metrics.update(threshold_metrics(yval,val_scores[selected_k],threshold))
        inference_started=time.perf_counter()
        all_scores=[predict_group(Xt,Xfit[ids],yfit[ids],selected_k,args.mode,args.p,args.weights) for ids in groups]
        inference_seconds=time.perf_counter()-inference_started;scores=np.mean(all_scores,axis=0)
        metrics=score_metrics(yt,scores) if len(np.unique(yt))==2 else {"average_precision":None,"roc_auc":None}
        report={"model":"KNN","backend":"scikit-learn pairwise distances with deterministic NumPy voting",
            "software_versions":software_versions(),
            "input":str(args.input.resolve()),"test_input":str(args.test.resolve()) if args.test.is_file() else None,
            "matrix_shape":[int(len(frame)),int(len(names))],"feature_names":names,
            "parameters":{"requested_k":args.k,"candidate_ks":k_values,"selected_k":selected_k,
                "group_size":group_size,"rounds":args.rounds,"mode":args.mode,
                "p":args.p if args.mode=="minkowski" else None,"weights":args.weights,"scale":args.scale,"seed":args.seed},
            "weighted_voting":"distance mode uses w_i=1/(d_i+epsilon), score=sum(w_i*y_i)/sum(w_i); uniform mode uses the positive-neighbor fraction",
            "validation":{"method":split_method,"fit_rows":len(fit_ids),"validation_rows":len(val_ids),
                "candidate_average_precision":{str(k):v for k,v in validation_ap.items()},
                "metrics":validation_metrics,"threshold_selection":threshold_info},
            "test_metrics":{**metrics,**threshold_metrics(yt,scores,threshold)},"threshold_from_validation":threshold,
            "test_rows":len(yt),"training_subset_rows":len(fit_ids),"fit_seconds":fit_seconds,
            "validation_scoring_seconds":validation_seconds,
            "inference_seconds":inference_seconds,"reference_rows_per_group":group_size,
            "reference_rows_across_groups":group_size*args.rounds}
        args.output_dir.mkdir(parents=True,exist_ok=True)
        model_path=args.output_dir/"knn_model.pkl"
        with model_path.open("wb") as f:pickle.dump({"feature_names":names,"groups":[{"X":Xfit[i],"y":yfit[i]} for i in groups],
            "scaler_mean":None if scaler is None else scaler.mean_,"scaler_scale":None if scaler is None else scaler.scale_,
            "parameters":report["parameters"],"threshold":threshold},f,pickle.HIGHEST_PROTOCOL)
        report["serialized_model_bytes"]=model_path.stat().st_size
        result=pd.DataFrame({"prediction_score":scores,"prediction":(scores>=threshold).astype(int),"Class":yt})
        result.to_csv(args.output_dir/"knn_predictions.csv",index=False)
        report["model_path"]=str(model_path);report["predictions_path"]=str(args.output_dir/"knn_predictions.csv")
        (args.output_dir/"knn_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    except (OSError,ValueError) as exc:parser.error(str(exc))
    print(f"KNN: input matrix={len(frame)}x{len(names)}, test rows={len(yt)}, selected k={selected_k}, threshold={threshold:.6g}, group size={group_size}, rounds={args.rounds}")
    print(f"Test AP={metrics['average_precision']}; model={model_path}")

if __name__=="__main__":main()
