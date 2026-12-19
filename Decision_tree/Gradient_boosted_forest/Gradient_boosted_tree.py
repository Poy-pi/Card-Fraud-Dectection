"""Logistic Gradient Boosted Trees fitted through the reusable tree CLI.

A depth-zero leaf initializes the log-odds from training prevalence. Each stage
fits a regression tree to the negative binary-log-loss gradient y-p, updates
logits by the learning rate, and tracks train/validation binary log loss.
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
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from model_utils import load_labeled_csv,score_metrics,software_versions,threshold_metrics
from param_config import apply_config_defaults


def sigmoid(logits:np.ndarray)->np.ndarray:
    """Convert raw logits to numerically stable fraud probabilities."""
    z=np.asarray(logits,dtype=float)
    return np.exp(-np.logaddexp(0.0,-z))


def binary_log_loss(y:np.ndarray,logits:np.ndarray)->float:
    """Mean Bernoulli negative log likelihood, computed stably from logits."""
    y=np.asarray(y,dtype=float);logits=np.asarray(logits,dtype=float)
    return float(np.mean(np.logaddexp(0.0,logits)-y*logits))


def ensemble_logits(initial_logit:float,learning_rate:float,trees:list,X:np.ndarray)->np.ndarray:
    """Apply saved trees in sequence and return raw classification logits."""
    values=np.full(len(X),initial_logit,dtype=float)
    for tree in trees:values+=learning_rate*tree.predict(X)
    return values


def predict_probability(bundle:dict,X:np.ndarray)->np.ndarray:
    """Predict class-1 probabilities from a saved gradient forest bundle."""
    logits=ensemble_logits(bundle["initial_logit"],bundle["learning_rate"],bundle["trees"],X)
    return sigmoid(logits)


def split_training_validation(frame:pd.DataFrame,X:np.ndarray,y:np.ndarray,fraction:float,seed:int):
    """Carve validation rows only from training.csv; preserve chronology when Time exists."""
    n=len(y)
    if not 0<fraction<.5:raise ValueError("--validation-fraction must be in (0, 0.5)")
    if "Time" in frame:
        times=pd.to_numeric(frame["Time"],errors="raise").to_numpy(dtype=float)
        if not np.isfinite(times).all():raise ValueError("Time values must be finite")
        order=np.argsort(times,kind="stable");boundary=int((1-fraction)*n)
        while 0<boundary<n and times[order[boundary]]==times[order[boundary-1]]:boundary+=1
        fit_ids=order[:boundary];validation_ids=order[boundary:]
        method="chronological tail of training.csv; tied timestamps stay together"
    else:
        fit_ids,validation_ids=train_test_split(np.arange(n),test_size=fraction,
            random_state=seed,stratify=y)
        fit_ids=np.sort(fit_ids);validation_ids=np.sort(validation_ids)
        method="seeded stratified split of training.csv"
    if len(fit_ids)<2 or not len(validation_ids):raise ValueError("training/validation split has an empty partition")
    if len(np.unique(y[fit_ids]))<2 or len(np.unique(y[validation_ids]))<2:
        raise ValueError("both fit and validation partitions must contain both classes")
    return X[fit_ids],y[fit_ids],X[validation_ids],y[validation_ids],fit_ids,validation_ids,method


def validation_f1_threshold(y:np.ndarray,probability:np.ndarray)->dict:
    """Choose an F1 threshold using validation scores only; ties prefer larger cutoffs."""
    precision,recall,thresholds=precision_recall_curve(y,probability)
    if not len(thresholds):return {"threshold":.5,"selection":"no candidate thresholds; use 0.5"}
    f1=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-15)
    best=np.flatnonzero(f1==f1.max())[-1]
    return {"threshold":float(thresholds[best]),"validation_f1":float(f1[best]),
            "selection":"maximum validation F1; ties choose the higher threshold"}


def main()->None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"archive"/"training.csv")
    parser.add_argument("--test",type=Path,default=ROOT/"archive"/"testing.csv")
    parser.add_argument("--target",default="Class")
    parser.add_argument("-n",type=int,default=50,help="maximum number of boosting stages")
    parser.add_argument("-d",type=int,default=2,help="maximum depth of each residual tree")
    parser.add_argument("--rate",type=float,default=.1,help="positive learning-rate multiplier")
    parser.add_argument("--validation-fraction",type=float,default=.15,
                        help="fraction carved from training.csv for stage/threshold selection")
    parser.add_argument("--patience",type=int,default=5,
                        help="validation log-loss rounds without improvement before stopping")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--gradient-data",type=Path,default=ROOT/"figures"/"gradient_boosting"/"training_data_gradient.csv")
    parser.add_argument("--forest-dir",type=Path,default=ROOT/"figures"/"gradient_boosted_tree")
    apply_config_defaults(parser,"gradient_boosted_tree")
    args=parser.parse_args()
    if args.n<1 or args.d<1 or args.patience<1:parser.error("-n, -d, and --patience must be positive")
    if not np.isfinite(args.rate) or not 0<args.rate<=1:parser.error("--rate must be in (0,1]")
    try:
        frame,X,y,names=load_labeled_csv(args.input,args.target)
        _,Xtest,ytest,test_names=load_labeled_csv(args.test,args.target)
        if names!=test_names:raise ValueError("training and testing feature schemas differ")
        if not np.isin(y,[0,1]).all() or not np.isin(ytest,[0,1]).all():raise ValueError("logistic boosting expects binary 0/1 labels")
        Xfit,yfit,Xval,yval,fit_ids,val_ids,split_method=split_training_validation(
            frame,X,y,args.validation_fraction,args.seed)
        prevalence=float(np.mean(yfit));eps=np.finfo(float).eps
        initial_logit=float(np.log(np.clip(prevalence,eps,1-eps)/(1-np.clip(prevalence,eps,1-eps))))
        fit_logits=np.full(len(yfit),initial_logit);val_logits=np.full(len(yval),initial_logit)
        training_loss=[binary_log_loss(yfit,fit_logits)];validation_loss=[binary_log_loss(yval,val_logits)]
        initial_path=args.forest_dir/"initial_leaf.json"
        args.gradient_data.parent.mkdir(parents=True,exist_ok=True);args.forest_dir.mkdir(parents=True,exist_ok=True)
        initial_path.write_text(json.dumps({"depth":0,"initial_logit":initial_logit,
            "initial_probability":prevalence,"training_log_loss":training_loss[0],
            "validation_log_loss":validation_loss[0]},indent=2),encoding="utf-8")
        tree_script=ROOT/"Decision_tree"/"Decision_tree.py";started=time.perf_counter()
        models=[];tree_details=[];best_stage=0;best_val_loss=validation_loss[0];rounds_without_validation_improvement=0
        stop_reason="maximum stage count reached"
        for stage in range(args.n):
            probability=sigmoid(fit_logits)
            residual=yfit-probability # negative gradient of Bernoulli log loss w.r.t. logits
            gradient_frame=frame.iloc[fit_ids].copy();gradient_frame[args.target]=residual
            gradient_frame.to_csv(args.gradient_data,index=False)
            candidate_dir=args.forest_dir/".candidate_tree"
            command=[sys.executable,str(tree_script),"--input",str(args.gradient_data),"--test",str(args.test),"--skip-test",
                "--target",args.target,"--task","regression","--depth",str(args.d),"--class-weight","none",
                "--output-dir",str(candidate_dir),"--seed",str(args.seed+stage)]
            subprocess.run(command,cwd=ROOT,check=True,capture_output=True,text=True)
            with (candidate_dir/"decision_tree.pkl").open("rb") as f:tree=pickle.load(f)["model"]
            candidate_fit_logits=fit_logits+args.rate*tree.predict(Xfit)
            candidate_val_logits=val_logits+args.rate*tree.predict(Xval)
            fit_loss=binary_log_loss(yfit,candidate_fit_logits)
            val_loss=binary_log_loss(yval,candidate_val_logits)
            train_tol=1e-12*max(1.0,training_loss[-1])
            if training_loss[-1]-fit_loss<=train_tol:
                stop_reason=f"training binary log loss did not improve at candidate stage {stage+1}"
                shutil.rmtree(candidate_dir,ignore_errors=True)
                break
            tree_dir=args.forest_dir/f"tree_{stage+1:03d}"
            if tree_dir.exists():shutil.rmtree(tree_dir)
            candidate_dir.rename(tree_dir)
            models.append(tree);fit_logits=candidate_fit_logits;val_logits=candidate_val_logits
            training_loss.append(fit_loss);validation_loss.append(val_loss)
            val_tol=1e-12*max(1.0,best_val_loss)
            if best_val_loss-val_loss>val_tol:
                best_val_loss=val_loss;best_stage=len(models);rounds_without_validation_improvement=0
            else:
                rounds_without_validation_improvement+=1
            tree_details.append({"stage":len(models),"depth":args.d,"learning_rate":args.rate,
                "training_binary_log_loss":fit_loss,"validation_binary_log_loss":val_loss,
                "artifact":str((tree_dir/"decision_tree.pkl").resolve()),
                "structure":str((tree_dir/"decision_tree_structure.json").resolve())})
            if rounds_without_validation_improvement>=args.patience:
                stop_reason=f"validation binary log loss did not improve for {args.patience} stages"
                break
        fit_seconds=time.perf_counter()-started
        selected_trees=models[:best_stage]
        selected_val_logits=ensemble_logits(initial_logit,args.rate,selected_trees,Xval)
        validation_probability=sigmoid(selected_val_logits)
        threshold_info=validation_f1_threshold(yval,validation_probability)
        threshold=threshold_info["threshold"]
        inference_started=time.perf_counter()
        test_logits=ensemble_logits(initial_logit,args.rate,selected_trees,Xtest)
        test_probability=sigmoid(test_logits)
        test_inference_seconds=time.perf_counter()-inference_started
        validation_metrics=score_metrics(yval,validation_probability)
        validation_metrics.update(threshold_metrics(yval,validation_probability,threshold))
        test_metrics=score_metrics(ytest,test_probability)
        test_metrics.update(threshold_metrics(ytest,test_probability,threshold))
        test_metrics["binary_log_loss"]=binary_log_loss(ytest,test_logits)
        report={"model":"Logistic Gradient Boosted Trees","input":str(args.input.resolve()),
            "software_versions":software_versions(),
            "test_input":str(args.test.resolve()),"matrix_shape":[int(len(frame)),int(len(names))],
            "feature_names":names,"validation_split":{"method":split_method,"fit_rows":len(yfit),
                "validation_rows":len(yval),"fit_fraud_rows":int(yfit.sum()),"validation_fraud_rows":int(yval.sum())},
            "initial_leaf":{"depth":0,"initial_logit":initial_logit,"initial_probability":prevalence},
            "parameters":{"max_stages":args.n,"accepted_stages":len(models),"selected_stages":best_stage,
                "depth":args.d,"learning_rate":args.rate,"patience":args.patience,"seed":args.seed},
            "math":{"loss":"Bernoulli binary cross-entropy","probability":"sigmoid(logit)",
                "stage_target":"negative gradient y - p","logit_update":"F <- F + learning_rate * regression_tree(x)"},
            "early_stopping":{"primary_metric":"validation binary log loss",
                "validation_rule":f"stop after {args.patience} accepted stages without validation-loss improvement; use the best validation-loss prefix",
                "training_guard":"discard candidate and stop if training binary log loss fails to improve beyond 1e-12 relative tolerance",
                "reason":stop_reason,"best_validation_binary_log_loss":best_val_loss,
                "training_binary_log_loss_by_stage":training_loss,
                "validation_binary_log_loss_by_stage":validation_loss},
            "validation":{"metrics":validation_metrics,"threshold_selection":threshold_info},
            "test":{"metrics":test_metrics,"threshold_from_validation":threshold},
            "fit_seconds":fit_seconds,"test_inference_seconds":test_inference_seconds,
            "test_rows":len(ytest),"training_subset_rows":len(yfit),
            "gradient_training_csv":str(args.gradient_data.resolve()),"initial_leaf_path":str(initial_path.resolve()),
            "trees":tree_details}
        forest_path=args.forest_dir/"gradient_boosted_forest.pkl"
        bundle={"model_type":"logistic_gradient_boosted_trees","initial_logit":initial_logit,
            "learning_rate":args.rate,"trees":selected_trees,"feature_names":names,
            "selected_stages":best_stage,"threshold":threshold}
        with forest_path.open("wb") as f:pickle.dump(bundle,f,pickle.HIGHEST_PROTOCOL)
        report["serialized_model_bytes"]=forest_path.stat().st_size
        history={"stage":list(range(len(training_loss))),"training_binary_log_loss":training_loss,
            "validation_binary_log_loss":validation_loss,"selected_stages":best_stage,"stopping_reason":stop_reason}
        (args.forest_dir/"training_log_loss.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
        (args.forest_dir/"gradient_boosted_forest_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        pd.DataFrame({"score":test_probability,"prediction":(test_probability>=threshold).astype(int),"Class":ytest}).to_csv(
            args.forest_dir/"test_scores.csv",index=False)
    except (OSError,ValueError,subprocess.CalledProcessError,pickle.PickleError) as exc:
        detail=exc.stderr if isinstance(exc,subprocess.CalledProcessError) else str(exc)
        parser.error(str(detail))
    print(f"Logistic gradient forest: {best_stage} selected stages of at most {args.n}; depth={args.d}, rate={args.rate}")
    print(f"Stopped on {stop_reason}; validation binary log loss; saved under {args.forest_dir}")

if __name__=="__main__":main()
