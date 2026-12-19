"""Shared CSV validation, NumPy model calculations, and fraud metrics.

All model entry points use this module for consistent matrix inference and
reporting. It contains utilities only; each model remains a separate script.
"""
from __future__ import annotations
from pathlib import Path
import platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split


def load_labeled_csv(path:Path,target:str="Class") -> tuple[pd.DataFrame,np.ndarray,np.ndarray,list[str]]:
    """Read a labeled CSV and infer numeric feature columns from its header."""
    frame=pd.read_csv(path)
    if frame.empty: raise ValueError(f"CSV has no rows: {path}")
    if frame.columns.duplicated().any(): raise ValueError("CSV column names must be unique")
    if target not in frame.columns: raise ValueError(f"CSV must contain target column {target!r}")
    y=pd.to_numeric(frame[target],errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(y).all(): raise ValueError("target values must be finite")
    names=[name for name in frame.columns if name not in {target,"Time","source_row"}]
    if not names: raise ValueError("CSV must contain at least one feature column")
    try: X=frame[names].apply(pd.to_numeric,errors="raise").to_numpy(dtype=np.float64)
    except (TypeError,ValueError) as exc: raise ValueError("feature columns must be numeric") from exc
    if X.ndim!=2 or not np.isfinite(X).all(): raise ValueError("feature matrix must contain finite numeric values")
    return frame,X,y,names


def impurity(y:np.ndarray,criterion:str="gini")->float:
    """Return binary Gini or base-2 entropy; empty leaves have zero impurity."""
    y=np.asarray(y)
    if not len(y): return 0.0
    counts=np.bincount(y.astype(int),minlength=2)[:2];p=counts/counts.sum()
    if criterion=="gini":return float(1-np.sum(p*p))
    if criterion=="entropy":
        p=p[p>0];return float(-np.sum(p*np.log2(p)))
    raise ValueError("criterion must be gini or entropy")


def stump_candidates(X:np.ndarray,y:np.ndarray,criterion:str="gini")->list[dict]:
    """Enumerate every feasible midpoint split and its weighted impurity gain."""
    X=np.asarray(X,dtype=float);y=np.asarray(y,dtype=np.int8);parent=impurity(y,criterion);rows=[]
    for j in range(X.shape[1]):
        values=np.unique(X[:,j])
        for threshold in (values[:-1]+values[1:])/2:
            left=X[:,j]<=threshold
            if not left.any() or left.all():continue
            child=float(left.mean()*impurity(y[left],criterion)+(~left).mean()*impurity(y[~left],criterion))
            rows.append({"feature":int(j),"threshold":float(threshold),"gain":float(parent-child)})
    return rows


def knn_scores(train_x:np.ndarray,train_y:np.ndarray,query_x:np.ndarray,k_values:tuple[int,...]=(1,3,5),
               p:float=2,weights:str="uniform",epsilon:float|None=None,batch_size:int=32)->dict[int,np.ndarray]:
    """NumPy KNN scores with stable distance-then-training-row tie resolution."""
    tx=np.asarray(train_x,dtype=float);qx=np.asarray(query_x,dtype=float);ty=np.asarray(train_y,dtype=np.int8)
    if tx.ndim!=2 or qx.ndim!=2 or tx.shape[1]!=qx.shape[1] or len(tx)!=len(ty):raise ValueError("incompatible KNN matrices")
    if not np.isfinite(tx).all() or not np.isfinite(qx).all():raise ValueError("KNN features must be finite")
    if not np.isin(ty,[0,1]).all():raise ValueError("KNN labels must be binary 0/1")
    if not k_values or min(k_values)<1 or max(k_values)>len(ty):raise ValueError("k must be within the training group size")
    if not np.isfinite(p) or p<1:raise ValueError("Minkowski p must be finite and at least 1")
    if weights not in {"uniform","distance"}:raise ValueError("weights must be uniform or distance")
    eps=np.finfo(float).eps if epsilon is None else epsilon
    if eps<=0 or not np.isfinite(eps):raise ValueError("epsilon must be positive and finite")
    out={k:np.empty(len(qx),dtype=float) for k in k_values};largest=max(k_values)
    for start in range(0,len(qx),batch_size):
        block=qx[start:start+batch_size]
        d=np.sum(np.abs(block[:,None,:]-tx[None,:,:])**p,axis=2)**(1/p)
        order=np.argsort(d,axis=1,kind="stable")[:,:largest]
        selected_d=np.take_along_axis(d,order,axis=1)
        for k in k_values:
            labels=ty[order[:,:k]]
            if weights=="uniform":score=labels.mean(axis=1)
            else:
                w=1/(selected_d[:,:k]+eps);score=(w*labels).sum(axis=1)/w.sum(axis=1)
            out[k][start:start+len(block)]=score
    return out


def score_metrics(y_true:np.ndarray,scores:np.ndarray)->dict:
    """Return AP and ROC-AUC; ROC-AUC is undefined for a one-class set."""
    y=np.asarray(y_true);s=np.asarray(scores)
    return {"average_precision":float(average_precision_score(y,s)),
            "roc_auc":float(roc_auc_score(y,s)) if len(np.unique(y))==2 else None}


def threshold_metrics(y_true:np.ndarray,scores:np.ndarray,threshold:float)->dict:
    """Fraud-positive confusion counts and standard rates at a fixed threshold."""
    y=np.asarray(y_true,dtype=int);pred=np.asarray(scores)>=threshold
    tp=int(np.sum((y==1)&pred));fp=int(np.sum((y==0)&pred));tn=int(np.sum((y==0)&(~pred)));fn=int(np.sum((y==1)&(~pred)))
    div=lambda a,b:float(a/b) if b else 0.0
    precision=div(tp,tp+fp);recall=div(tp,tp+fn)
    return {"TP":tp,"FP":fp,"TN":tn,"FN":fn,"precision":precision,"recall":recall,
            "f1":div(2*precision*recall,precision+recall),"fpr":div(fp,fp+tn),"threshold":float(threshold)}


def software_versions()->dict:
    """Versions used by experiment reports for reproducibility."""
    return {"python":platform.python_version(),"numpy":np.__version__,
            "pandas":pd.__version__,"scikit_learn":sklearn.__version__}


def validation_indices(frame:pd.DataFrame,y:np.ndarray,fraction:float=.15,seed:int=42)->tuple[np.ndarray,np.ndarray,str]:
    """Split only supplied training rows, chronologically when Time exists."""
    y=np.asarray(y);n=len(y)
    if not 0<fraction<.5:raise ValueError("validation fraction must be in (0, 0.5)")
    if "Time" in frame.columns:
        times=pd.to_numeric(frame["Time"],errors="raise").to_numpy(dtype=float)
        if not np.isfinite(times).all():raise ValueError("Time values must be finite")
        order=np.argsort(times,kind="stable");boundary=int((1-fraction)*n)
        while 0<boundary<n and times[order[boundary]]==times[order[boundary-1]]:boundary+=1
        fit_ids,validation_ids=order[:boundary],order[boundary:]
        method="chronological tail of training rows; tied timestamps kept together"
    else:
        fit_ids,validation_ids=train_test_split(np.arange(n),test_size=fraction,
            random_state=seed,stratify=y)
        fit_ids=np.sort(fit_ids);validation_ids=np.sort(validation_ids)
        method="seeded stratified split of training rows"
    if len(fit_ids)<2 or not len(validation_ids):raise ValueError("validation split has an empty partition")
    if len(np.unique(y[fit_ids]))<2 or len(np.unique(y[validation_ids]))<2:
        raise ValueError("both fit and validation partitions must contain both classes")
    return fit_ids,validation_ids,method


def select_f1_threshold(y_true:np.ndarray,scores:np.ndarray)->dict:
    """Choose the maximum-F1 threshold from validation scores; ties prefer higher thresholds."""
    y=np.asarray(y_true,dtype=int);scores=np.asarray(scores,dtype=float)
    precision,recall,thresholds=precision_recall_curve(y,scores)
    if not len(thresholds):return {"threshold":.5,"validation_f1":0.0,"selection":"no candidate; fallback 0.5"}
    f1=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-15)
    best=np.flatnonzero(f1==f1.max())[-1]
    return {"threshold":float(thresholds[best]),"validation_f1":float(f1[best]),
            "selection":"maximum validation F1; ties choose the higher threshold"}
