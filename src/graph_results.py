"""Build model comparison graphs and their source tables under figures/.

Consumes held-out scores produced by the separate KNN, tree, forest, and
boosting scripts. Every graph is saved as a PDF and a same-stem CSV of plotted
values in the configured figure directory (default: figures/).
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score,precision_recall_curve,roc_auc_score
from param_config import apply_config_defaults

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_SCORES={
    "KNN":ROOT/"figures"/"knn"/"knn_predictions.csv",
    "KNN NumPy":ROOT/"figures"/"knn_numpy"/"knn_predictions.csv",
    "Decision Tree":ROOT/"figures"/"decision_tree"/"decision_tree_predictions.csv",
    "Random Forest":ROOT/"figures"/"random_forest"/"random_forest_scores.csv",
    "Gradient Boosted Tree":ROOT/"figures"/"gradient_boosted_tree"/"test_scores.csv",
}
DEFAULT_LOSS=ROOT/"figures"/"gradient_boosted_tree"/"training_log_loss.json"
FIGURES=ROOT/"figures"


def read_scores(path:Path)->tuple[np.ndarray,np.ndarray]:
    frame=pd.read_csv(path)
    target="Class" if "Class" in frame else None
    if target is None:raise ValueError(f"score CSV {path} has no Class target column")
    score_col=next((c for c in ("score","prediction_score") if c in frame),None)
    if score_col is None:raise ValueError(f"score CSV {path} has no score or prediction_score column")
    y=pd.to_numeric(frame[target],errors="raise").to_numpy(dtype=np.int8)
    scores=pd.to_numeric(frame[score_col],errors="raise").to_numpy(dtype=float)
    if not len(y) or len(y)!=len(scores) or not np.isfinite(scores).all():raise ValueError(f"invalid score data in {path}")
    return y,scores


def main()->None:
    parser=argparse.ArgumentParser(description=__doc__)
    for key,path in DEFAULT_SCORES.items():
        flag="--"+key.lower().replace(" ","-").replace("-numpy","-numpy")
        parser.add_argument(flag,dest=key.lower().replace(" ","_").replace("-","_"),type=Path,default=path)
    parser.add_argument("--boosting-loss",type=Path,default=DEFAULT_LOSS)
    parser.add_argument("--figure-dir",type=Path,default=FIGURES)
    apply_config_defaults(parser,"graph_results")
    args=parser.parse_args();figures_dir=args.figure_dir;figures_dir.mkdir(parents=True,exist_ok=True)
    score_paths={key:getattr(args,key.lower().replace(" ","_").replace("-","_")) for key in DEFAULT_SCORES}
    loaded={name:read_scores(path) for name,path in score_paths.items()}
    reference_y=next(iter(loaded.values()))[0]
    for name,(y,_) in loaded.items():
        if not np.array_equal(y,reference_y):raise ValueError(f"{name} scores are not aligned with the common testing.csv rows")
    curve_rows=[];metric_rows=[];threshold_rows=[]
    fig,ax=plt.subplots(figsize=(8,6))
    for name,(y,scores) in loaded.items():
        if len(np.unique(y))<2:raise ValueError(f"{name} test data must contain both target classes")
        precision,recall,thresholds=precision_recall_curve(y,scores)
        ap=float(average_precision_score(y,scores));auc=float(roc_auc_score(y,scores))
        ax.plot(recall,precision,label=f"{name} AP={ap:.4f}")
        for i,(r,p) in enumerate(zip(recall,precision)):
            curve_rows.append({"model":name,"recall":float(r),"precision":float(p),
                "threshold":float(thresholds[i]) if i<len(thresholds) else np.nan})
        prediction=scores>=.5;tp=int(((y==1)&prediction).sum());fp=int(((y==0)&prediction).sum())
        tn=int(((y==0)&(~prediction)).sum());fn=int(((y==1)&(~prediction)).sum())
        div=lambda n,d:float(n/d) if d else 0.0
        prec=div(tp,tp+fp);rec=div(tp,tp+fn)
        for metric,value in (("average_precision",ap),("roc_auc",auc),("precision_at_0.5",prec),
            ("recall_at_0.5",rec),("f1_at_0.5",div(2*prec*rec,prec+rec)),
            ("false_positive_rate_at_0.5",div(fp,fp+tn)),("TP",tp),("FP",fp),("TN",tn),("FN",fn)):
            metric_rows.append({"model":name,"metric":metric,"value":value})
        # Descriptive held-out sensitivity only. No threshold is selected here;
        # all model selection must use validation rows from training.csv.
        thresholds=np.unique(np.quantile(scores,np.linspace(0.0,1.0,201)))
        thresholds=np.unique(np.concatenate(([0.0,1.0],thresholds)))
        for threshold in thresholds:
            predicted=scores>=threshold
            tp_t=int(((y==1)&predicted).sum());fp_t=int(((y==0)&predicted).sum())
            tn_t=int(((y==0)&(~predicted)).sum());fn_t=int(((y==1)&(~predicted)).sum())
            precision_t=div(tp_t,tp_t+fp_t);recall_t=div(tp_t,tp_t+fn_t)
            threshold_rows.append({"model":name,"threshold":float(threshold),
                "precision":precision_t,"recall":recall_t,
                "f1":div(2*precision_t*recall_t,precision_t+recall_t),
                "false_positive_rate":div(fp_t,fp_t+tn_t),
                "TP":tp_t,"FP":fp_t,"TN":tn_t,"FN":fn_t})
    prevalence=float(np.mean(next(iter(loaded.values()))[0]))
    ax.axhline(prevalence,color="black",linestyle="--",linewidth=1,label=f"prevalence={prevalence:.4f}")
    ax.set(xlabel="Recall",ylabel="Precision",title="Held-out Precision–Recall Curves")
    ax.set_xlim(0,1);ax.set_ylim(0,1.02);ax.grid(alpha=.2);ax.legend(loc="best",fontsize=8);fig.tight_layout()
    fig.savefig(figures_dir/"precision_recall.pdf");plt.close(fig)
    pd.DataFrame(curve_rows).to_csv(figures_dir/"precision_recall.csv",index=False)

    metrics_frame=pd.DataFrame(metric_rows);ap_auc=metrics_frame[metrics_frame.metric.isin(("average_precision","roc_auc"))]
    pivot=ap_auc.pivot(index="model",columns="metric",values="value")
    ax=pivot.plot(kind="bar",figsize=(8,5),ylim=(0,1),ylabel="Score",title="Held-out Ranking Metrics")
    ax.grid(axis="y",alpha=.2);ax.legend(loc="best");ax.figure.tight_layout()
    ax.figure.savefig(figures_dir/"model_metrics.pdf");plt.close(ax.figure)
    metrics_frame.to_csv(figures_dir/"model_metrics.csv",index=False)

    threshold_frame=pd.DataFrame(threshold_rows)
    fig,(ax_f1,ax_pr)=plt.subplots(1,2,figsize=(12,5))
    for name,group in threshold_frame.groupby("model",sort=False):
        group=group.sort_values("threshold")
        ax_f1.plot(group.threshold,group.f1,label=name)
        ax_pr.plot(group.threshold,group.precision,label=f"{name} precision")
        ax_pr.plot(group.threshold,group.recall,linestyle="--",label=f"{name} recall")
    ax_f1.set(xlabel="Decision threshold",ylabel="F1",title="F1 by threshold")
    ax_pr.set(xlabel="Decision threshold",ylabel="Rate",title="Precision and recall by threshold")
    for axis in (ax_f1,ax_pr):axis.set_xlim(0,1);axis.set_ylim(0,1.02);axis.grid(alpha=.2)
    ax_f1.legend(loc="best",fontsize=7);ax_pr.legend(loc="best",fontsize=6,ncol=2)
    fig.suptitle("Held-out threshold sensitivity (descriptive; thresholds not selected on test data)")
    fig.tight_layout();fig.savefig(figures_dir/"threshold_sensitivity.pdf");plt.close(fig)
    threshold_frame.to_csv(figures_dir/"threshold_sensitivity.csv",index=False)

    loss_data=pd.read_json(args.boosting_loss)
    required={"stage","training_binary_log_loss","validation_binary_log_loss"}
    if not required.issubset(loss_data.columns):raise ValueError(f"boosting loss JSON must contain {sorted(required)}")
    fig,ax=plt.subplots(figsize=(7,5))
    ax.plot(loss_data.stage,loss_data.training_binary_log_loss,marker="o",label="training")
    ax.plot(loss_data.stage,loss_data.validation_binary_log_loss,marker="o",label="validation")
    ax.set(xlabel="Accepted boosting stage",ylabel="Binary log loss",title="Logistic Gradient Boosted Tree Loss")
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(figures_dir/"gradient_boosted_log_loss.pdf");plt.close(fig)
    loss_data.to_csv(figures_dir/"gradient_boosted_log_loss.csv",index=False)
    print(f"Graphs and plot-data CSV files written to {figures_dir.resolve()}")

if __name__=="__main__":main()
