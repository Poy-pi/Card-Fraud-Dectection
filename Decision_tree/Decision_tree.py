"""Train a reusable decision tree from a labeled CSV.

The feature matrix is inferred from all numeric columns except the target,
Time, and source_row. Run with --depth to set the maximum tree depth.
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
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import mean_squared_error
from model_utils import load_labeled_csv
from model_utils import score_metrics, select_f1_threshold, software_versions, threshold_metrics, validation_indices
from param_config import apply_config_defaults


def fit_classification_tree(X:np.ndarray,y:np.ndarray,*,max_depth:int|None=None,
        criterion:str="gini",max_features=None,class_weight=None,min_samples_leaf:int=1,
        random_state:int=42)->DecisionTreeClassifier:
    """Fit a classification tree for the given feature matrix and labels."""
    return DecisionTreeClassifier(criterion=criterion,max_depth=max_depth,
        max_features=max_features,class_weight=class_weight,
        min_samples_leaf=min_samples_leaf,random_state=random_state).fit(X,y)


def fit_regression_tree(X:np.ndarray,targets:np.ndarray,*,max_depth:int=3,
                        max_features=None,random_state:int=42)->DecisionTreeRegressor:
    """Fit a residual regression tree for gradient-boosting stages."""
    return DecisionTreeRegressor(max_depth=max_depth,max_features=max_features,random_state=random_state).fit(X,targets)


def tree_node_table(estimator,feature_names:list[str])->list[dict]:
    """Return JSON-safe split/leaf records for a fitted sklearn tree."""
    tree=estimator.tree_;rows=[];depths=np.zeros(tree.node_count,dtype=np.int64)
    stack=[0]
    while stack:
        node=stack.pop()
        for child in (int(tree.children_left[node]),int(tree.children_right[node])):
            if child>=0:depths[child]=depths[node]+1;stack.append(child)
    for node_id in range(tree.node_count):
        left=int(tree.children_left[node_id]);right=int(tree.children_right[node_id]);leaf=left==right
        feature=-1 if leaf else int(tree.feature[node_id])
        values=np.asarray(tree.value[node_id][0],dtype=float)
        row={"node_id":node_id,"depth":int(depths[node_id]),
            "left_child":left,"right_child":right,"feature_index":feature,
            "feature_name":None if leaf else feature_names[feature],
            "threshold":None if leaf else float(tree.threshold[node_id]),
            "sample_count":int(tree.n_node_samples[node_id]),"impurity":float(tree.impurity[node_id]),
            "value":values.tolist(),"is_leaf":leaf}
        if leaf and hasattr(estimator,"classes_"):
            classes=list(estimator.classes_);total=values.sum()
            row["class_1_score"]=float(values[classes.index(1)]/total) if 1 in classes and total else 0.0
        elif leaf:row["regression_value"]=float(values[0])
        rows.append(row)
    return rows


def save_tree_artifact(estimator,feature_names:list[str],model_path:Path,structure_path:Path,
                       metadata:dict|None=None)->None:
    """Serialize a fitted tree and its portable node table."""
    model_path=Path(model_path);structure_path=Path(structure_path)
    model_path.parent.mkdir(parents=True,exist_ok=True);structure_path.parent.mkdir(parents=True,exist_ok=True)
    info=metadata or {}
    with model_path.open("wb") as stream:pickle.dump({"model":estimator,"feature_names":feature_names,"metadata":info},stream,pickle.HIGHEST_PROTOCOL)
    structure_path.write_text(json.dumps({"model_type":type(estimator).__name__,"feature_names":feature_names,
        "metadata":info,"nodes":tree_node_table(estimator,feature_names)},indent=2),encoding="utf-8")


def main()->None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input","--data",dest="input",type=Path,default=ROOT/"archive"/"training.csv",
                        help="labeled CSV; feature count is inferred from its columns")
    parser.add_argument("--validation",type=Path,default=None,
                        help="optional labeled validation CSV for depth comparisons; never used to fit the tree")
    parser.add_argument("--test",type=Path,default=ROOT/"archive"/"testing.csv",help="held-out labeled CSV for reporting")
    parser.add_argument("--skip-test",action="store_true",help=argparse.SUPPRESS)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"figures"/"decision_tree")
    parser.add_argument("--target",default="Class")
    parser.add_argument("--task",choices=("classification","regression"),default="classification",
                        help="regression is used by the gradient-boosted tree runner")
    parser.add_argument("--depth","--max-depth",dest="depth",type=int,default=3,
                        help="maximum depth; recommended initial value is 3")
    parser.add_argument("--select-depth",action=argparse.BooleanOptionalAction,default=False,
                        help="select a depth from validation AP, then refit on all input training rows; --no-select-depth disables it")
    parser.add_argument("--depth-candidates",default="1,2,3,4,5,8")
    parser.add_argument("--validation-fraction",type=float,default=.15)
    parser.add_argument("--criterion",choices=("gini","entropy","log_loss"),default="gini")
    parser.add_argument("--min-samples-leaf",type=int,default=1,
                        help="try 5 or 10 to reduce overfitting on larger datasets")
    parser.add_argument("--class-weight",choices=("none","balanced"),default="balanced")
    parser.add_argument("--max-features",choices=("all","sqrt","log2"),default="all",
                        help="features considered at each split; use sqrt for random forests")
    parser.add_argument("--seed",type=int,default=42)
    apply_config_defaults(parser,"decision_tree")
    args=parser.parse_args()
    if args.depth<1:parser.error("--depth must be at least 1")
    if args.min_samples_leaf<1:parser.error("--min-samples-leaf must be at least 1")
    if args.select_depth and (args.task!="classification" or args.validation is not None):
        parser.error("--select-depth requires classification and cannot be combined with --validation")
    try:
        frame,X,y,names=load_labeled_csv(args.input,args.target)
        started=time.perf_counter()
        max_features=None if args.max_features=="all" else args.max_features
        validation_metrics=None;validation_rows=0;validation_method=None
        threshold=.5;selection=None
        if args.task=="classification":
            if not np.isin(y,[0,1]).all():raise ValueError("classification target must contain only 0 and 1")
            if args.select_depth:
                fit_ids,val_ids,validation_method=validation_indices(frame,y,args.validation_fraction,args.seed)
                candidates=sorted(set(int(v.strip()) for v in args.depth_candidates.split(",")))
                if not candidates or candidates[0]<1:raise ValueError("--depth-candidates must contain positive depths")
                Xfit,yfit,Xval,yval=X[fit_ids],y[fit_ids],X[val_ids],y[val_ids]
                candidate_scores={};candidate_models={}
                for depth in candidates:
                    candidate=fit_classification_tree(Xfit,yfit,max_depth=depth,criterion=args.criterion,
                        min_samples_leaf=args.min_samples_leaf,max_features=max_features,
                        class_weight=None if args.class_weight=="none" else args.class_weight,
                        random_state=args.seed)
                    score=candidate.predict_proba(Xval)[:,list(candidate.classes_).index(1)] if 1 in candidate.classes_ else np.zeros(len(yval))
                    candidate_models[depth]=candidate;candidate_scores[depth]=score_metrics(yval,score)["average_precision"]
                selected_depth=max(candidates,key=lambda d:(candidate_scores[d],-d))
                validation_prediction=candidate_scores and candidate_models[selected_depth].predict_proba(Xval)
                validation_scores=validation_prediction[:,list(candidate_models[selected_depth].classes_).index(1)]
                threshold_info=select_f1_threshold(yval,validation_scores);threshold=threshold_info["threshold"]
                validation_metrics=score_metrics(yval,validation_scores)
                validation_metrics.update(threshold_metrics(yval,validation_scores,threshold))
                validation_rows=len(yval)
                selection={"criterion":"validation average precision","candidate_average_precision":
                    {str(d):candidate_scores[d] for d in candidates},"selected_depth":selected_depth,
                    "threshold_selection":threshold_info}
                args.depth=selected_depth
                model=fit_classification_tree(X,y,max_depth=args.depth,criterion=args.criterion,
                    min_samples_leaf=args.min_samples_leaf,max_features=max_features,
                    class_weight=None if args.class_weight=="none" else args.class_weight,
                    random_state=args.seed)
                del candidate_models
            else:
                model=fit_classification_tree(X,y,max_depth=args.depth,criterion=args.criterion,
                    min_samples_leaf=args.min_samples_leaf,
                    max_features=max_features,class_weight=None if args.class_weight=="none" else args.class_weight,
                    random_state=args.seed)
        else:model=fit_regression_tree(X,y,max_depth=args.depth,max_features=max_features,random_state=args.seed)
        fit_seconds=time.perf_counter()-started
        if args.validation is not None:
            _,Xv,yv,validation_names=load_labeled_csv(args.validation,args.target)
            if names!=validation_names:raise ValueError("training and validation feature schemas differ")
            validation_rows=len(yv);validation_prediction=model.predict(Xv)
            if args.task=="regression":validation_metrics={"mean_squared_error":float(mean_squared_error(yv,validation_prediction))}
            else:
                validation_scores=model.predict_proba(Xv)[:,list(model.classes_).index(1)] if 1 in model.classes_ else np.zeros(len(yv))
                threshold_info=select_f1_threshold(yv,validation_scores);threshold=threshold_info["threshold"]
                validation_metrics={**(score_metrics(yv,validation_scores) if len(np.unique(yv))==2 else {}),
                    **threshold_metrics(yv,validation_scores,threshold)}
                validation_rows=len(yv);validation_method="explicit validation CSV"
                selection={"threshold_selection":threshold_info}
        test_metrics=None;inference_seconds=None;test_rows=0;scores=None
        if not args.skip_test:
            _,Xt,yt,test_names=load_labeled_csv(args.test,args.target)
            if names!=test_names:raise ValueError("training and test feature schemas differ")
            started=time.perf_counter();prediction=model.predict(Xt);inference_seconds=time.perf_counter()-started;test_rows=len(yt)
            if args.task=="regression":
                test_metrics={"mean_squared_error":float(mean_squared_error(yt,prediction))};scores=prediction
            else:
                scores=model.predict_proba(Xt)[:,list(model.classes_).index(1)] if 1 in model.classes_ else np.zeros(len(yt))
                test_metrics={**(score_metrics(yt,scores) if len(np.unique(yt))==2 else {}),
                    **threshold_metrics(yt,scores,threshold)}
        metadata={"task":args.task,"target":args.target,"depth":args.depth,"criterion":args.criterion,
            "class_weight":args.class_weight if args.task=="classification" else None,
            "max_features":args.max_features,
            "min_samples_leaf":args.min_samples_leaf,"seed":args.seed,"training_rows":len(y),
            "validation_rows":validation_rows,
            "validation_method":validation_method,"selected_threshold":threshold,
            "test_rows":test_rows,"input_matrix_shape":[int(X.shape[0]),int(X.shape[1])],"feature_names":names}
        args.output_dir.mkdir(parents=True,exist_ok=True)
        model_path=args.output_dir/"decision_tree.pkl";structure_path=args.output_dir/"decision_tree_structure.json"
        save_tree_artifact(model,names,model_path,structure_path,metadata)
        report={"model":type(model).__name__,"parameters":metadata,
            "software_versions":software_versions(),
            "validation_metrics":validation_metrics,"selection":selection,"test_metrics":test_metrics,
            "fit_seconds":fit_seconds,"test_inference_seconds":inference_seconds,
            "serialized_model_bytes":model_path.stat().st_size,"input":str(args.input.resolve()),
            "model_path":str(model_path),"tree_structure_path":str(structure_path)}
        (args.output_dir/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        if scores is not None:
            pd.DataFrame({"score":scores,"prediction":(scores>=threshold).astype(int),args.target:yt}).to_csv(
                args.output_dir/"decision_tree_predictions.csv",index=False)
    except (OSError,ValueError) as exc:parser.error(str(exc))
    print(f"Decision tree: matrix={X.shape[0]}x{X.shape[1]}, depth={args.depth}, task={args.task}")
    print(f"Model: {model_path}\nTree structure: {structure_path}")

if __name__=="__main__":main()
