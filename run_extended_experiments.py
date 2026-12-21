"""Extended Section 8 experiments, without changing the original research model.

Keep this file beside the ORIGINAL run_experiments.py, dataset_analysis.py and
create_partitions.py. Use the same completed partitioned_dataset directory.
The original module implements all graph construction, models, loss and metrics.
Python 3.10+, original dependencies (numpy, pandas, scipy, matplotlib, torch>=2.1).

Full run: python run_extended_experiments.py --device cuda
Smoke: python run_extended_experiments.py --device cuda --datasets TGSIM
       --seeds 42 --epochs 2 --limit 100 --alphas 0 1 3 --output-dir extended_smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import zipfile

# Set before numpy/scipy imports, including those in the original module.
for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np
import pandas as pd
import run_experiments as base

ALPHAS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0)
REGIMES = ("low", "medium", "high", "undefined")
METRICS = ("node_rmse", "edge_rmse", "hf_rmse")
SUBSETS = ("full", "nonextreme")
ADDITIVE = ("labeled_nodes", "edges", "edge_weight", "high_modes",
            "other_positive_modes", "node_sse", "edge_sse", "hf_sse")


def traffic_score(g):
    """Weighted mean squared speed difference, in (m/s)^2.
    Uses all nodes in the original observed input graph, not future labels.
    Edge list counts each undirected edge once; no artificial self-loops.
    """
    i, j = g.edge
    w = g.w.astype(np.float64)
    v = g.v.astype(np.float64)
    W = w.sum()
    if not len(w) or not np.isfinite(W) or W <= 0:
        return np.nan
    return float(np.dot(w, (v[i] - v[j]) ** 2) / W)


def fit_regimes(train):
    scores = np.asarray([traffic_score(g) for g in train])
    finite = scores[np.isfinite(scores)]
    if not len(finite):
        raise RuntimeError("No training graph with a defined traffic score")
    return tuple(float(x) for x in np.quantile(finite, [1/3, 2/3]))


def classify(score, thresholds):
    if not np.isfinite(score):
        return "undefined"
    q1, q2 = thresholds
    if score <= q1:
        return "low"
    if score <= q2:
        return "medium"
    return "high"


def regime_indices(scores, thresholds):
    labels = np.asarray([classify(s, thresholds) for s in scores])
    return {r: np.flatnonzero(labels == r) for r in REGIMES}


def traffic_audit(dataset, graphs_by_split, thresholds):
    rows = []
    indices = {}
    for split, graphs in graphs_by_split.items():
        scores = np.asarray([traffic_score(g) for g in graphs])
        idx = regime_indices(scores, thresholds)
        indices[split] = idx
        assert sum(len(k) for k in idx.values()) == len(graphs)
        for regime, k in idx.items():
            gs = [graphs[i] for i in k]
            num_nodes = sum(len(g.v) for g in gs)
            num_labeled = sum(int(g.mask.sum()) for g in gs)
            finite = scores[k][np.isfinite(scores[k])]
            rows.append(dict(dataset=dataset, split=split, regime=regime,
                graphs=len(gs), graph_fraction=len(gs)/len(graphs),
                input_nodes=num_nodes, labeled_nodes=num_labeled,
                label_coverage=num_labeled/num_nodes if num_nodes else np.nan,
                median_graph_size=float(np.median([len(g.v) for g in gs])) if gs else np.nan,
                mean_observed_speed_mps=sum(float(g.v.astype(float).sum()) for g in gs)/num_nodes if num_nodes else np.nan,
                mean_score_mps2=float(finite.mean()) if len(finite) else np.nan,
                median_score_mps2=float(np.median(finite)) if len(finite) else np.nan,
                min_score_mps2=float(finite.min()) if len(finite) else np.nan,
                max_score_mps2=float(finite.max()) if len(finite) else np.nan))
    return rows, indices


def evaluation_support(g):
    # Equivalent to base.supports(), but reuse the eigendecomposition when
    # the full and nonextreme masks are identical.
    full = base.graph_support(g, g.mask)
    m = g.mask & (np.abs(g.y) <= base.DELTA_THRESHOLD)
    return {"full": full, "nonextreme":
            full if np.array_equal(m, g.mask) else base.graph_support(g, m)}


def checkpoint_predictions(record, graphs, args, device, out):
    name = record["model"]
    net = base.build_model("GCN" if name == "SA-GCN" else name,
                           args.hidden, args.dropout).to(device)
    net.load_state_dict(base.torch.load(out/"checkpoints"/record["checkpoint"],
                                       map_location=device, weights_only=True))
    return base.predict(net, graphs, args, device)


def evaluate_test(dataset, name, alpha, seed, pred, graphs, supports, indices):
    overall, grouped = [], []
    for subset in SUBSETS:
        common = dict(dataset=dataset, model=name, alpha=alpha, seed=seed, subset=subset)
        total = base.metric_row(pred, graphs, supports, subset)
        overall.append(dict(**common, graphs=len(graphs), **total))
        parts = []
        for regime, ids in indices.items():
            r = base.metric_row([pred[i] for i in ids], [graphs[i] for i in ids],
                                [supports[i] for i in ids], subset)
            parts.append(dict(**common, regime=regime, graphs=len(ids), **r))
        # Prove that regime-based evaluation exactly partitions the global
        # metric support and squared errors (within float summation tolerance).
        for key in ADDITIVE:
            if not np.isclose(sum(r[key] for r in parts), total[key],
                              rtol=1e-8, atol=1e-8):
                raise RuntimeError(f"Regime pooling failed: {dataset}/{name}/{seed}/{subset}/{key}")
        grouped.extend(parts)
    return overall, grouped


def summary_table(rows, keys, metrics):
    df = pd.DataFrame(rows)
    ag = df.groupby(keys, dropna=False)[list(metrics)].agg(["mean", "std", "count"]).reset_index()
    ag.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in ag.columns]
    # CV is deterministic. Undefined metrics remain NaN rather than zero.
    for metric in metrics:
        mask = (ag.model == "CV") & ag[metric+"_mean"].notna()
        ag.loc[mask, metric+"_std"] = 0.0
    return ag


def summarize_validation(rows, choices, out, datasets):
    v = summary_table(rows, ["dataset", "model", "alpha"], METRICS)
    a = pd.DataFrame(choices)
    # GCN at alpha=0 is the exactly equivalent unregularized SA-GCN.
    candidate = v[v.model.isin(["GCN", "SA-GCN"])].copy()
    a = a.merge(candidate.drop(columns="model"), on=["dataset", "alpha"],
                how="left", validate="one_to_one")
    gcn = a[a.alpha==0].set_index("dataset")
    for m in METRICS:
        denom = a.dataset.map(gcn[m+"_mean"])
        a[m+"_improvement_pct"] = np.where(denom > 0,
                            100*(denom-a[m+"_mean"])/denom, np.nan)
    a.to_csv(out/"validation_alpha_sweep.csv", index=False)

    fig, axes = base.plt.subplots(len(datasets), 3, figsize=(11, 2.8*len(datasets)), squeeze=False)
    for i, ds in enumerate(datasets):
        d = a[a.dataset==ds].sort_values("alpha").reset_index(drop=True)
        if d.empty:
            for ax in axes[i]: ax.set_visible(False)
            continue
        for ax, m, title in zip(axes[i], METRICS, ("Node RMSE", "Relative-velocity RMSE", "High-frequency RMSE")):
            xx = np.arange(len(d))
            ax.errorbar(xx, d[m+"_mean"], yerr=d[m+"_std"].fillna(0),
                        marker="o", color="#386a93", capsize=3)
            ss = d[d.selected]
            ax.scatter(ss.index, ss[m+"_mean"], marker="D", color="#258478",
                       s=45, zorder=4, label="Selected")
            if m == "node_rmse":
                threshold = d.loc[d.alpha==0, "val_node_rmse"].iloc[0]*(1+base.MAX_DEGRADATION)
                ax.axhline(threshold, color="#a45b35", ls="--", lw=1, label="5% limit")
            ax.set_xticks(xx, [f"{x:g}" for x in d.alpha])
            ax.set_xlabel(r"$\alpha$")
            ax.set_ylabel("RMSE (m/s)")
            ax.set_title(f"{ds}: {title}", fontsize=10)
            ax.grid(axis="y", alpha=.2)
            if i==0 and m=="node_rmse": ax.legend(fontsize=8, frameon=False)
    base.save_figure(fig, out, "validation_alpha_sweep")


def summarize_regimes(rows, out, datasets):
    df = pd.DataFrame(rows)
    keys = ["dataset", "regime", "subset", "model", "alpha"]
    agg = summary_table(rows, keys, (*METRICS, "node_mae"))
    counts = df.groupby(keys, dropna=False)[["graphs", "labeled_nodes", "edge_weight", "high_modes"]].first().reset_index()
    agg = agg.merge(counts, on=keys, validate="one_to_one")
    agg.to_csv(out/"traffic_regime_metrics_summary.csv", index=False)
    improvements = []
    for (ds, regime, subset), group in df.groupby(["dataset","regime","subset"]):
        gc = group[group.model=="GCN"].set_index("seed")
        sa = group[group.model=="SA-GCN"].set_index("seed").reindex(gc.index)
        row = dict(dataset=ds, regime=regime, subset=subset,
                   selected_alpha=float(sa.alpha.iloc[0]), graphs=int(gc.graphs.iloc[0]),
                   labeled_nodes=int(gc.labeled_nodes.iloc[0]), matched_seed_count=len(gc))
        for m in METRICS:
            v, w = gc[m].mean(), sa[m].mean()
            row[m+"_gcn_mean"] = v
            row[m+"_sa_gcn_mean"] = w
            row[m+"_improvement_pct"] = 100*(v-w)/v if np.isfinite(v) and v>0 else np.nan
            row[m+"_valid_pairs"] = int((gc[m].notna() & sa[m].notna()).sum())
        valid = gc[list(METRICS)].notna().all(axis=1) & sa[list(METRICS)].notna().all(axis=1)
        met = valid & (sa.node_rmse <= (1+base.MAX_DEGRADATION)*gc.node_rmse) & (sa.edge_rmse < gc.edge_rmse) & (sa.hf_rmse < gc.hf_rmse)
        row["valid_seed_count"] = int(valid.sum())
        row["matched_seeds_meeting_criterion"] = int(met.sum())
        improvements.append(row)
    pd.DataFrame(improvements).to_csv(out/"traffic_regime_improvements.csv", index=False)

    fig, axes = base.plt.subplots(len(datasets), 3, figsize=(12, 3*len(datasets)), squeeze=False)
    colors = dict(zip(base.MODELS, ["#9aa0a6","#6b778b","#386a93","#b66c2b","#258478"]))
    for i, ds in enumerate(datasets):
        d = agg[(agg.dataset==ds)&(agg.subset=="full")]
        available = [r for r in REGIMES if (d[d.regime==r].graphs>0).any()]
        for ax, m, title in zip(axes[i], METRICS, ("Node RMSE","Relative-velocity RMSE","High-frequency RMSE")):
            if d.empty:
                ax.set_visible(False)
                continue
            x=np.arange(len(available))
            for k, model in enumerate(base.MODELS):
                t=d[d.model==model].set_index("regime").reindex(available)
                yy=t[m+"_mean"].to_numpy()
                valid=np.isfinite(yy)
                ax.bar(x[valid]+(k-2)*.15, yy[valid], .15, color=colors[model],
                       yerr=t[m+"_std"].fillna(0).to_numpy()[valid], capsize=2, label=model)
            ax.set_xticks(x, [r.capitalize() for r in available])
            ax.set_ylabel("RMSE (m/s)")
            ax.set_title(f"{ds}: {title}", fontsize=10)
            ax.grid(axis="y",alpha=.2); ax.set_axisbelow(True)
    axes[0,0].legend(fontsize=8, frameon=False)
    base.save_figure(fig,out,"traffic_regime_model_comparison")


def summarize_training(logs, records, args, out):
    d = pd.DataFrame(logs)
    r = pd.DataFrame(records)
    keys=["dataset","model","alpha","seed"]
    end=d.groupby(keys).epoch.max().rename("epochs_run").reset_index()
    r=r.merge(end,on=keys,validate="one_to_one")
    r["reached_epoch_cap"]=r.epochs_run==args.epochs
    r["best_at_epoch_cap"]=r.best_epoch==args.epochs
    r["stopped_by_patience"]=r.epochs_run-r.best_epoch>=args.patience
    # Diagnostic: how much was achieved after the original 25-epoch budget,
    # in THIS extended run, not a comparison with the previous saved run.
    e=d[d.epoch<=25].groupby(keys).val_node_rmse.min().rename("best_val_node_first_25").reset_index()
    r=r.merge(e,on=keys,validate="one_to_one")
    r["val_node_gain_after_25_pct"] = np.where(r.best_val_node_first_25>0,
        100*(r.best_val_node_first_25-r.val_node_rmse)/r.best_val_node_first_25,np.nan)
    r.to_csv(out/"training_duration_diagnostics.csv",index=False)
    fig,axes=base.plt.subplots(len(args.datasets), 2, figsize=(10,3*len(args.datasets)), squeeze=False)
    for k,ds in enumerate(args.datasets):
        dd=d[(d.dataset==ds)&(d.model.isin(["GCN","SA-GCN"]))]
        for ax,m,title in zip(axes[k],["val_node_rmse","val_edge_rmse"],
                              ["Node RMSE","Relative-velocity RMSE"]):
            for (name,a),g in dd.groupby(["model","alpha"]):
                # Individual curves avoid averaging over a changing set of
                # seeds when early stopping occurs.
                line=None
                for seed,h in g.groupby("seed"):
                    label=f"alpha={a:g}" if line is None else None
                    line,=ax.plot(h.epoch,h[m],alpha=.65,lw=.9,label=label,
                                  color=line.get_color() if line is not None else None)
            ax.axvline(25,color="gray",ls="--",lw=1)
            ax.set_title(f"{ds}: {title}",fontsize=10)
            ax.set_xlabel("Epoch"); ax.set_ylabel("Validation RMSE (m/s)")
            ax.grid(alpha=.18)
            ax.legend(fontsize=7,frameon=False,ncol=2)
    base.save_figure(fig,out,"extended_learning_curves")


def self_test():
    base.run_self_test()
    n=12
    xy=np.column_stack((np.arange(n)*4.,np.zeros(n)))
    graphs=[]
    for scale in [0.,1.,2.,3.,4.,5.]:
        g=base.make_graph(1,len(graphs),np.zeros((n,18)),scale*np.arange(n),
                         np.sin(np.arange(n)),np.ones(n,bool),np.zeros(n),xy)
        graphs.append(g)
    q=fit_regimes(graphs)
    scores=[traffic_score(g) for g in graphs]
    indices=regime_indices(scores,q)
    assert [len(indices[k]) for k in REGIMES] == [2,2,2,0]
    assert classify(np.nan,q)=="undefined"
    assert scores[0]==0 and np.isclose(scores[2],4*scores[1])
    # Traffic score must not depend on future labels, future targets or mask.
    before=traffic_score(graphs[1])
    graphs[1].mask[-2:]=False
    graphs[1].y[:]=999
    assert traffic_score(graphs[1])==before
    overall,grouped=evaluate_test("synthetic","CV",0.,-1,
        [np.zeros(n) for _ in graphs], graphs,
        [evaluation_support(g) for g in graphs], indices)
    assert len(overall)==2 and len(grouped)==8
    print("PASS: causal regime assignment, label-independence, regime metric pooling.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=Path("partitioned_dataset"))
    p.add_argument("--output-dir",type=Path,default=Path("section8_extended_results"))
    p.add_argument("--datasets",nargs="+",choices=base.DATASETS,default=list(base.DATASETS))
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--patience",type=int,default=12)
    p.add_argument("--alphas",nargs="+",type=float,default=list(ALPHAS))
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--limit",type=int,default=0,help="Smoke-test only; cap graphs in each split")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    if (min(args.epochs,args.patience)<1 or args.limit<0 or min(args.seeds)<0
        or len(set(args.seeds))!=len(args.seeds) or len(set(args.datasets))!=len(args.datasets)
        or not np.isfinite(args.alphas).all() or min(args.alphas)<0
        or len(set(args.alphas))!=len(args.alphas) or 0. not in args.alphas
        or not any(a>0 for a in args.alphas)):
        p.error("Require unique nonnegative alphas including zero and at least one positive alpha; valid seeds/epochs.")
    args.alphas=sorted(args.alphas)
    # Frozen original hyperparameters — only the training budget and alpha
    # grid change. Keep all GNN and non-GNN baseline comparisons fair.
    args.hidden=32
    args.batch_size=16
    args.train_stride=5
    args.lr=.001
    args.weight_decay=1e-5
    args.dropout=.1
    root=args.data_dir.resolve(); out=args.output_dir.resolve()
    config=json.loads((root/"partition_configuration.json").read_text(encoding="utf-8"))
    if config.get("version")!=base.VERSION or not config.get("completed"):
        p.error("Require completed original v2.0 partition files")
    if out==root or root in out.parents or out in root.parents or (out.exists() and any(out.iterdir())):
        p.error("Use a fresh output folder outside the input data")
    base.init_torch()
    torch=base.torch
    device_name=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    if device_name=="cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable in this PyTorch kernel")
    device=torch.device(device_name)
    out.mkdir(parents=True,exist_ok=True); (out/"checkpoints").mkdir()
    manifest=pd.read_csv(root/"partition_manifest.csv")
    smoke=bool(args.limit or args.epochs<5 or len(args.seeds)<2)
    metadata={**vars(args),"data_dir":str(root),"output_dir":str(out),
        "device_used":device_name,"torch_version":str(torch.__version__),
        "gpu":torch.cuda.get_device_name(0) if device_name=="cuda" else None,
        "smoke_test":smoke,"exploratory_reuse_of_previously_examined_test_split":True,
        "sampling_seconds":base.DT,"P":base.P,"H":base.H,
        "sigma_s":base.SIGMA_S,"sigma_d":base.SIGMA_D,"r_max":base.R_MAX,
        "min_history_nodes":base.MIN_N,"q_threshold":base.Q_THRESHOLD,
        "delta_threshold":base.DELTA_THRESHOLD,
        "loss":"Original node MSE plus alpha weighted pair-error MSE on labeled induced graph",
        "checkpoint":"Original minimum validation pooled node RMSE",
        "alpha_selection":"Original minimum mean validation edge RMSE subject to <=5% node RMSE degradation relative to GCN; alpha=0 included",
        "regime_score":"Weighted mean squared current velocity difference, all observed input nodes and original undirected edges",
        "regime_thresholds":"Per dataset training graph score 1/3 and 2/3 quantiles; ties assigned to lower adjacent band; undefined reported separately",
        "regime_evaluation":"One globally selected alpha per dataset; no retraining or selection by regime",
        "test_metrics":"Original pooled node/edge/high-frequency RMSE; full and nonextreme",
        "manifest_sha256":hashlib.sha256((root/"partition_manifest.csv").read_bytes()).hexdigest(),
        "source_sha256":{name:hashlib.sha256((Path(__file__).resolve().parent/name).read_bytes()).hexdigest()
                         for name in ("run_extended_experiments.py","run_experiments.py","dataset_analysis.py","create_partitions.py")}}
    (out/"experiment_configuration.json").write_text(json.dumps(metadata,indent=2,default=str),encoding="utf-8")
    shutil.copy2(root/"partition_manifest.csv",out/"partition_manifest.csv")
    audit=[]; axes=[]; norms=[]; records=[]; logs=[]; choices=[]; val=[]; test=[]; regime=[]; regime_audit=[]; thresholds=[]
    start=time.perf_counter()
    fit_number=0
    total_fits=len(args.datasets)*len(args.seeds)*(3+sum(a>0 for a in args.alphas))
    print(f"Device={device}; {total_fits} learned fits; epochs={args.epochs}; patience={args.patience}; alpha={args.alphas}",flush=True)
    for ds in args.datasets:
        print(f"\nPreparing {ds}",flush=True)
        gg, axis_rows=base.load_graphs(ds,root,manifest,args.train_stride,args.limit)
        axes.extend(axis_rows)
        mu,sd=base.normalize(gg)
        norms.extend(dict(dataset=ds,feature=i,mean=m,std=s) for i,(m,s) in enumerate(zip(mu,sd)))
        audit.extend(base.sample_audit(ds,p,gg[p]) for p in base.SPLITS)
        q=fit_regimes(gg["train"])
        thresholds.append(dict(dataset=ds,low_upper=q[0],medium_upper=q[1],
                               train_graphs=len(gg["train"]),train_defined_graphs=sum(np.isfinite(traffic_score(g)) for g in gg["train"]),
                               tied_cutoffs=q[0]==q[1]))
        ar,idx=traffic_audit(ds,gg,q)
        regime_audit.extend(ar)
        for data,filename in [(audit,"sample_audit"),(axes,"road_axes"),(norms,"training_normalization"),
                              (thresholds,"traffic_regime_thresholds"),(regime_audit,"traffic_regime_audit")]:
            base.save_csv(data,out/(filename+".csv"))
        for seed in args.seeds:
            for name,alpha in [("MLP",0.),("GCN",0.),("GATv2",0.)]+[("SA-GCN",a) for a in args.alphas if a>0]:
                fit_number+=1
                print(f"\nFit {fit_number}/{total_fits}: {ds} {name} alpha={alpha:g} seed={seed}",flush=True)
                r,rr=base.train_model(ds,name,alpha,seed,gg,args,device,out)
                records.append(r); logs.extend(rr)
                base.save_csv(records,out/"validation_checkpoints.csv")
                base.save_csv(logs,out/"learning_curves.csv")
        alpha,rows=base.select_alpha(records,ds)
        choices.extend(rows); base.save_csv(choices,out/"alpha_selection.csv")
        print(f"Selected alpha={alpha:g} for {ds} using validation only.",flush=True)
        # Extra diagnostic: spectral validation error of EVERY candidate at
        # its original best-node-RMSE checkpoint. No change to selection rule.
        vg=gg["validation"]
        print("Evaluating spectral validation metrics...",flush=True)
        vs=[{"full":base.graph_support(g,g.mask)} for g in vg]
        for r in [r for r in records if r["dataset"]==ds]:
            pred=checkpoint_predictions(r,vg,args,device,out)
            row=base.metric_row(pred,vg,vs,"full")
            # Independent check that reloaded checkpoint matches training log.
            for m in ("node_rmse","edge_rmse"):
                if not np.isclose(row[m],r["val_"+m],rtol=1e-4,atol=1e-6,equal_nan=True):
                    raise RuntimeError(f"Checkpoint validation mismatch: {ds} {r['checkpoint']} {m}")
            val.append(dict(dataset=ds,model=r["model"],alpha=r["alpha"],seed=r["seed"],**row))
        del vs,pred
        base.save_csv(val,out/"validation_metrics_per_seed.csv")
        summarize_validation(val,choices,out,args.datasets)

        print("Evaluating selected models on test graphs and traffic regimes...",flush=True)
        tg=gg["test"]
        ts=[evaluation_support(g) for g in tg]
        jobs=[("CV",0.,-1,None)]
        for seed in args.seeds:
            for name,a in [("MLP",0.),("GCN",0.),("GATv2",0.),("SA-GCN",alpha)]:
                source="GCN" if name=="SA-GCN" and a==0 else name
                rec=next(r for r in records if r["dataset"]==ds and r["model"]==source and r["alpha"]==a and r["seed"]==seed)
                jobs.append((name,a,seed,rec))
        for name,a,seed,rec in jobs:
            pred=[np.zeros(len(g.v)) for g in tg] if rec is None else checkpoint_predictions(rec,tg,args,device,out)
            ov,rg=evaluate_test(ds,name,a,seed,pred,tg,ts,idx["test"])
            test.extend(ov); regime.extend(rg)
            base.save_csv(test,out/"test_metrics_per_seed.csv")
            base.save_csv(regime,out/"traffic_regime_metrics_per_seed.csv")
        del ts,pred,gg,tg,vg
        if device_name=="cuda": torch.cuda.empty_cache()
        base.summarize(test,choices,out)
        summarize_regimes(regime,out,args.datasets)
        summarize_training(logs,records,args,out)

    (out/"completed.txt").write_text(f"Completed all {total_fits} learned fits.\n"
                 f"Elapsed seconds: {time.perf_counter()-start:.2f}\n"
                 f"Smoke test: {smoke}\nRegime metric pooling: PASS\n",encoding="utf-8")
    archive=out.with_name(out.name+"_report.zip")
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for file in sorted(out.iterdir()):
            if file.is_file(): z.write(file,file.name)
    print(f"Share results archive: {archive}",flush=True)
    if smoke: print("SMOKE TEST ONLY — do not report as scientific results.")


if __name__=="__main__":
    main()
