"""Exploratory self-preserving GCN (SP-GCN) and spectral-aware SP-GCN.

Place beside run_experiments.py, run_extended_experiments.py, dataset_analysis.py,
create_partitions.py. Reuses the completed section8_extended_results as reference.
Full run: python run_self_preserving_experiments.py --device cuda
Smoke:    python run_self_preserving_experiments.py --device cuda --smoke
Selftest: python run_self_preserving_experiments.py --self-test

No changes to partitions, graph construction, targets, loss, hidden width,
optimizer, checkpoint criterion, or validation/test metric definitions.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import math
from pathlib import Path
import shutil
import time
import types
import zipfile

for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np
import pandas as pd
import run_experiments as base
import run_extended_experiments as ext

BETAS = (0., .5, .8, .95, 1.)
METRICS = ext.METRICS
ORDER = ("CV", "MLP", "GCN", "GATv2", "SA-GCN", "SP-GCN", "SA-SP-GCN",
         "Self-only", "SA-Self-only")
COLORS = dict(zip(ORDER, ("#a1a5a9", "#68778a", "#386a93", "#b66c2b",
    "#258478", "#8257a0", "#bb4657", "#c6a0ca", "#e1a0aa")))
# All comparisons are paired by dataset, split/subset, regime (if any), seed.
COMPARISONS = (
    ("architecture_without_spectral_loss", "GCN", "SP-GCN"),
    ("architecture_with_spectral_loss", "SA-GCN", "SA-SP-GCN"),
    ("spectral_loss_at_selected_beta", "SP-GCN", "SA-SP-GCN"),
    ("spectral_loss_without_message_passing", "Self-only", "SA-Self-only"),
    ("graph_vs_matched_self_only", "Self-only", "SP-GCN"),
    ("graph_vs_matched_spectral_self_only", "SA-Self-only", "SA-SP-GCN"),
    ("versus_original_mlp", "MLP", "SA-SP-GCN"),
    ("versus_original_gatv2", "GATv2", "SA-SP-GCN"),
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def propagate(h, b, beta):
    """((1-beta) S + beta I) h, using the ORIGINAL normalized GCN support.
    No dense matrix; no additional learned parameters or artificial edges.
    Avoid roundoff or irrelevant graph input at the exact endpoints.
    """
    if beta == 1.:
        return h
    agg = h.new_zeros(h.shape)
    agg.index_add_(0, b["dst"], h[b["src"]] * b["norm"][:, None])
    if beta == 0.:
        return agg
    return (1.-beta)*agg + beta*h


def build_model(beta, hidden, dropout):
    # Use the original network implementation, weights, initializers,
    # nonlinearities, dropout and head. Change only the layer propagation.
    if not 0. <= beta <= 1.:
        raise ValueError("beta must be in [0, 1]")
    net = base.build_model("GCN", hidden, dropout)
    def forward(layer, x, batch):
        return propagate(layer.lin(x), batch, beta) + layer.bias
    for layer in (net.l1, net.l2):
        layer.forward = types.MethodType(forward, layer)
    return net


def train_model(ds, beta, alpha, seed, gg, args, device, out):
    """Original run_experiments.train_model protocol; beta is the only change."""
    torch = base.torch
    base.seed_all(seed)
    rng = np.random.default_rng(seed)
    model = build_model(beta, args.hidden, args.dropout).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    best = float("inf")
    best_epoch, best_edge, state = 0, np.nan, None
    rows = []
    start = time.perf_counter()
    for epoch in range(1, args.epochs+1):
        model.train()
        total, seen = 0., 0
        for gs in base.iter_batches(gg["train"], args.batch_size, rng):
            b = base.batch_graphs(gs, device)
            opt.zero_grad(set_to_none=True)
            loss = base.loss_fn(model(b), b, alpha)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            total += float(loss.detach()) * len(gs)
            seen += len(gs)
        val, edge = base.val_metrics(model, gg["validation"], args.batch_size, device)
        rows.append(dict(dataset=ds,beta=beta,alpha=alpha,seed=seed,epoch=epoch,
                         train_loss=total/seen,val_node_rmse=val,val_edge_rmse=edge))
        print(f"  {ds} beta={beta:g} alpha={alpha:g} seed={seed} epoch={epoch}: "
              f"loss={total/seen:.5f}, val RMSE={val:.5f}", flush=True)
        if val < best - 1e-6:
            best, best_edge, best_epoch = val, edge, epoch
            state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch-best_epoch >= args.patience:
            break
    if state is None:
        raise RuntimeError("No finite validation checkpoint")
    filename=f"{ds}_b{beta:g}_a{alpha:g}_seed{seed}.pt"
    torch.save(state, out/"checkpoints"/filename)
    return dict(dataset=ds,beta=beta,alpha=alpha,seed=seed,best_epoch=best_epoch,
                val_node_rmse=best,val_edge_rmse=best_edge,parameters=params,
                epochs_run=len(rows),seconds=time.perf_counter()-start,
                checkpoint=filename,source="new"), rows


def predictions(rec, graphs, args, device, out):
    net = build_model(float(rec["beta"]),args.hidden,args.dropout).to(device)
    state=base.torch.load(out/"checkpoints"/rec["checkpoint"],
                          map_location=device,weights_only=True)
    net.load_state_dict(state)
    return base.predict(net, graphs, args, device)


def verify_reference(ref, root, args):
    """Use old metrics only when same split and original protocol are verified."""
    conf=json.loads((ref/"experiment_configuration.json").read_text(encoding="utf-8"))
    if not (ref/"completed.txt").is_file() or conf.get("smoke_test") is not False:
        raise RuntimeError("Reference must be the completed FULL extended run.")
    if conf.get("manifest_sha256") != sha(root/"partition_manifest.csv"):
        raise RuntimeError("Reference and current partition manifests differ.")
    if sha(ref/"partition_manifest.csv") != sha(root/"partition_manifest.csv"):
        raise RuntimeError("Reference partition manifest copy differs.")
    for k in ("hidden","batch_size","train_stride","lr","weight_decay","dropout"):
        if conf.get(k)!=getattr(args,k):
            raise RuntimeError(f"Reference configuration mismatch: {k}")
    if conf.get("epochs")!=100 or conf.get("patience")!=12:
        raise RuntimeError("Reference must use the 100-epoch/patience-12 extended protocol.")
    if not set(args.datasets).issubset(conf["datasets"]) or not set(args.seeds).issubset(conf["seeds"]):
        raise RuntimeError("Dataset/seed missing from prior extended run.")
    for name in ("run_experiments.py","run_extended_experiments.py","dataset_analysis.py","create_partitions.py"):
        expected=conf.get("source_sha256",{}).get(name)
        if not expected or sha(Path(__file__).resolve().parent/name)!=expected:
            raise RuntimeError(f"Reference source hash mismatch: {name}. Use the original scripts.")
    tables={n:pd.read_csv(ref/(n+".csv")) for n in (
        "alpha_selection","validation_checkpoints","validation_metrics_per_seed",
        "test_metrics_per_seed","traffic_regime_metrics_per_seed","sample_audit",
        "traffic_regime_thresholds","training_normalization")}
    for ds in args.datasets:
        sel=tables["alpha_selection"].query("dataset==@ds and selected==True")
        if len(sel)!=1 or not float(sel.iloc[0].alpha)>0:
            raise RuntimeError(f"{ds}: expected one positive previously selected alpha.")
        a=float(sel.iloc[0].alpha)
        for seed in args.seeds:
            for model,alpha in (("GCN",0.),("SA-GCN",a)):
                for n in ("validation_checkpoints","validation_metrics_per_seed"):
                    t=tables[n].query("dataset==@ds and model==@model and alpha==@alpha and seed==@seed")
                    if len(t)!=1:
                        raise RuntimeError(f"Missing/duplicated reference {n}: {ds} {model} {seed}")
        # Verify all five prior model results for both subsets and four regime labels.
        for model in ORDER[:5]:
            for seed in ([-1] if model=="CV" else args.seeds):
                for subset in ext.SUBSETS:
                    t=tables["test_metrics_per_seed"].query(
                       "dataset==@ds and model==@model and seed==@seed and subset==@subset")
                    r=tables["traffic_regime_metrics_per_seed"].query(
                       "dataset==@ds and model==@model and seed==@seed and subset==@subset")
                    if len(t)!=1 or len(r)!=len(ext.REGIMES) or set(r.regime)!=set(ext.REGIMES):
                        raise RuntimeError(f"Incomplete reference test results: {ds} {model} {seed} {subset}")
    return conf,tables


def check_reference_inputs(ds, tables, audit, norms, q):
    def check(name, rows, keys):
        a=pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)
        b=tables[name].query("dataset==@ds").sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(a,b[a.columns],check_dtype=False,rtol=1e-8,atol=1e-9)
    check("sample_audit",audit,["split"])
    check("training_normalization",norms,["feature"])
    t=tables["traffic_regime_thresholds"].query("dataset==@ds").iloc[0]
    if not np.allclose(q,[t.low_upper,t.medium_upper],rtol=1e-9,atol=1e-9):
        raise RuntimeError("Reference traffic regime thresholds differ.")


def ref_rows(tables, ds, seeds, filename):
    d=tables[filename]
    d=d[(d.dataset==ds)&(d.seed.isin([-1,*seeds]))].copy()
    # beta undefined for the original non-GCN baselines (including GATv2).
    d["beta"]=np.where(d.model.isin(["GCN","SA-GCN"]),0.,np.nan)
    d["source"]="extended_reference"
    return d.to_dict("records")


def select_beta(rows, ds, alpha):
    # Choose the graph-mixing strength using ONLY unregularized validation
    # node RMSE. Exclude beta=0 (original GCN) and beta=1 (node-only control).
    # The SAME beta is used in SP-GCN and SA-SP-GCN to isolate alpha.
    d=pd.DataFrame(rows).query("dataset==@ds")
    a=d.groupby(["beta","alpha"])[list(METRICS)].agg(["mean","std","count"]).reset_index()
    a.columns=["_".join(c).rstrip("_") if isinstance(c,tuple) else c for c in a.columns]
    eligible=a.query("beta>0 and beta<1 and alpha==0").sort_values(["node_rmse_mean","beta"])
    if eligible.empty or not np.isfinite(eligible.node_rmse_mean).all():
        raise RuntimeError("Missing finite validation performance for interior betas.")
    beta=float(eligible.iloc[0].beta)
    a.insert(0,"dataset",ds)
    a["selected_graph_beta"]=a.beta==beta
    a["eligible_graph_beta"]=(a.beta>0)&(a.beta<1)
    u=a.query("beta==@beta and alpha==0").iloc[0]
    s=a.query("beta==@beta and alpha==@alpha").iloc[0]
    record=dict(dataset=ds,selected_beta=beta,inherited_alpha=alpha,
        sp_val_node_rmse=u.node_rmse_mean,sa_sp_val_node_rmse=s.node_rmse_mean,
        sp_val_edge_rmse=u.edge_rmse_mean,sa_sp_val_edge_rmse=s.edge_rmse_mean,
        sp_val_hf_rmse=u.hf_rmse_mean,sa_sp_val_hf_rmse=s.hf_rmse_mean,
        sa_sp_node_within_5pct=bool(s.node_rmse_mean<=(1+base.MAX_DEGRADATION)*u.node_rmse_mean),
        sa_sp_edge_improves=bool(s.edge_rmse_mean<u.edge_rmse_mean),
        selection_rule="Min mean validation node RMSE at alpha=0 among interior betas; same beta for positive inherited alpha")
    return beta,a.to_dict("records"),record


def verify_cv(ref, computed, by_regime=False):
    # Recompute the deterministic CV test metrics; exact supports and pooled
    # squared errors must agree before bringing in prior learned test metrics.
    keys=["subset"]+(["regime"] if by_regime else [])
    a=pd.DataFrame(ref).query("model=='CV'").sort_values(keys).reset_index(drop=True)
    b=pd.DataFrame(computed).sort_values(keys).reset_index(drop=True)
    cols=keys+["graphs"]+list(ext.ADDITIVE)+list(METRICS)
    pd.testing.assert_frame_equal(a[cols],b[cols],check_dtype=False,rtol=1e-8,atol=1e-8)


def comparison_tables(rows, by_regime=False):
    df=pd.DataFrame(rows)
    keys=["dataset","subset","seed"]+(["regime"] if by_regime else [])
    pairs=[]
    for label,control,proposed in COMPARISONS:
        c=df[df.model==control]
        p=df[df.model==proposed]
        if c.empty or p.empty:
            continue
        m=c.merge(p,on=keys,suffixes=("_baseline","_candidate"),validate="one_to_one")
        for row in m.to_dict("records"):
            rr={k:row[k] for k in keys}
            rr.update(comparison=label,baseline=control,candidate=proposed,
                      beta_baseline=row["beta_baseline"],beta_candidate=row["beta_candidate"],
                      alpha_baseline=row["alpha_baseline"],alpha_candidate=row["alpha_candidate"],
                      graphs=row["graphs_baseline"],labeled_nodes=row["labeled_nodes_baseline"])
            for metric in METRICS:
                a,b=row[metric+"_baseline"],row[metric+"_candidate"]
                rr[metric+"_baseline"]=a
                rr[metric+"_candidate"]=b
                rr[metric+"_reduction"]=a-b
                rr[metric+"_improvement_pct"]=100*(a-b)/a if np.isfinite(a) and np.isfinite(b) and a>0 else np.nan
            pairs.append(rr)
    d=pd.DataFrame(pairs); summary=[]
    if d.empty:
        return d,pd.DataFrame()
    group=["dataset","subset","comparison","baseline","candidate"]+(["regime"] if by_regime else [])
    for k,g in d.groupby(group,sort=False):
        r=dict(zip(group,k))
        r.update(matched_seeds=len(g),graphs=int(g.graphs.iloc[0]),labeled_nodes=int(g.labeled_nodes.iloc[0]))
        for metric in METRICS:
            x=g[metric+"_baseline"]; y=g[metric+"_candidate"]
            valid=x.notna()&y.notna()
            a=x[valid].mean(); b=y[valid].mean()
            r[metric+"_baseline_mean"]=a
            r[metric+"_candidate_mean"]=b
            r[metric+"_improvement_pct"]=100*(a-b)/a if np.isfinite(a) and a>0 else np.nan
            r[metric+"_paired_gain_std_pct"]=g[metric+"_improvement_pct"].std()
            r[metric+"_improved_seeds"]=int((valid&(y<x)).sum())
            r[metric+"_valid_seeds"]=int(valid.sum())
        valid=np.logical_and.reduce([g[m+"_baseline"].notna()&g[m+"_candidate"].notna() for m in METRICS])
        ok=valid&(g.node_rmse_candidate<=1.05*g.node_rmse_baseline)&(g.edge_rmse_candidate<g.edge_rmse_baseline)&(g.hf_rmse_candidate<g.hf_rmse_baseline)
        r["matched_seeds_joint_criterion"]=int(ok.sum())
        r["joint_criterion_mean"]=bool(r["node_rmse_improvement_pct"]>=-5 and r["edge_rmse_improvement_pct"]>0 and r["hf_rmse_improvement_pct"]>0)
        summary.append(r)
    return d,pd.DataFrame(summary)


def metric_summary(rows, regime=False):
    d=pd.DataFrame(rows)
    keys=["dataset","subset","model","alpha","beta"]+(["regime"] if regime else [])
    a=d.groupby(keys,dropna=False)[list(METRICS)+["node_mae"]].agg(["mean","std","count"]).reset_index()
    a.columns=["_".join(c).rstrip("_") if isinstance(c,tuple) else c for c in a.columns]
    for m in list(METRICS)+["node_mae"]:
        a.loc[(a.model=="CV")&a[m+"_mean"].notna(),m+"_std"]=0.
    counts=d.groupby(keys,dropna=False)[["graphs","labeled_nodes","edge_weight","high_modes"]].first().reset_index()
    return a.merge(counts,on=keys,validate="one_to_one")


def make_figures(out, datasets, sweep, selections, summary, regime):
    plt=base.plt
    titles=("Node RMSE","Relative-velocity RMSE","High-frequency RMSE")
    d=pd.DataFrame(sweep)
    fig,axes=plt.subplots(len(datasets),3,figsize=(11,2.9*len(datasets)),squeeze=False)
    for i,ds in enumerate(datasets):
        a=d[d.dataset==ds]; sel=next(x for x in selections if x["dataset"]==ds)
        for ax,m,title in zip(axes[i],METRICS,titles):
            for alpha,h in a.groupby("alpha"):
                h=h.sort_values("beta")
                ax.errorbar(h.beta,h[m+"_mean"],yerr=h[m+"_std"].fillna(0),marker="o",capsize=2,
                            label=f"alpha={alpha:g}",color="#386a93" if alpha==0 else "#bb4657")
            ax.axvline(sel["selected_beta"],color="gray",ls="--",lw=1,label="Selected beta")
            ax.set_xlabel(r"$\beta$"); ax.set_ylabel("Validation RMSE (m/s)")
            ax.set_title(f"{ds}: {title}",fontsize=10); ax.grid(alpha=.2)
            if i==0 and m==METRICS[0]: ax.legend(fontsize=7,frameon=False)
    base.save_figure(fig,out,"validation_beta_sweep")
    full=summary.query("subset=='full'")
    fig,axes=plt.subplots(len(datasets),3,figsize=(12,3*len(datasets)),squeeze=False)
    for i,ds in enumerate(datasets):
        data=full[full.dataset==ds].set_index("model")
        models=[m for m in ORDER if m in data.index]
        for ax,m,title in zip(axes[i],METRICS,titles):
            h=data.loc[models]; xx=np.arange(len(models))
            ax.bar(xx,h[m+"_mean"],color=[COLORS[name] for name in models],
                   yerr=h[m+"_std"].fillna(0),capsize=2)
            ax.set_xticks(xx,models,rotation=48,ha="right",fontsize=8)
            ax.set_ylabel("RMSE (m/s)"); ax.set_title(f"{ds}: {title}",fontsize=10)
            ax.grid(axis="y",alpha=.2); ax.set_axisbelow(True)
    base.save_figure(fig,out,"test_architecture_comparison")
    rg=regime.query("subset=='full'")
    fig,axes=plt.subplots(len(datasets),3,figsize=(12,3*len(datasets)),squeeze=False)
    chosen=("MLP","GCN","SA-GCN","SP-GCN","SA-SP-GCN","Self-only")
    for i,ds in enumerate(datasets):
        a=rg[rg.dataset==ds]
        models=[m for m in chosen if m in set(a.model)]
        regimes=[r for r in ext.REGIMES if (a[a.regime==r].graphs>0).any()]
        for ax,m,title in zip(axes[i],METRICS,titles):
            xx=np.arange(len(regimes)); width=.82/max(1,len(models))
            for j,name in enumerate(models):
                h=a[a.model==name].set_index("regime").reindex(regimes)
                ys=h[m+"_mean"].to_numpy(); valid=np.isfinite(ys)
                ax.bar(xx[valid]+(j-(len(models)-1)/2)*width,ys[valid],width,
                       color=COLORS[name],label=name,yerr=h[m+"_std"].fillna(0).to_numpy()[valid],capsize=2)
            ax.set_xticks(xx,[r.capitalize() for r in regimes]); ax.set_ylabel("RMSE (m/s)")
            ax.set_title(f"{ds}: {title}",fontsize=10); ax.grid(axis="y",alpha=.2)
            ax.set_axisbelow(True)
    axes[0,0].legend(fontsize=7,frameon=False,ncol=2)
    base.save_figure(fig,out,"traffic_regime_architecture_comparison")


def self_test():
    ext.self_test()
    # Analytic endpoint and spectral response checks independent of torch.
    A=np.array([[1.,1.,0.],[1.,1.,1.],[0.,1.,1.]])
    deg=A.sum(1)
    S=A/np.sqrt(deg[:,None]*deg[None,:])
    x=np.arange(3.,dtype=float)
    eig,U=np.linalg.eigh(S)
    for beta in BETAS:
        B=(1-beta)*S+beta*np.eye(3)
        assert np.allclose(B@x,(1-beta)*(S@x)+beta*x)
        assert np.allclose(B@U,U*(beta+(1-beta)*eig))
    if base.torch is None:
        print("PASS: analytic propagation endpoints and spectral transfer. PyTorch test skipped (not installed).")
        return
    torch=base.torch
    device=torch.device("cpu")
    n=12
    xy=np.column_stack((np.arange(n)*4.,np.zeros(n)))
    rng=np.random.default_rng(22)
    g=base.make_graph(1,0,rng.normal(size=(n,18)),np.arange(n)*.2,
                      np.sin(np.arange(n)),np.ones(n,bool),np.zeros(n),xy)
    b=base.batch_graphs([g,g],device)
    base.seed_all(42); old=base.build_model("GCN",32,.1).eval()
    base.seed_all(42); zero=build_model(0.,32,.1).eval()
    assert all(torch.equal(a,c) for a,c in zip(old.state_dict().values(),zero.state_dict().values()))
    assert torch.allclose(old(b),zero(b),atol=1e-7,rtol=1e-6)
    one=build_model(1.,32,.1).eval(); one.load_state_dict(old.state_dict())
    h=base.F.relu(one.l1.lin(b["x"])+one.l1.bias)
    h=base.F.relu(one.l2.lin(h)+one.l2.bias)
    direct=one.head(h).squeeze(-1)
    assert torch.allclose(one(b),direct)
    # Independent dense check of the layer mixing on a batch, including graph boundaries.
    S=b["x"].new_zeros((len(b["x"]),len(b["x"])))
    S.index_put_((b["dst"],b["src"]),b["norm"],accumulate=True)
    z=old.l1.lin(b["x"])
    for beta in BETAS:
        net=build_model(beta,32,.1)
        net.load_state_dict(old.state_dict())
        expected=((1-beta)*S@z+beta*z)+net.l1.bias
        assert torch.allclose(net.l1(b["x"],b),expected,atol=1e-6,rtol=1e-5)
        assert sum(p.numel() for p in net.parameters())==sum(p.numel() for p in old.parameters())
        net.train(); loss=base.loss_fn(net(b),b,.3); loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    print("PASS: exact GCN endpoint, self-only endpoint, dense propagation check, equal parameter counts, all gradients.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=Path("partitioned_dataset"))
    p.add_argument("--reference-dir",type=Path,default=Path("section8_extended_results"))
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--datasets",nargs="+",choices=base.DATASETS,default=list(base.DATASETS))
    p.add_argument("--smoke",action="store_true",help="TGSIM, 42, 2 epochs, max 100 graphs/split; no old test metrics")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    args.seeds=[42] if args.smoke else [42,43,44]
    args.epochs=2 if args.smoke else 100
    args.patience=12
    args.limit=100 if args.smoke else 0
    if args.smoke:
        args.datasets=["TGSIM"]
    if len(set(args.datasets))!=len(args.datasets):
        p.error("Duplicate dataset")
    args.hidden=32; args.batch_size=16; args.train_stride=5
    args.lr=.001; args.weight_decay=1e-5; args.dropout=.1
    root=args.data_dir.resolve(); ref=args.reference_dir.resolve()
    out=(args.output_dir or Path("self_preserving_smoke" if args.smoke else "section8_architecture_results")).resolve()
    if out in (root,ref) or root in out.parents or ref in out.parents or out in root.parents or out in ref.parents or (out.exists() and any(out.iterdir())):
        p.error("Use a new output folder outside the data and reference directories.")
    cfg=json.loads((root/"partition_configuration.json").read_text(encoding="utf-8"))
    if cfg.get("version")!=base.VERSION or not cfg.get("completed"):
        p.error("Require completed original partition files.")
    conf,tables=verify_reference(ref,root,args)
    base.init_torch(); torch=base.torch
    device_name=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    if device_name=="cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable in the installed PyTorch kernel.")
    device=torch.device(device_name)
    out.mkdir(parents=True,exist_ok=True); (out/"checkpoints").mkdir()
    manifest=pd.read_csv(root/"partition_manifest.csv")
    betas=BETAS if args.smoke else BETAS[1:]
    total_fits=len(args.datasets)*len(args.seeds)*len(betas)*2
    alphas={ds:float(tables["alpha_selection"].query("dataset==@ds and selected==True").iloc[0].alpha) for ds in args.datasets}
    config={**vars(args),"data_dir":str(root),"reference_dir":str(ref),"output_dir":str(out),
        "device_used":device_name,"gpu":torch.cuda.get_device_name(0) if device_name=="cuda" else None,
        "torch_version":str(torch.__version__),"smoke_test":args.smoke,"beta_grid":BETAS,
        "trained_betas":betas,"alpha_by_dataset":alphas,"learned_fits":total_fits,
        "propagation":"H_next=ReLU(((1-beta)S+beta I) H W+b), fixed beta in both layers",
        "architecture_selection":"Min mean validation node RMSE among interior beta candidates at alpha=0. Same beta for both losses.",
        "regularization":"Compare zero with the previously validation-selected positive alpha; no new alpha tuning.",
        "reference_behavior":"Recompute CV and verify input audit, normalization, regime thresholds, and manifest. Import only prior matched test metrics after selection; smoke retrains beta=0.",
        "exploratory_reuse_of_previously_examined_test_split":True,
        "manifest_sha256":sha(root/"partition_manifest.csv"),
        "reference_configuration_sha256":sha(ref/"experiment_configuration.json"),
        "reference_table_sha256":{n:sha(ref/(n+".csv")) for n in tables},
        "source_sha256":{n:sha(Path(__file__).resolve().parent/n) for n in
            ("run_self_preserving_experiments.py","run_experiments.py","run_extended_experiments.py","dataset_analysis.py","create_partitions.py")}}
    (out/"experiment_configuration.json").write_text(json.dumps(config,indent=2,default=str),encoding="utf-8")
    shutil.copy2(root/"partition_manifest.csv",out/"partition_manifest.csv")
    audit=[]; axes=[]; norms=[]; traffic_audit=[]; thresholds=[]
    records=[]; logs=[]; val=[]; sweep=[]; selections=[]; test=[]; regime=[]
    start=time.perf_counter(); fit=0
    print(f"Device={device}; {total_fits} new fits; beta={betas}; inherited alpha={alphas}",flush=True)
    for ds in args.datasets:
        print(f"\nPreparing {ds}",flush=True)
        alpha=alphas[ds]
        gg,ax=base.load_graphs(ds,root,manifest,args.train_stride,args.limit)
        axes.extend(ax)
        mu,sd=base.normalize(gg)
        nr=[dict(dataset=ds,feature=i,mean=m,std=s) for i,(m,s) in enumerate(zip(mu,sd))]
        au=[base.sample_audit(ds,x,gg[x]) for x in base.SPLITS]
        q=ext.fit_regimes(gg["train"]); ra,idx=ext.traffic_audit(ds,gg,q)
        if not args.smoke: check_reference_inputs(ds,tables,au,nr,q)
        audit.extend(au); norms.extend(nr); traffic_audit.extend(ra)
        thresholds.append(dict(dataset=ds,low_upper=q[0],medium_upper=q[1]))
        for data,name in [(audit,"sample_audit"),(axes,"road_axes"),(norms,"training_normalization"),
                          (traffic_audit,"traffic_regime_audit"),(thresholds,"traffic_regime_thresholds")]:
            base.save_csv(data,out/(name+".csv"))
        if not args.smoke:
            # Beta=0 is exactly the old GCN implementation. Its prior
            # validation records allow the sweep to include that endpoint.
            for model,a in (("GCN",0.),("SA-GCN",alpha)):
                old=tables["validation_metrics_per_seed"].query("dataset==@ds and model==@model and alpha==@a")
                val.extend(dict(dataset=ds,beta=0.,alpha=a,seed=int(r["seed"]),
                                source="extended_reference",**{m:r[m] for m in METRICS})
                           for r in old.to_dict("records") if r["seed"] in args.seeds)
        for seed in args.seeds:
            for beta in betas:
                for a in (0.,alpha):
                    fit+=1
                    print(f"\nFit {fit}/{total_fits}: {ds} beta={beta:g} alpha={a:g} seed={seed}",flush=True)
                    rec,rr=train_model(ds,beta,a,seed,gg,args,device,out)
                    records.append(rec); logs.extend(rr)
                    base.save_csv(records,out/"validation_checkpoints.csv")
                    base.save_csv(logs,out/"learning_curves.csv")
        vg=gg["validation"]
        print("Evaluating validation checkpoints, including high-frequency error.",flush=True)
        vs=[{"full":base.graph_support(g,g.mask)} for g in vg]
        current=[r for r in records if r["dataset"]==ds]
        for rec in current:
            pred=predictions(rec,vg,args,device,out)
            m=base.metric_row(pred,vg,vs,"full")
            for key in ("node_rmse","edge_rmse"):
                if not np.isclose(m[key],rec["val_"+key],rtol=1e-4,atol=1e-6,equal_nan=True):
                    raise RuntimeError(f"Checkpoint metric mismatch: {rec['checkpoint']} {key}")
            val.append(dict(dataset=ds,beta=rec["beta"],alpha=rec["alpha"],seed=rec["seed"],source="new",**{k:m[k] for k in METRICS}))
        del vs,pred,vg
        base.save_csv(val,out/"validation_metrics_per_seed.csv")
        beta,sw,selection=select_beta(val,ds,alpha)
        sweep.extend(sw); selections.append(selection)
        base.save_csv(sweep,out/"validation_beta_sweep.csv")
        base.save_csv(selections,out/"architecture_selection.csv")
        print(f"Validation-selected graph beta={beta:g}; matched alpha={alpha:g}.",flush=True)

        # Test evaluation only after this dataset's beta has been selected.
        tg=gg["test"]; ts=[ext.evaluation_support(g) for g in tg]
        cv=[np.zeros(len(g.v)) for g in tg]
        ov,rg=ext.evaluate_test(ds,"CV",0.,-1,cv,tg,ts,idx["test"])
        if args.smoke:
            test.extend(dict(**r,beta=np.nan,source="new") for r in ov)
            regime.extend(dict(**r,beta=np.nan,source="new") for r in rg)
        else:
            ref_test=ref_rows(tables,ds,args.seeds,"test_metrics_per_seed")
            ref_regime=ref_rows(tables,ds,args.seeds,"traffic_regime_metrics_per_seed")
            verify_cv(ref_test,ov); verify_cv(ref_regime,rg,by_regime=True)
            test.extend(ref_test); regime.extend(ref_regime)
        jobs=[("SP-GCN",beta,0.),("SA-SP-GCN",beta,alpha),
              ("Self-only",1.,0.),("SA-Self-only",1.,alpha)]
        if args.smoke:
            jobs.extend([("GCN",0.,0.),("SA-GCN",0.,alpha)])
        for name,b,a in jobs:
            for seed in args.seeds:
                rec=next(r for r in current if r["beta"]==b and r["alpha"]==a and r["seed"]==seed)
                pred=predictions(rec,tg,args,device,out)
                ov,rg=ext.evaluate_test(ds,name,a,seed,pred,tg,ts,idx["test"])
                test.extend(dict(**r,beta=b,source="new") for r in ov)
                regime.extend(dict(**r,beta=b,source="new") for r in rg)
        del gg,tg,ts,cv,pred
        if device_name=="cuda": torch.cuda.empty_cache()
        base.save_csv(test,out/"test_metrics_per_seed.csv")
        base.save_csv(regime,out/"traffic_regime_metrics_per_seed.csv")
        s=metric_summary(test); r=metric_summary(regime,regime=True)
        s.to_csv(out/"test_metrics_summary.csv",index=False)
        r.to_csv(out/"traffic_regime_metrics_summary.csv",index=False)
        for rows,by_regime,stem in [(test,False,"paired_effects"),(regime,True,"traffic_regime_effects")]:
            paired,summary=comparison_tables(rows,by_regime)
            paired.to_csv(out/(stem+"_per_seed.csv"),index=False)
            summary.to_csv(out/(stem+"_summary.csv"),index=False)
        # Long-running jobs write CSVs after each dataset. Render the complete
        # static figures only at the end.
    make_figures(out,args.datasets,sweep,selections,s,r)
    print("\nOverall test RMSE (mean across seeds):",flush=True)
    print(s.query("subset=='full'")[["dataset","model","beta","alpha"]+[m+"_mean" for m in METRICS]].to_string(index=False))
    (out/"completed.txt").write_text(f"Completed {total_fits} new fits.\n"
        f"Elapsed seconds: {time.perf_counter()-start:.2f}\nSmoke test: {args.smoke}\n"
        "Regime metric pooling: PASS\n"+
        ("Reference input and CV support checks: PASS\n" if not args.smoke else "No old test metrics imported.\n"),encoding="utf-8")
    archive=out.with_name(out.name+"_report.zip")
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.is_file(): z.write(f,f.name)
    print(f"Share results archive: {archive}",flush=True)
    if args.smoke: print("SMOKE TEST ONLY — no scientific conclusions.",flush=True)


if __name__=="__main__":
    main()
