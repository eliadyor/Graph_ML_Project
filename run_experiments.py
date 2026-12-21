"""Sections 7–8: reproducible vehicle velocity forecasting experiments.
Place beside the FINAL v2.0 dataset_analysis.py and create_partitions.py.
Python >=3.10; dependencies numpy pandas scipy matplotlib torch>=2.1.
Example: python run_experiments.py --data-dir partitioned_dataset
"""
from __future__ import annotations
import argparse, json, math, random, shutil, time, hashlib
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

# Reuse the audited preprocessing, coordinate transform and graph construction.
from dataset_analysis import (
    DATASETS, SPLITS, VERSION, DT, STEP, P, H, MIN_N, SIGMA_S, SIGMA_D, R_MAX,
    read_verified_partitions, fit_axes, prepare_partition, graph_from_positions,
    plt, save_figure,
)
from scipy.linalg import eigh

ALPHAS = (0.0, 0.1, 1.0)
MODELS = ("CV", "MLP", "GCN", "GATv2", "SA-GCN")
MAX_DEGRADATION = 0.05
Q_THRESHOLD = 5.0  # m/s: causal history diagnostic, not a hard exclusion
DELTA_THRESHOLD = 10.0  # m/s over exactly 1 s: sensitivity analysis only
torch = nn = F = None

@dataclass
class Graph:
    session: int
    frame: int
    x: np.ndarray
    v: np.ndarray
    y: np.ndarray  # future-minus-current velocity, zeros where label missing
    mask: np.ndarray
    q: np.ndarray  # max causal position/velocity discrepancy in history
    edge: np.ndarray  # undirected pairs (one occurrence)
    w: np.ndarray
    mp_src: np.ndarray  # bidirectional message passing plus self loops
    mp_dst: np.ndarray
    norm: np.ndarray

def make_graph(session, frame, x, v, y, mask, q, xy):
    a = graph_from_positions(xy[:, 0], xy[:, 1])
    assert np.allclose(a, a.T) and np.all(np.diag(a) == 0)
    i, j = np.where(np.triu(a, 1) > 0)
    w = a[i, j].astype(np.float32)
    n = len(x)
    nodes = np.arange(n)
    src = np.concatenate([i, j, nodes])
    dst = np.concatenate([j, i, nodes])
    deg = 1. + a.sum(axis=1)
    weights = np.r_[w, w, np.ones(n)]
    norm = weights / np.sqrt(deg[src] * deg[dst])
    return Graph(int(session), int(frame), np.asarray(x, np.float32),
                 np.asarray(v, np.float32), np.asarray(y, np.float32),
                 np.asarray(mask, bool), np.asarray(q, np.float32),
                 np.stack([i, j]), w, src, dst, norm.astype(np.float32))

def make_windows(raw, axes, session, stride):
    d, _ = prepare_partition(raw, axes, "reported")
    if d.empty:
        return []
    key = d[["vehicle", "frame"]].to_numpy()
    if len(d) > 1 and not np.all((key[1:, 0] > key[:-1, 0]) |
           ((key[1:, 0] == key[:-1, 0]) & (key[1:, 1] > key[:-1, 1]))):
        raise RuntimeError("History rows are not ordered by vehicle/frame")
    features = d[["s", "d", "v"]].to_numpy(dtype=np.float64)
    q = np.abs(d.v_position.to_numpy() - d.v.to_numpy())
    eligible = np.flatnonzero(d.history_ok.to_numpy())
    first_tick = int(raw.frame.min())
    first_even = first_tick + (-first_tick % STEP)
    # Start at the same phase used in the section 6 graph diagnostics.
    eligible = eligible[(key[eligible, 1] - first_even) % (stride * STEP) == 0]
    # Group by frame; retain stable vehicle order at each time.
    order = eligible[np.argsort(key[eligible, 1], kind="stable")]
    if not len(order):
        return []
    boundaries = np.flatnonzero(np.diff(key[order, 1])) + 1
    result = []
    future = d.v_future.to_numpy()
    label = d.label_ok.to_numpy()
    for ids in np.split(order, boundaries):
        if len(ids) < MIN_N or not label[ids].any():
            continue
        hist = ids[:, None] - np.arange(P, -1, -1)[None, :]
        if np.min(hist) < 0 or not np.all(key[hist, 0] == key[ids, 0, None]) or not np.all(
            key[hist, 1] == key[ids, 1, None] - STEP * np.arange(P, -1, -1)[None, :]):
            raise RuntimeError("Nonconsecutive or mismatched history")
        x = features[hist].copy()
        x[:, :, :2] -= features[ids, None, :2]
        x = x.reshape(len(ids), 3 * (P+1))
        assert np.isfinite(x).all()
        assert np.all(x[:, -3:-1] == 0)
        v = features[ids, 2]
        y = np.where(label[ids], future[ids] - v, 0.)
        # All 5 internal history transitions are present. Never use future q.
        qmax = np.max(q[hist[:, 1:]], axis=1)
        if not np.isfinite(qmax).all():
            raise RuntimeError("Unexpected missing internal history discrepancy")
        result.append(make_graph(session, key[ids[0], 1], x, v, y, label[ids],
                                 qmax, features[ids, :2]))
    return result

def load_graphs(dataset, root, manifest, train_stride, limit):
    raw, _ = read_verified_partitions(dataset, root, manifest)
    result = {p: [] for p in SPLITS}
    axis_rows = []
    for session, group in raw.groupby("session", sort=True):
        group = group.sort_values(["vehicle", "frame"])
        axes = fit_axes(group[group.split == "train"], dataset)
        axis_rows.append(dict(dataset=dataset, session=int(session),
                              axis_x=float(axes[0][0]), axis_y=float(axes[0][1]),
                              origin_x=float(axes[2][0]), origin_y=float(axes[2][1])))
        for p in SPLITS:
            g = group[group.split == p]
            if not g.empty:
                result[p].extend(make_windows(g, axes, session, train_stride if p == "train" else 1))
        print(f"  assembled recording {session}", flush=True)
    del raw
    for p in SPLITS:
        if limit and len(result[p]) > limit:
            # Evenly spaced indices for a small smoke run, not scientific results.
            ids = np.linspace(0, len(result[p])-1, limit, dtype=int)
            result[p] = [result[p][i] for i in ids]
        if not result[p]:
            raise RuntimeError(f"No graphs: {dataset}/{p}")
    return result, axis_rows

def normalize(graphs):
    # Training nodes only, including nodes lacking a future label.
    xs = np.concatenate([g.x.astype(np.float64) for g in graphs["train"]])
    mu, sd = xs.mean(0), xs.std(0)
    sd[sd < 1e-8] = 1.
    for gg in graphs.values():
        for g in gg:
            g.x = ((g.x - mu) / sd).astype(np.float32)
            if not np.isfinite(g.x).all():
                raise RuntimeError("Invalid standardized features")
    return mu, sd

def sample_audit(dataset, split, graphs):
    n = sum(len(g.v) for g in graphs)
    labeled = sum(int(g.mask.sum()) for g in graphs)
    obs_bad = sum(int((g.q > Q_THRESHOLD).sum()) for g in graphs)
    target_bad = sum(int((g.mask & (np.abs(g.y) > DELTA_THRESHOLD)).sum()) for g in graphs)
    sse = sum(float(np.dot(g.y[g.mask].astype(float), g.y[g.mask].astype(float))) for g in graphs)
    bad_sse = sum(float(np.sum(g.y[g.mask & (np.abs(g.y)>DELTA_THRESHOLD)].astype(float)**2)) for g in graphs)
    q_sse = sum(float(np.sum(g.y[g.mask & (g.q>Q_THRESHOLD)].astype(float)**2)) for g in graphs)
    return dict(dataset=dataset, split=split, graphs=len(graphs), input_nodes=n,
                labeled_nodes=labeled, label_coverage=labeled/n,
                high_q_nodes=obs_bad, high_q_fraction=obs_bad/n,
                extreme_target_nodes=target_bad, extreme_target_fraction=target_bad/labeled,
                extreme_share_cv_sse=bad_sse/sse if sse else np.nan,
                high_q_share_cv_sse=q_sse/sse if sse else np.nan)

def init_torch():
    global torch, nn, F
    import torch as t
    import torch.nn as n
    import torch.nn.functional as f
    torch, nn, F = t, n, f
    if not hasattr(torch.Tensor, "scatter_reduce_"):
        raise RuntimeError("Use PyTorch 2.1 or newer.")
    torch.set_num_threads(2)

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Indexed GPU reductions may be nondeterministic; seeds are recorded.

def batch_graphs(graphs, device):
    offsets = np.r_[0, np.cumsum([len(g.v) for g in graphs])]
    def cat(attr):
        return np.concatenate([getattr(g, attr) for g in graphs])
    def tensor(x):
        return torch.as_tensor(x, device=device)
    graph_id = np.repeat(np.arange(len(graphs)), np.diff(offsets))
    s = np.concatenate([g.mp_src + off for g, off in zip(graphs, offsets)])
    d = np.concatenate([g.mp_dst + off for g, off in zip(graphs, offsets)])
    e = np.concatenate([g.edge + off for g, off in zip(graphs, offsets)], axis=1)
    w = cat("w")
    mask = cat("mask")
    # Label masks are used only here, for loss and evaluation, never input graph.
    good = mask[e[0]] & mask[e[1]]
    e = e[:, good]
    w = w[good]
    return dict(x=tensor(cat("x")), y=tensor(cat("y")), mask=tensor(mask),
                src=tensor(s), dst=tensor(d), norm=tensor(cat("norm")),
                ei=tensor(e[0]), ej=tensor(e[1]), w=tensor(w),
                graph=tensor(graph_id), B=len(graphs), offsets=offsets)

def build_model(name, hidden, dropout):
    class GCNLayer(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.lin = nn.Linear(a, b, bias=False)
            self.bias = nn.Parameter(torch.zeros(b))
        def forward(self, x, b):
            h = self.lin(x)
            out = h.new_zeros(h.shape)
            out.index_add_(0, b["dst"], h[b["src"]] * b["norm"][:, None])
            return out + self.bias

    class GATv2Layer(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.source = nn.Linear(a, b, bias=False)
            self.target = nn.Linear(a, b, bias=False)
            self.att = nn.Parameter(torch.empty(b))
            self.bias = nn.Parameter(torch.zeros(b))
            nn.init.xavier_uniform_(self.att[None, :])
        def forward(self, x, b):
            # Single-head GATv2; edge support only, including self-loops.
            s, d = b["src"], b["dst"]
            hs, ht = self.source(x), self.target(x)
            score = (F.leaky_relu(hs[s] + ht[d], negative_slope=.2) * self.att).sum(-1)
            mx = score.new_full((len(x),), -float("inf"))
            mx.scatter_reduce_(0, d, score.detach(), reduce="amax", include_self=True)
            weight = torch.exp(score - mx[d])
            denom = score.new_zeros(len(x))
            denom.index_add_(0, d, weight)
            weight = weight / denom[d].clamp_min(1e-12)
            out = hs.new_zeros(hs.shape)
            out.index_add_(0, d, weight[:, None] * hs[s])
            return out + self.bias

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.name = name
            Layer = GATv2Layer if name == "GATv2" else GCNLayer
            if name == "MLP":
                self.l1, self.l2 = nn.Linear(3*(P+1), hidden), nn.Linear(hidden, hidden)
            else:
                self.l1, self.l2 = Layer(3*(P+1), hidden), Layer(hidden, hidden)
            self.head = nn.Linear(hidden, 1)
        def forward(self, b):
            x = b["x"]
            if self.name == "MLP":
                h = F.dropout(F.relu(self.l1(x)), dropout, self.training)
                h = F.relu(self.l2(h))
            else:
                h = F.dropout(F.relu(self.l1(x, b)), dropout, self.training)
                h = F.relu(self.l2(h, b))
            return self.head(h).squeeze(-1)
    return Net()

def loss_fn(pred, b, alpha):
    e = pred - b["y"]
    m = b["mask"]
    gr = b["graph"]
    B = b["B"]
    count = e.new_zeros(B).index_add_(0, gr[m], torch.ones_like(e[m]))
    node = e.new_zeros(B).index_add_(0, gr[m], e[m].square()) / count.clamp_min(1)
    if alpha:
        dif = e[b["ei"]] - e[b["ej"]]
        index = gr[b["ei"]]
        et = e.new_zeros(B).index_add_(0, index, b["w"]*dif.square())
        W = e.new_zeros(B).index_add_(0, index, b["w"])
        edge = et / W.clamp_min(1e-12)
        node = node + alpha*edge
    return node.mean()

def iter_batches(graphs, size, rng=None):
    idx = np.arange(len(graphs))
    if rng is not None:
        rng.shuffle(idx)
    for k in range(0, len(idx), size):
        yield [graphs[i] for i in idx[k:k+size]]

def val_metrics(model, graphs, size, device):
    model.eval()
    ss = n = es = W = 0.0
    with torch.no_grad():
        for gg in iter_batches(graphs, size):
            b = batch_graphs(gg, device)
            e = model(b) - b["y"]
            ss += float(e[b["mask"]].square().sum())
            n += int(b["mask"].sum())
            es += float((b["w"] * (e[b["ei"]] - e[b["ej"]]).square()).sum())
            W += float(b["w"].sum())
    return math.sqrt(ss/n), math.sqrt(es/W) if W else np.nan

def train_model(dataset, name, alpha, seed, gg, args, device, out):
    seed_all(seed)
    rng = np.random.default_rng(seed)
    # SA-GCN and GCN have identical initial weights with a matched seed.
    model = build_model("GCN" if name == "SA-GCN" else name, args.hidden, args.dropout).to(device)
    count = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best = float("inf")
    best_epoch, best_edge, state = 0, np.nan, None
    rows = []
    start = time.perf_counter()
    for epoch in range(1, args.epochs+1):
        model.train()
        total, seen = 0., 0
        for gs in iter_batches(gg["train"], args.batch_size, rng):
            b = batch_graphs(gs, device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(b), b, alpha)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            total += float(loss.detach()) * len(gs)
            seen += len(gs)
        val, edge = val_metrics(model, gg["validation"], args.batch_size, device)
        rows.append(dict(dataset=dataset, model=name, alpha=alpha, seed=seed, epoch=epoch,
                         train_loss=total/seen, val_node_rmse=val, val_edge_rmse=edge))
        print(f"  {dataset} {name} alpha={alpha:g} seed={seed} epoch={epoch}: "
              f"loss={total/seen:.5f}, val RMSE={val:.5f}", flush=True)
        if val < best - 1e-6:
            best, best_edge, best_epoch = val, edge, epoch
            state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch-best_epoch >= args.patience:
            break
    if state is None:
        raise RuntimeError("No finite validation checkpoint")
    filename = f"{dataset}_{name}_a{alpha:g}_seed{seed}.pt"
    path = out/"checkpoints"/filename
    torch.save(state, path)
    return dict(dataset=dataset, model=name, alpha=alpha, seed=seed, best_epoch=best_epoch,
                val_node_rmse=best, val_edge_rmse=best_edge, parameters=count,
                seconds=time.perf_counter()-start, checkpoint=filename), rows

def predict(model, graphs, args, device):
    result = []
    model.eval()
    with torch.no_grad():
        for gs in iter_batches(graphs, args.batch_size):
            b = batch_graphs(gs, device)
            v = model(b).cpu().numpy().astype(np.float64)
            result.extend(np.split(v, b["offsets"][1:-1]))
    return result

def graph_support(g, mask):
    ids = np.flatnonzero(mask)
    trans = np.full(len(mask), -1, dtype=int)
    trans[ids] = np.arange(len(ids))
    i,j = g.edge
    keep = mask[i] & mask[j]
    i,j = trans[i[keep]], trans[j[keep]]
    w = g.w[keep].astype(float)
    A = np.zeros((len(ids), len(ids)), dtype=np.float64)
    A[i,j] = A[j,i] = w
    L = np.diag(A.sum(1)) - A
    if len(ids) and len(w):
        eigen,U = eigh(L, check_finite=False)
        tol = max(1e-10, float(eigen[-1])*1e-9)
        pos = eigen > tol
        lam = eigen[pos]
        U = U[:,pos]
        q = math.ceil(len(lam)/4)
        high = lam >= lam[-q]-tol if q else np.zeros(0,bool)
        high_u = U[:,high].astype(np.float32)
        other_u = U[:,~high].astype(np.float32)
    else:
        high_u = other_u = np.empty((len(ids),0),np.float32)
    return ids, i, j, w, high_u, other_u

def supports(g):
    # Full primary evaluation, and a predeclared target-dynamics sensitivity subset.
    # Positions and input graph are unchanged. Induce only the evaluation Laplacian.
    return {"full": graph_support(g, g.mask),
            "nonextreme": graph_support(g, g.mask & (np.abs(g.y)<=DELTA_THRESHOLD))}

def metric_row(predictions, graphs, supp, subset):
    ss = ma = ed = wh = hs = ls = 0.
    n = nh = nl = edge_count = qn = 0
    qss = 0.
    for p,g,sp in zip(predictions, graphs, supp):
        ids,i,j,w,U,V = sp[subset]
        e = p[ids] - g.y[ids]
        n += len(ids)
        ss += float(e@e)
        ma += float(np.abs(e).sum())
        qbad = g.q[ids] > Q_THRESHOLD
        qn += int(qbad.sum())
        qss += float(np.sum(e[qbad]**2))
        ed += float(np.sum(w*(e[i]-e[j])**2))
        wh += float(w.sum())
        edge_count += len(w)
        h = U.T@e
        lo = V.T@e
        hs += float(h@h); nh += len(h)
        ls += float(lo@lo); nl += len(lo)
    def rmse(a,b): return math.sqrt(a/b) if b else np.nan
    return dict(node_rmse=rmse(ss,n), node_mae=ma/n if n else np.nan,
                edge_rmse=rmse(ed,wh), hf_rmse=rmse(hs,nh), other_positive_modes_rmse=rmse(ls,nl),
                labeled_nodes=n, edges=edge_count, edge_weight=wh, high_modes=nh, other_positive_modes=nl,
                node_sse=ss, edge_sse=ed, hf_sse=hs, high_q_labeled_nodes=qn,
                high_q_node_rmse=rmse(qss,qn), high_q_share_node_sse=qss/ss if ss else np.nan)

def select_alpha(records, dataset):
    t = pd.DataFrame(records)
    t = t[t.dataset==dataset]
    b = t[t.model=="GCN"]
    baseline = b.val_node_rmse.mean()
    groups = [dict(dataset=dataset, alpha=0., val_node_rmse=baseline,
                   val_edge_rmse=b.val_edge_rmse.mean())]
    for a,g in t[t.model=="SA-GCN"].groupby("alpha"):
        groups.append(dict(dataset=dataset, alpha=float(a), val_node_rmse=g.val_node_rmse.mean(),
                           val_edge_rmse=g.val_edge_rmse.mean()))
    for g in groups:
        g["eligible"] = bool(g["val_node_rmse"] <= baseline * (1+MAX_DEGRADATION))
    best = min((g for g in groups if g["eligible"]),
               key=lambda g: (g["val_edge_rmse"] if np.isfinite(g["val_edge_rmse"]) else float("inf"), g["alpha"]))
    for g in groups: g["selected"] = (g["alpha"]==best["alpha"])
    return best["alpha"], groups

def summarize(rows, selection, out):
    df = pd.DataFrame(rows)
    df.to_csv(out/"test_metrics_per_seed.csv", index=False)
    keys = ["dataset","model","alpha","subset"]
    vals = ["node_rmse","node_mae","edge_rmse","hf_rmse","other_positive_modes_rmse"]
    agg = df.groupby(keys)[vals].agg(["mean","std"]).reset_index()
    agg.columns = ["_".join(c).rstrip("_") if isinstance(c,tuple) else c for c in agg.columns]
    # CV is deterministic; standard deviation is zero by construction.
    agg.loc[agg.model=="CV",[f"{v}_std" for v in vals]] = 0.
    agg.to_csv(out/"test_metrics_summary.csv",index=False)
    report = []
    for (dataset,subset),g in agg.groupby(["dataset","subset"]):
        plain, sa = g[g.model=="GCN"].iloc[0],g[g.model=="SA-GCN"].iloc[0]
        row=dict(dataset=dataset, subset=subset, selected_alpha=float(sa.alpha))
        for m in ["node_rmse","edge_rmse","hf_rmse"]:
            a,b=plain[m+"_mean"],sa[m+"_mean"]
            row[m+"_improvement_pct"]=100*(a-b)/a if a else np.nan
        pair = df[(df.dataset==dataset)&(df.subset==subset)]
        plain_seeds=pair[pair.model=="GCN"].set_index("seed")
        sa_seeds=pair[pair.model=="SA-GCN"].set_index("seed")
        row["matched_seeds_meeting_criterion"]=int(((sa_seeds.node_rmse<=1.05*plain_seeds.node_rmse)&
            (sa_seeds.edge_rmse<plain_seeds.edge_rmse)&(sa_seeds.hf_rmse<plain_seeds.hf_rmse)).sum())
        row["matched_seed_count"]=len(plain_seeds)
        row["descriptive_hypothesis_criterion_met"] = bool(row["selected_alpha"]>0 and
            row["node_rmse_improvement_pct"] >= -5 and row["edge_rmse_improvement_pct"]>0 and row["hf_rmse_improvement_pct"]>0)
        report.append(row)
    pd.DataFrame(report).to_csv(out/"hypothesis_assessment.csv",index=False)
    full = agg[agg.subset=="full"]
    fig,axes = plt.subplots(1,3,figsize=(12,4.0),constrained_layout=True)
    colors=["#9aa0a6","#6b778b","#386a93","#b66c2b","#258478"]
    for ax,m,label in zip(axes,["node_rmse","edge_rmse","hf_rmse"],
                          ["Node RMSE","Relative-velocity RMSE","High-frequency RMSE"]):
        x=np.arange(len(DATASETS)); width=.15
        for j,(name,color) in enumerate(zip(MODELS,colors)):
            d=full[full.model==name].set_index("dataset").reindex(DATASETS)
            if d[m+"_mean"].isna().all(): continue
            ax.bar(x+(j-2)*width,d[m+"_mean"],width,color=color,
                   yerr=d[m+"_std"].fillna(0),capsize=2,label=name)
        ax.set_xticks(x,list(DATASETS))
        ax.set_ylabel(label+" (m/s)")
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=8,frameon=False)
    save_figure(fig,out,"test_model_comparison")
    print("\nTest results (full):")
    print(full[["dataset","model","alpha"]+[m+"_mean" for m in vals[:4]]].to_string(index=False))

def save_csv(rows,path):
    pd.DataFrame(rows).to_csv(path,index=False)

def run_self_test():
    # Numerically verify the graph geometry, normalization and exact spectral/edge energy.
    n=12
    xy=np.column_stack((np.arange(n)*4.,np.zeros(n)))
    x=np.zeros((n,18)); v=np.arange(n)*.3
    y=np.sin(np.arange(n)); m=np.ones(n,bool); m[-1]=False
    g=make_graph(1,10,x,v,y,m,np.zeros(n),xy)
    ss=supports(g)
    r=metric_row([np.zeros(n)],[g],[ss],"full")
    assert np.isclose(r["node_rmse"],np.sqrt(np.mean(y[m]**2)))
    a=graph_from_positions(xy[:,0],xy[:,1])[np.ix_(m,m)]
    L=np.diag(a.sum(1))-a
    assert np.isclose(r["edge_sse"],y[m]@L@y[m])
    # History and future mask test with actual preprocessing, distinct trajectory IDs.
    raw=pd.DataFrame([dict(vehicle=i,frame=t,x=float(i*4),y=float(2*t),speed_reported=float(i+1),
        acc_reported=0.,lane=1,session=1) for i in range(1,13) for t in range(40)])
    axes=(np.array([0.,1.]),np.array([1.,0.]),np.zeros(2),np.nan)
    gg=make_windows(raw,axes,1,1)
    assert len(gg)==10 and all(len(z.v)==12 for z in gg)
    assert all(np.allclose(z.y,0) for z in gg)
    assert np.allclose(gg[0].x[0,::3],[-20,-16,-12,-8,-4,0])
    print("PASS: exact history, masks, graph construction, spectral/edge metrics.")
    try:
        init_torch()
    except ImportError:
        print("PyTorch not installed; neural-network self-test not run.")
        return
    b=batch_graphs([g,g],torch.device("cpu"))
    e=torch.zeros(2*n)
    loss=loss_fn(e,b,0.)
    assert np.isclose(float(loss),r["node_rmse"]**2)
    assert np.isclose(float(loss_fn(e,b,1.)),r["node_rmse"]**2+r["edge_rmse"]**2,rtol=1e-5)
    for name in ("MLP","GCN","GATv2"):
        net=build_model(name,8,0.)
        pred=net(b); assert pred.shape==(2*n,) and torch.isfinite(pred).all()
        loss_fn(pred,b,1.).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    print("PASS: all PyTorch forward/backward and loss tests.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=Path("partitioned_dataset"))
    p.add_argument("--output-dir",type=Path,default=Path("section8_results"))
    p.add_argument("--datasets",nargs="+",choices=DATASETS,default=list(DATASETS))
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    p.add_argument("--epochs",type=int,default=25)
    p.add_argument("--patience",type=int,default=5)
    p.add_argument("--hidden",type=int,default=32)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--train-stride",type=int,default=5,help="in 5-Hz steps; 5 = one training graph/second; val/test use all")
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--weight-decay",type=float,default=1e-5)
    p.add_argument("--dropout",type=float,default=.1)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--limit",type=int,default=0,help="cap graphs per split for smoke test only; zero uses all")
    p.add_argument("--preprocess-only",action="store_true")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        run_self_test(); return
    if min(args.epochs,args.patience,args.hidden,args.batch_size,args.train_stride)<1 or args.limit<0 or min(args.seeds)<0 or len(set(args.seeds))!=len(args.seeds) or args.lr<=0 or args.weight_decay<0 or not 0<=args.dropout<1:
        p.error("Invalid configuration")
    config=json.loads((args.data_dir/"partition_configuration.json").read_text(encoding="utf-8"))
    if config.get("version")!=VERSION or not config.get("completed"):
        p.error("Requires completed v2.0 partition files")
    out=args.output_dir.resolve(); root=args.data_dir.resolve()
    if out==root or root in out.parents or (out.exists() and any(out.iterdir())):
        p.error("Use a new output folder outside the input data")
    device_name="none"
    if not args.preprocess_only:
        init_torch()
        device_name=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
        if device_name=="cuda" and not torch.cuda.is_available():
            p.error("CUDA is not available in installed PyTorch")
        device=torch.device(device_name)
    out.mkdir(parents=True,exist_ok=True); (out/"checkpoints").mkdir()
    manifest=pd.read_csv(root/"partition_manifest.csv")
    metadata={**vars(args),"data_dir":str(root),"output_dir":str(out),"device_used":device_name,
              "torch_version":str(torch.__version__) if torch else None,
              "source":"reported velocity; original v2 partition",
              "sampling_seconds":DT,"P":P,"H":H,"sigma_s":SIGMA_S,"sigma_d":SIGMA_D,"r_max":R_MAX,
              "min_history_nodes":MIN_N,"alphas":ALPHAS,"q_threshold":Q_THRESHOLD,"delta_threshold":DELTA_THRESHOLD,
              "input_feature_order":"six chronological triplets: s_history-s_now, d_history-d_now, v_history",
              "loss":"mean over graphs of node MSE + alpha * weighted pair-error MSE; induced labeled graph",
              "checkpoint":"minimum validation pooled node RMSE for all models",
              "alpha_selection":"mean validation node RMSE <=1.05*GCN, min mean validation edge RMSE, includes alpha=0",
              "test_metrics":"pooled node/edge/positive high mode RMSE per dataset/seed; nonextreme subset uses same predictions",
              "smoke_test":bool(args.limit or args.epochs<5 or len(args.seeds)<2),
              "manifest_sha256":hashlib.sha256((root/"partition_manifest.csv").read_bytes()).hexdigest()}
    (out/"experiment_configuration.json").write_text(json.dumps(metadata,indent=2,default=str),encoding="utf-8")
    shutil.copy2(root/"partition_manifest.csv",out/"partition_manifest.csv")
    audit=[]; axes=[]; norms=[]; records=[]; logs=[]; selections=[]; test=[]
    for dataset in args.datasets:
        print(f"\nPreparing {dataset}",flush=True)
        gg, axis_rows=load_graphs(dataset,root,manifest,args.train_stride,args.limit)
        axes.extend(axis_rows)
        mu,sd=normalize(gg)
        norms.extend(dict(dataset=dataset,feature=i,mean=m,std=s) for i,(m,s) in enumerate(zip(mu,sd)))
        audit.extend(sample_audit(dataset,p,gg[p]) for p in SPLITS)
        save_csv(audit,out/"sample_audit.csv"); save_csv(axes,out/"road_axes.csv")
        save_csv(norms,out/"training_normalization.csv")
        if args.preprocess_only:
            continue
        for seed in args.seeds:
            for name,alpha in [("MLP",0.),("GCN",0.),("GATv2",0.)]+[("SA-GCN",a) for a in ALPHAS if a>0]:
                r,rr=train_model(dataset,name,alpha,seed,gg,args,device,out)
                records.append(r); logs.extend(rr)
                save_csv(records,out/"validation_checkpoints.csv"); save_csv(logs,out/"learning_curves.csv")
        alpha, choices=select_alpha(records,dataset)
        selections.extend(choices); save_csv(selections,out/"alpha_selection.csv")
        # Test metrics are computed only after checkpoint/alpha selection is complete.
        sp=[supports(g) for g in gg["test"]]
        cv=[np.zeros(len(g.v)) for g in gg["test"]]
        for subset in ("full","nonextreme"):
            test.append(dict(dataset=dataset,model="CV",alpha=0.,seed=-1,subset=subset,
                             **metric_row(cv,gg["test"],sp,subset)))
        for seed in args.seeds:
            for name,a in [("MLP",0.),("GCN",0.),("GATv2",0.),("SA-GCN",alpha)]:
                source="GCN" if name=="SA-GCN" and a==0 else name
                rec=next(r for r in records if r["dataset"]==dataset and r["model"]==source and r["alpha"]==a and r["seed"]==seed)
                model=build_model("GCN" if name=="SA-GCN" else name,args.hidden,args.dropout).to(device)
                model.load_state_dict(torch.load(out/"checkpoints"/rec["checkpoint"],map_location=device,weights_only=True))
                pred=predict(model,gg["test"],args,device)
                for subset in ("full","nonextreme"):
                    test.append(dict(dataset=dataset,model=name,alpha=a,seed=seed,subset=subset,
                                     **metric_row(pred,gg["test"],sp,subset)))
                save_csv(test,out/"test_metrics_per_seed.csv")
        del gg,sp
        if device_name=="cuda": torch.cuda.empty_cache()
        summarize(test,selections,out)
    if args.preprocess_only:
        print("PASS: graph preprocessing complete, no models trained.")
    else:
        (out/"completed.txt").write_text("All requested datasets and seeds completed.\n",encoding="utf-8")
        if args.limit:
            print("SMOKE TEST ONLY — do not use in final report.")
    # Results ZIP excludes checkpoints (kept locally); all tables/figures included.
    import zipfile
    archive=out.with_name(out.name+"_report.zip")
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for file in sorted(out.iterdir()):
            if file.is_file(): z.write(file,file.name)
    print(f"Share this results archive: {archive}")

if __name__=="__main__":
    main()
