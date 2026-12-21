"""Section 6: audit and characterize TGSIM and NGSIM highway graphs.
Python 3.10+. Run after create_partitions.py: python dataset_analysis.py
Only training snapshots are used for graph/spectral design diagnostics.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import json
from pathlib import Path

# Small graph eigendecompositions are faster without BLAS thread oversubscription.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.linalg import eigh

from create_partitions import DATASETS, SPLITS, COLS, VERSION, validate_partition
RAW_DT = 0.1
DT = 0.2
STEP = 2                  # original 10 Hz ticks per 5 Hz sample
P = 5                     # 6 observations, 1 s history
H = 5                     # 1 s prediction
SIGMA_S, SIGMA_D, R_MAX = 15.0, 3.7, 2.0
MIN_N = 10                # based on current graph only
COLORS = {"TGSIM": "#184c79", "I-80": "#b66c2b", "US-101": "#258478"}
TGSIM_COLS = ["id", "time", "xloc_kf", "yloc_kf", "lane_kf",
              "speed_kf", "acceleration_kf", "run_index"]
NGSIM_COLS = ["Vehicle_ID", "Frame_ID", "Global_Time", "Local_X", "Local_Y",
              "v_Vel", "v_Acc", "Lane_ID", "Location"]
plt.rcParams.update({"font.family": "serif", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "figure.dpi": 120})


def fit_axes(train, name):
    """TGSIM: fit travel direction from training-only consecutive displacements.
    NGSIM: Local_Y is longitudinal and Local_X is lateral.
    A straight axis is an approximation; inspect reported angular residuals.
    """
    if name != "TGSIM":
        return np.array([0., 1.]), np.array([1., 0.]), np.zeros(2), np.nan
    x = train[["x", "y"]].to_numpy()
    vehicle = train["vehicle"].to_numpy()
    frame = train["frame"].to_numpy()
    diff = np.diff(x, axis=0)
    mag = np.linalg.norm(diff, axis=1)
    valid = ((vehicle[1:] == vehicle[:-1]) & (np.diff(frame) == 1)
             & (mag >= 0.05) & (mag <= 7.0))
    u = diff[valid] / mag[valid, None]
    if len(u) < 30:
        raise ValueError("Too few reliable TGSIM displacements to estimate road direction.")
    direction = np.median(u, axis=0)
    if np.linalg.norm(direction) < 0.2:
        raise ValueError("Ambiguous TGSIM direction; inspect lane geometry or separate directions.")
    direction /= np.linalg.norm(direction)
    lateral = np.array([-direction[1], direction[0]])
    origin = np.median(x, axis=0)
    angle = np.degrees(np.arccos(np.clip(u @ direction, -1., 1.)))
    return direction, lateral, origin, float(np.percentile(angle, 90))


def contiguous(df):
    """Length of each consecutive 5 Hz run up to the current row."""
    arrays = df[["vehicle", "frame"]].to_numpy()
    n = len(df)
    if n == 0:
        return np.array([], dtype=int), np.array([], dtype=bool)
    cont = np.r_[False, ((arrays[1:, 0] == arrays[:-1, 0]) &
                         (arrays[1:, 1] - arrays[:-1, 1] == STEP))]
    ind = np.arange(n)
    return ind - np.maximum.accumulate(np.where(~cont, ind, 0)) + 1, cont


def graph_from_positions(s, d):
    """Anisotropic truncated Gaussian adjacency, no self-loops."""
    coords = np.column_stack((s / SIGMA_S, d / SIGMA_D))
    pairs = cKDTree(coords).query_pairs(R_MAX, output_type="ndarray")
    n = len(coords)
    A = np.zeros((n, n), dtype=float)
    if len(pairs):
        i, j = pairs.T
        r2 = ((coords[i] - coords[j]) ** 2).sum(axis=1)
        A[i, j] = A[j, i] = np.exp(-0.5 * r2)
    return A


def graph_statistics(g, spectrum):
    s, d, v = (g[c].to_numpy() for c in ["s", "d", "v"])
    A = graph_from_positions(s, d)
    n = len(v)
    degree = A.sum(axis=1)
    E = int(np.count_nonzero(np.triu(A, 1)))
    W = A.sum() / 2
    L = np.diag(degree) - A
    # Edge form avoids small floating-point negative quadratic forms.
    energy = float(np.sum(A * (v[:, None] - v[None, :])**2) / 2)
    ncomp = int(connected_components(A, directed=False, return_labels=False))
    graph = {"nodes": n, "edges": E, "total_edge_weight": W,
             "mean_degree": 2 * E / n, "mean_weighted_degree": degree.mean(),
             "density": 2 * E / (n * (n - 1)), "isolated_fraction": float((degree == 0).mean()),
             "components": ncomp, "labeled_nodes": int(g["label_ok"].sum()),
             "velocity_mean": v.mean(), "velocity_std": v.std(),
             "dirichlet_energy": energy,
             "relative_velocity_rms": np.sqrt(energy / W) if W > 0 else np.nan}
    spec = None
    if spectrum:
        eigenvalues, U = eigh(L, check_finite=False)
        eigenvalues = np.maximum(eigenvalues, 0.)
        positive = eigenvalues > max(1e-10, eigenvalues[-1] * 1e-9)
        lam = eigenvalues[positive]
        coeff2 = (U[:, positive].T @ v)**2
        q = int(np.ceil(len(lam) / 4))
        # Top quartile by index, ties retained at boundary to avoid arbitrary
        # splitting of a degenerate eigenspace.
        top = lam >= lam[-q] - max(1e-10, lam[-1] * 1e-9) if q else np.zeros(0, bool)
        total = coeff2.sum()
        spectral_energy = np.dot(lam, coeff2)
        spec = {"positive_modes": len(lam), "high_modes": int(top.sum()),
                "lambda_max": eigenvalues[-1],
                "zero_modes": int((~positive).sum()),
                "high_frequency_signal_fraction": coeff2[top].sum() / total
                if total > 1e-12 else np.nan,
                "high_frequency_dirichlet_fraction": np.dot(lam[top], coeff2[top]) / spectral_energy
                if spectral_energy > 1e-12 else np.nan,
                "spectral_identity_abs_error": abs(float(spectral_energy) - energy)}
    return graph, spec, A


def describe_values(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {k: np.nan for k in ["count", "mean", "std", "p01", "p05", "median", "p95", "p99", "min", "max"]}
    return dict(count=len(a), mean=a.mean(), std=a.std(), p01=np.percentile(a, 1),
                p05=np.percentile(a, 5), median=np.median(a), p95=np.percentile(a, 95),
                p99=np.percentile(a, 99), min=a.min(), max=a.max())


def save_figure(fig, out, stem):
    fig.tight_layout()
    fig.savefig(out / (stem + ".png"), dpi=400, bbox_inches="tight")
    fig.savefig(out / (stem + ".svg"), bbox_inches="tight")
    plt.close(fig)


def example_figure(name, session, frame, g, A, out):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    s, d, v = (g[c].to_numpy() for c in ["s", "d", "v"])
    s, d = s - s.min(), d - d.min()
    for i, j in zip(*np.where(np.triu(A, 1) > 0)):
        ax.plot([s[i], s[j]], [d[i], d[j]], color="#6e7781",
                alpha=0.2 + 0.6 * A[i, j], linewidth=0.4 + A[i, j] * 1.2, zorder=1)
    points = ax.scatter(s, d, c=v, s=24, cmap="viridis", vmin=0, vmax=30, edgecolors="black",
                        linewidths=0.35, zorder=2)
    fig.colorbar(points, ax=ax, label="Longitudinal velocity (m/s)", extend="both")
    ax.set(xlabel="Longitudinal position (m)", ylabel="Lateral position (m)",
           title=f"{name}: example training interaction graph (N = {len(g)})")
    # Axes deliberately not equal for legibility on elongated highways.
    save_figure(fig, out, f"graph_example_{name.replace('-', '_')}")


def overview_plots(graphs, spectra, samples, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    data = pd.concat(samples, ignore_index=True)
    for k, group in data.groupby("dataset"):
        for ax, column, bins in [(axes[0], "v", np.linspace(-5, 75, 70)),
                                  (axes[1], "a", np.linspace(-10, 10, 81))]:
            vals = group[column].dropna().to_numpy()
            vals = vals[(vals >= bins[0]) & (vals <= bins[-1])]
            if len(vals):
                ax.hist(vals, bins=bins, density=True, histtype="step", lw=1.5,
                        color=COLORS[k], label=k)
    axes[0].set(xlabel="Longitudinal velocity (m/s)", ylabel="Probability density")
    axes[1].set(xlabel="Acceleration (m/s²), displayed range ±10", ylabel="Probability density")
    for ax in axes:
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
    save_figure(fig, out, "training_velocity_acceleration")
    if not graphs.empty:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
        for ax, col, label in zip(axes, ["nodes", "mean_degree", "isolated_fraction"],
                                  ["Number of vehicles", "Mean unweighted degree", "Isolated node fraction"]):
            labels, vals = [], []
            for k in DATASETS:
                v = graphs.loc[graphs.dataset == k, col].dropna()
                if len(v):
                    labels.append(k); vals.append(v)
            ax.boxplot(vals, tick_labels=labels, showfliers=False)
            ax.set_ylabel(label)
            ax.grid(axis="y", alpha=0.2)
        save_figure(fig, out, "training_graph_topology")
    if not spectra.empty:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, col, label in zip(axes,
                ["high_frequency_signal_fraction", "high_frequency_dirichlet_fraction"],
                ["High-frequency fraction of nonzero-mode signal energy",
                 "High-frequency fraction of Dirichlet energy"]):
            for k, g in spectra.groupby("dataset"):
                v = g[col].dropna()
                if len(v):
                    ax.hist(v, bins=np.linspace(0, 1, 31), density=True,
                            histtype="step", lw=1.5, color=COLORS[k], label=k)
            ax.set(xlabel="Fraction", ylabel="Probability density", title=label, xlim=(0, 1))
            ax.title.set_fontsize(9)
            ax.legend(frameon=False)
            ax.grid(alpha=0.2)
        save_figure(fig, out, "training_graph_spectrum")



def read_verified_partitions(name, root, manifest):
    """Reload and independently verify the actual CSV contents, not only metadata."""
    pieces=[]
    for p in SPLITS:
        file=root/f"{name}_{p}.csv.gz"
        if not file.is_file():
            raise FileNotFoundError(f"Missing partition file: {file}")
        d=pd.read_csv(file,dtype={"session":"int64","vehicle":"int64","frame":"int64"},
                      usecols=COLS,low_memory=False)
        d["split"]=p
        pieces.append(d)
    d=pd.concat(pieces,ignore_index=True)
    del pieces
    if not np.isfinite(d[["x","y"]].to_numpy()).all():
        raise RuntimeError("Non-finite required coordinates in saved partition.")
    rules=validate_partition(name,d)
    actual=d.groupby(["session","split"]).agg(rows=("frame","size"),raw_ticks=("frame","nunique"),
            start_tick_10Hz=("frame","min"),last=("frame","max"),vehicles=("vehicle","nunique")).reset_index()
    actual["end_tick_exclusive_10Hz"]=actual["last"]+1
    actual=actual.drop(columns="last")
    expected=manifest.loc[manifest.dataset==name,actual.columns]
    keys=["session","split"]
    a=actual.sort_values(keys).reset_index(drop=True)
    e=expected.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a,e,check_dtype=False)
    return d,rules


def prepare_partition(raw,axes,velocity_source):
    """Compute causal features and exact-horizon labels inside one session/split."""
    longitudinal,lateral,origin,_=axes
    d=raw.loc[raw.frame%STEP==0].copy().sort_values(["vehicle","frame"]).reset_index(drop=True)
    xy=d[["x","y"]].to_numpy()-origin
    d["s"],d["d"]=xy@longitudinal,xy@lateral
    _,cont=contiguous(d)
    d["v_position"]=d.s.diff().where(cont)/DT
    d["v"]=d.v_position if velocity_source=="position" else d.speed_reported
    valid=np.isfinite(d.v)&d.v.between(-5,75)
    d=d.loc[valid].copy().reset_index(drop=True)
    run,cont=contiguous(d)
    d["a"]=d.v.diff().where(cont)/DT
    d["history_ok"]=run>=P+1
    # Same admissibility range for paired comparison; source-specific validity
    # is NOT inferred from the other source.
    d["v_pos_checked"]=d.v_position.where(np.isfinite(d.v_position)&d.v_position.between(-5,75))
    d["v_rep_checked"]=d.speed_reported.where(np.isfinite(d.speed_reported)&d.speed_reported.between(-5,75))
    both=d.v_pos_checked.notna()&d.v_rep_checked.notna()
    valid_pair=d.loc[both,["vehicle","frame"]]
    pair_run,_=contiguous(valid_pair)
    d["paired_history_ok"]=False
    d.loc[valid_pair.index,"paired_history_ok"]=(pair_run>=P+1)
    future=d[["vehicle","frame","v","v_pos_checked","v_rep_checked"]].rename(columns={
        "v":"v_future","v_pos_checked":"v_future_position","v_rep_checked":"v_future_reported"}).copy()
    future["frame"]-=H*STEP
    d=d.merge(future,on=["vehicle","frame"],how="left",validate="one_to_one")
    d["label_ok"]=np.isfinite(d.v_future)
    d["paired_label_ok"]=d.v_future_position.notna()&d.v_future_reported.notna()
    if len(d):
        lo,hi=int(raw.frame.min()),int(raw.frame.max())
        # History needs an additional 5-Hz position for the causal derivative.
        earliest=d.loc[d.history_ok,"frame"]-P*STEP-(STEP if velocity_source=="position" else 0)
        if len(earliest) and earliest.min()<lo:
            raise RuntimeError("Observation history crosses raw split boundary.")
        targets=d.loc[d.label_ok,"frame"]+H*STEP
        if len(targets) and targets.max()>hi:
            raise RuntimeError("Forecast target crosses raw split boundary.")
    return d,int((~valid).sum())


def induced(A,mask):
    idx=np.flatnonzero(np.asarray(mask,dtype=bool))
    return A[np.ix_(idx,idx)]


def signal_spectra(A, signals):
    """Shared eigensystem for signals on exactly the same induced graph."""
    n=len(A)
    W=float(A.sum()/2)
    result={"nodes":n,"total_edge_weight":W,"positive_modes":0,"high_modes":0}
    if n==0:
        for key in signals:
            for metric in ("node_rms","relative_rms","high_frequency_rmse","hf_signal_fraction","hf_dirichlet_fraction","dirichlet_energy","spectral_identity_abs_error"):
                result[key+"_"+metric]=np.nan
        return result
    L=np.diag(A.sum(axis=1))-A
    eigen,U=eigh(L,check_finite=False)
    eigen=np.maximum(eigen,0)
    tol=max(1e-10,float(eigen[-1])*1e-9)
    pos=eigen>tol
    lam=eigen[pos]
    npos=len(lam)
    q=int(np.ceil(npos/4))
    top=lam>=lam[-q]-tol if q else np.zeros(0,dtype=bool)
    result.update(positive_modes=npos,high_modes=int(top.sum()))
    for key,v in signals.items():
        v=np.asarray(v,dtype=float)
        if not np.isfinite(v).all():
            raise RuntimeError("Nonfinite signal on a valid spectral support.")
        c2=(U[:,pos].T@v)**2
        E=float(np.sum(A*(v[:,None]-v[None,:])**2)/2)
        se=float(np.dot(lam,c2))
        total=float(c2.sum())
        metrics={"node_rms":float(np.sqrt(np.mean(v*v))),
                 "relative_rms":np.sqrt(E/W) if W>0 else np.nan,
                 "high_frequency_rmse":np.sqrt(c2[top].mean()) if top.any() else np.nan,
                 "hf_signal_fraction":c2[top].sum()/total if total>1e-12 else np.nan,
                 "hf_dirichlet_fraction":float(np.dot(lam[top],c2[top]))/se if se>1e-12 else np.nan,
                 "dirichlet_energy":E,"spectral_identity_abs_error":abs(se-E)}
        result.update({key+"_"+k:x for k,x in metrics.items()})
    return result


def target_and_paired(g,A):
    """Primary target/CV and matched-source state/target diagnostics.
    Future availability selects only evaluation support, never input adjacency.
    """
    label=g.label_ok.to_numpy(dtype=bool)
    gg=g.loc[label]
    target=signal_spectra(induced(A,label),{"delta_v":(gg.v_future-gg.v).to_numpy(),
                                           "future_v":gg.v_future.to_numpy()})
    paired=g.paired_history_ok.to_numpy(dtype=bool)
    pp=g.loc[paired]
    state=signal_spectra(induced(A,paired),{"position":pp.v_pos_checked.to_numpy(),
                                         "reported":pp.v_rep_checked.to_numpy(),
                                         "difference":(pp.v_pos_checked-pp.v_rep_checked).to_numpy()})
    simultaneous=paired&g.paired_label_ok.to_numpy(dtype=bool)
    qq=g.loc[simultaneous]
    dp=(qq.v_future_position-qq.v_pos_checked).to_numpy()
    dr=(qq.v_future_reported-qq.v_rep_checked).to_numpy()
    delta=signal_spectra(induced(A,simultaneous),{"position":dp,"reported":dr,
                                                "difference":dp-dr})
    return target,{**{"state_"+k:v for k,v in state.items()},
                   **{"target_"+k:v for k,v in delta.items()}}


def lane_diagnostics(name,session,raw,axes):
    """TGSIM training-only local lane medians and adjacent-lane separation.
    Observations are grouped by 20 m longitudinal bins; no geometry is refitted.
    """
    if name!="TGSIM" or raw.empty:
        return []
    longitudinal,lateral,origin,_=axes
    xy=raw[["x","y"]].to_numpy()-origin
    b=pd.DataFrame({"s":xy@longitudinal,"d":xy@lateral,"lane":raw.lane.to_numpy()})
    b=b[np.isfinite(b.lane)].copy()
    b["longitudinal_bin_m"]=20*np.floor(b.s/20)
    m=b.groupby(["longitudinal_bin_m","lane"]).agg(observations=("d","size"),
                        lateral_median_m=("d","median"),lateral_p05_m=("d",lambda v:v.quantile(.05)),
                        lateral_p95_m=("d",lambda v:v.quantile(.95))).reset_index()
    m=m[m.observations>=30].copy()
    n=m[["longitudinal_bin_m","lane","lateral_median_m","observations"]].rename(
        columns={"lateral_median_m":"next_lane_lateral_median_m","observations":"next_lane_observations"})
    n["lane"]-=1
    m=m.merge(n,on=["longitudinal_bin_m","lane"],how="left")
    m["signed_adjacent_lane_separation_m"]=m.next_lane_lateral_median_m-m.lateral_median_m
    m["adjacent_lane_separation_m"]=m.signed_adjacent_lane_separation_m.abs()
    m["dataset"]=name
    m["session"]=session
    return m.to_dict("records")


def run_dataset(name,root,manifest,args,out,rng):
    df,verified_ranges=read_verified_partitions(name,root,manifest)
    graph_rows=[];spec_rows=[];target_rows=[];paired_rows=[];part_rows=[]
    quality_rows=[];dynamics_rows=[];plot_samples=[];lane_rows=[];cv_rows=[]
    pooled_dynamics={}; examples={}
    for session,raw in df.groupby("session",sort=True):
        raw=raw.sort_values(["vehicle","frame"])
        frames=raw.frame.to_numpy();vehicles=raw.vehicle.to_numpy()
        gaps=np.diff(frames)[vehicles[1:]==vehicles[:-1]]
        train_raw=raw.loc[raw.split=="train"]
        axes=fit_axes(train_raw,name)
        direction,_,_,angle=axes
        quality_rows.append({"dataset":name,"session":session,"rows":len(raw),
            "vehicles":raw.vehicle.nunique(),"distinct_lane_ids":raw.lane.nunique(),
            "duration_seconds":(frames.max()-frames.min())*RAW_DT,
            "unique_raw_frames":raw.frame.nunique(),
            "consecutive_0p1s_fraction":float((gaps==1).mean()) if len(gaps) else np.nan,
            "scene_missing_raw_frames":int(frames.max()-frames.min()+1-raw.frame.nunique()),
            "road_axis_x":direction[0],"road_axis_y":direction[1],"road_direction_p90_error_deg":angle})
        lane_rows.extend(lane_diagnostics(name,session,train_raw,axes))
        for part in SPLITS:
            subset=raw.loc[raw.split==part]
            if subset.empty:
                continue
            lo,hi=int(subset.frame.min()),int(subset.frame.max())+1
            d,rejected=prepare_partition(subset,axes,args.velocity_source)
            eligible=d[d.history_ok].copy()
            counts=eligible.groupby("frame").agg(N=("vehicle","size"),n=("label_ok","sum"))
            windows=counts[counts.N>=MIN_N]
            part_rows.append({"dataset":name,"session":session,"split":part,
                "start_tick_10Hz":lo,"end_tick_exclusive_10Hz":hi,"raw_rows":len(subset),
                "rejected_velocity_rows":rejected,"valid_5Hz_rows":len(d),
                "history_eligible_nodes":len(eligible),"candidate_windows_N_ge_10":len(windows),
                "usable_windows_n_ge_1":int((windows.n>=1).sum()),"windows_n_ge_10":int((windows.n>=10).sum()),
                "labeled_nodes_in_usable_windows":int(windows.n.sum()),
                "median_N":windows.N.median(),"median_n":windows.n.median()})
            if part!="train":
                continue
            for metric,values in {
                "longitudinal_velocity_m_s":d.v,
                "longitudinal_acceleration_m_s2":d.a,
                "reported_speed_m_s":d.speed_reported,
                "reported_acceleration_m_s2":d.acc_reported,
                "position_reported_absolute_difference_m_s":(d.v_position-d.speed_reported).abs(),
                "position_minus_reported_m_s":d.v_position-d.speed_reported,
                "velocity_change_1s_m_s":eligible.v_future-eligible.v,
            }.items():
                values=np.asarray(values,dtype=float)
                pooled_dynamics.setdefault(metric,[]).append(values)
                dynamics_rows.append({"dataset":name,"session":session,"scope":"session","metric":metric,**describe_values(values)})
            a=d.a.dropna().to_numpy()
            extreme=(np.abs(a)>10).astype(float)
            pooled_dynamics.setdefault("acceleration_abs_gt_10_indicator",[]).append(extreme)
            dynamics_rows.append({"dataset":name,"session":session,"scope":"session",
                "metric":"acceleration_abs_gt_10_indicator",**describe_values(extreme)})
            # Exact pooled training CV node RMSE over all eligible windows,
            # not only spectrally sampled graphs.
            labeled=eligible[eligible.frame.isin(windows.index)&eligible.label_ok]
            e=(labeled.v_future-labeled.v).to_numpy(dtype=float)
            cv_rows.append({"dataset":name,"session":session,"scope":"session","labeled_nodes":len(e),
                            "sum_squared_error":float(e@e),"velocity_rmse":np.sqrt(np.mean(e*e)) if len(e) else np.nan})
            sample=d[["v","a"]].sample(min(len(d),60000),random_state=int(rng.integers(2**31)))
            sample["dataset"]=name;plot_samples.append(sample)
            stride=args.graph_stride_steps*STEP
            spectral_stride=args.spectral_stride_steps*STEP
            start=lo+(-lo%STEP)
            sample_frames=windows.index[(windows.index-start)%stride==0]
            selected=eligible[eligible.frame.isin(sample_frames)]
            for frame,g in selected.groupby("frame",sort=True):
                do_spectrum=(int(frame)-start)%spectral_stride==0
                gr,sp,A=graph_statistics(g,do_spectrum)
                key={"dataset":name,"session":session,"frame":int(frame)}
                graph_rows.append({**key,**gr})
                if sp is not None:
                    spec_rows.append({**key,**sp})
                    tar,pair=target_and_paired(g,A)
                    target_rows.append({**key,**tar})
                    paired_rows.append({**key,**pair})
                # Retain just one example per graph size for median-size plot.
                if gr["edges"]>0 and len(g) not in examples:
                    examples[len(g)]=(session,frame,g[["s","d","v"]].copy())
        print(f"  Session {session}: verified {len(raw):,} retained observations",flush=True)
    if examples and graph_rows:
        target_size=float(np.median([r["nodes"] for r in graph_rows]))
        chosen=min(examples,key=lambda n:abs(n-target_size))
        session,frame,g=examples[chosen]
        example_figure(name,session,frame,g,graph_from_positions(g.s,g.d),out)
    for metric,chunks in pooled_dynamics.items():
        dynamics_rows.append({"dataset":name,"session":"ALL","scope":"dataset","metric":metric,
                              **describe_values(np.concatenate(chunks))})
    count=sum(x["labeled_nodes"] for x in cv_rows); sse=sum(x["sum_squared_error"] for x in cv_rows)
    cv_rows.append({"dataset":name,"session":"ALL","scope":"dataset","labeled_nodes":count,
                    "sum_squared_error":sse,"velocity_rmse":np.sqrt(sse/count) if count else np.nan})
    return {"session_quality":quality_rows,"partition_summary":part_rows,"training_dynamics":dynamics_rows,
            "training_graph_statistics":graph_rows,"training_spectral_statistics":spec_rows,
            "training_target_spectral_statistics":target_rows,"training_paired_spectral_statistics":paired_rows,
            "training_lane_geometry":lane_rows,"training_cv_baseline":cv_rows,
            "verified_partition_time_ranges":verified_ranges},plot_samples


def paired_figures(paired,targets,lane,out):
    if not paired.empty:
        fig,axs=plt.subplots(2,2,figsize=(10,7))
        for ax,(scope,metric,title) in zip(axs.ravel(),[
            ("state","hf_signal_fraction","Current velocity: high-band signal energy"),
            ("state","hf_dirichlet_fraction","Current velocity: high-band Dirichlet energy"),
            ("target","hf_signal_fraction","Velocity change: high-band signal energy"),
            ("target","hf_dirichlet_fraction","Velocity change: high-band Dirichlet energy")]):
            for j,name in enumerate(DATASETS):
                m=paired.loc[paired.dataset==name]
                x=m[f"{scope}_position_{metric}"];y=m[f"{scope}_reported_{metric}"]
                good=x.notna()&y.notna()
                if good.any():
                    ax.scatter(x[good],y[good],s=7,alpha=.35,color=COLORS[name],label=name)
            ax.plot([0,1],[0,1],color="black",linestyle="--",linewidth=.9)
            ax.set(xlim=(0,1),ylim=(0,1),xlabel="Position-derived fraction",ylabel="Reported-velocity fraction",title=title)
            ax.title.set_fontsize(10); ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.15)
        save_figure(fig,out,"training_paired_velocity_spectral_comparison")
    if not targets.empty:
        fig,axs=plt.subplots(1,2,figsize=(9,4))
        for ax,col,title in zip(axs,["delta_v_hf_signal_fraction","delta_v_hf_dirichlet_fraction"],
                               ["Velocity change: high-band signal energy","Velocity change: high-band Dirichlet energy"]):
            for name,g in targets.groupby("dataset"):
                v=g[col].dropna()
                if len(v):
                    ax.hist(v,bins=np.linspace(0,1,31),density=True,histtype="step",lw=1.5,color=COLORS[name],label=name)
            ax.set(xlabel="Fraction",ylabel="Probability density",title=title,xlim=(0,1))
            ax.title.set_fontsize(10);ax.legend(frameon=False);ax.grid(alpha=.2)
        save_figure(fig,out,"training_velocity_change_spectrum")
    if not lane.empty:
        sessions=list(lane.session.unique())
        fig,axs=plt.subplots(int(np.ceil(len(sessions)/2)),2,figsize=(10,3*int(np.ceil(len(sessions)/2))),squeeze=False)
        for ax,session in zip(axs.ravel(),sessions):
            g=lane[lane.session==session]
            for k,t in g.groupby("lane"):
                ax.plot(t.longitudinal_bin_m+10,t.lateral_median_m,".-",ms=3,lw=1,label=f"Lane {k:g}")
            ax.set(title=f"TGSIM run {session}",xlabel="Longitudinal coordinate (m)",ylabel="Median lateral coordinate (m)")
            ax.legend(frameon=False,fontsize=7,ncol=2);ax.grid(alpha=.15)
        for ax in axs.ravel()[len(sessions):]:
            ax.axis("off")
        save_figure(fig,out,"training_tgsim_lane_geometry")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=Path("partitioned_dataset"))
    parser.add_argument("--output-dir",type=Path,default=Path("section6_results_v2"))
    parser.add_argument("--velocity-source",choices=["position","reported"],default="position",
                        help="Primary target; matched-source diagnostics always analyze both.")
    parser.add_argument("--graph-stride-steps",type=int,default=5)
    parser.add_argument("--spectral-stride-steps",type=int,default=25)
    args=parser.parse_args()
    if args.graph_stride_steps<1 or args.spectral_stride_steps<1 or args.spectral_stride_steps%args.graph_stride_steps:
        parser.error("Spectral stride must be a positive multiple of graph stride.")
    root=args.data_dir
    if not (root/"partition_configuration.json").is_file():
        parser.error("Missing verified partition folder. Run create_partitions.py first.")
    config=json.loads((root/"partition_configuration.json").read_text(encoding="utf-8"))
    if config.get("version")!=VERSION or not config.get("completed"):
        parser.error("Partition version or completion marker is invalid.")
    if args.output_dir.resolve()==root.resolve() or root.resolve() in args.output_dir.resolve().parents:
        parser.error("Results folder must be outside the partition data directory.")
    out=args.output_dir
    if out.exists() and any(out.iterdir()):
        parser.error("Output folder is not empty; choose a new --output-dir.")
    out.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(root/"partition_manifest.csv")
    rng=np.random.default_rng(42)
    allrows={};samples=[]
    for name in DATASETS:
        print(f"Verifying and analyzing {name}",flush=True)
        rows,p=run_dataset(name,root,manifest,args,out,rng)
        for k,v in rows.items():
            allrows.setdefault(k,[]).extend(v)
        samples.extend(p)
    tables={k:pd.DataFrame(v) for k,v in allrows.items()}
    for k,v in tables.items():
        v.to_csv(out/(k+".csv"),index=False)
    for file in ("dataset_audit.csv","original_session_quality.csv","original_session_overlap.csv",
                 "overlap_removals.csv","partition_manifest.csv","partition_time_ranges.csv","partition_configuration.json"):
        shutil.copy2(root/file,out/file)
    # Cross-check row accounting on independently re-read partitions.
    audit=pd.read_csv(out/"dataset_audit.csv")
    counts=tables["partition_summary"].groupby("dataset").raw_rows.sum()
    for row in audit.itertuples():
        if int(counts.loc[row.dataset])!=int(row.retained_rows_after_overlap):
            raise RuntimeError("Retained-row accounting mismatch.")
    graphs=tables["training_graph_statistics"];spectra=tables["training_spectral_statistics"]
    targets=tables["training_target_spectral_statistics"];paired=tables["training_paired_spectral_statistics"]
    lane=tables["training_lane_geometry"]
    summary=[]
    for typ,table in [("graph",graphs),("spectrum",spectra),("prediction_target",targets),("paired_sources",paired)]:
        if table.empty: continue
        for name,g in table.groupby("dataset"):
            for col in table.columns:
                if col not in ("dataset","session","frame"):
                    summary.append({"dataset":name,"type":typ,"metric":col,**describe_values(g[col])})
    pd.DataFrame(summary).to_csv(out/"training_graph_spectral_summary.csv",index=False)
    if samples:
        overview_plots(graphs,spectra,samples,out)
    paired_figures(paired,targets,lane,out)
    (out/"analysis_configuration.txt").write_text(
        f"Version: {VERSION}\nPrimary velocity source: {args.velocity_source}\n"
        f"Sampling {DT} s; P={P}; H={H}; minimum current nodes={MIN_N}\n"
        f"Graph: sigma_s={SIGMA_S}, sigma_d={SIGMA_D}, r_max={R_MAX}\n"
        f"Graph stride: {args.graph_stride_steps*DT:g} s; spectral stride: {args.spectral_stride_steps*DT:g} s\n"
        "NGSIM: unique absolute timestamp ownership and global chronological 70/15/15 per dataset.\n"
        "TGSIM: chronological 70/15/15 within each run.\n"
        "Actual partition CSVs revalidated for duplicate keys, timestamp exclusivity, chronological order, row counts, and window boundaries.\n"
        "Only training data used for velocity distributions, graph design, spectral diagnostics and CV baseline.\n"
        "Position velocity uses causal 0.2 s longitudinal difference; reported speed is a proxy.\n"
        "Velocity filter: [-5,75] m/s, acceleration not clipped.\n"
        "Matched position/reported comparison uses common history and common target support, identical induced Laplacian per comparison.\n"
        "Targets: velocity changes and future velocity on current induced labeled graph.\n"
        "Highest quartile of positive modes includes boundary ties. Edge-free or zero-energy fractions are undefined (NaN).\n"
        "Representative graph: closest retained example to median graph size; fixed 0–30 m/s color scale.\n",
        encoding="utf-8")
    (out/"partition_verification.txt").write_text(
        "PASS: All actual partition CSVs match the manifest.\n"
        "PASS: No duplicate session-vehicle-frame keys.\n"
        "PASS: NGSIM each absolute timestamp belongs to exactly one recording and one partition.\n"
        "PASS: Chronologically separated NGSIM partitions (and within each TGSIM run).\n"
        "PASS: Observation history and forecast targets remain inside each session/partition.\n"
        "PASS: Retained-row accounting matches original partition audit.\n",encoding="utf-8")
    print("\nVerified window counts:")
    print(tables["partition_summary"].groupby(["dataset","split"])[["usable_windows_n_ge_1","labeled_nodes_in_usable_windows"]].sum().to_string())
    print("\nTraining CV baseline:")
    print(tables["training_cv_baseline"].query("scope == 'dataset'").to_string(index=False))
    zip_path=shutil.make_archive(str(out.resolve()),"zip",root_dir=out)
    print(f"\nPASS: Partition verification complete. Share results archive: {zip_path}")

if __name__=="__main__":
    main()
