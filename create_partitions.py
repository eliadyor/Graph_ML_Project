"""Create leakage-safe chronological partitions from the three original CSVs.

Run from project root: python create_partitions.py
Inputs are read only; output is a new folder with compressed CSVs and audits.
No ML features, velocities, or future labels are used to assign partitions.
"""
from __future__ import annotations
import argparse
import re
from pathlib import Path
import json
import numpy as np
import pandas as pd

DATASETS = ("TGSIM", "I-80", "US-101")
SPLITS = ("train", "validation", "test")
RAW_DT = 0.1
COLS = ["session", "vehicle", "frame", "x", "y", "lane", "speed_reported", "acc_reported"]
TGSIM_COLS = ["id", "time", "xloc_kf", "yloc_kf", "lane_kf", "speed_kf", "acceleration_kf", "run_index"]
NGSIM_COLS = ["Vehicle_ID", "Frame_ID", "Global_Time", "Local_X", "Local_Y", "v_Vel", "v_Acc", "Lane_ID", "Location"]
EXPECTED_ROWS = {"TGSIM": 4023022, "I-80": 4566387, "US-101": 4802933}
VERSION = "2.0"

def discover(root):
    found = {k: [] for k in DATASETS}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".csv":
            continue
        name = re.sub(r"[^a-z0-9]", "", path.stem.lower())
        matches = [k for k, tokens in {"TGSIM": ("tgsim", "tgsmi"), "I-80": ("i80",),
                   "US-101": ("us101",)}.items() if any(t in name for t in tokens)]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous dataset filename: {path}")
        if matches:
            found[matches[0]].append(path)
    for name, files in found.items():
        if len(files) != 1:
            raise ValueError(f"Expected exactly ONE original CSV for {name}; found {len(files)}: {files}")
    return found

def read_dataset(name, paths):
    """Read only relevant columns, normalize units, preserve session identity."""
    raw_count = 0
    bad_count = 0
    frames = []
    is_tg = name == "TGSIM"
    cols = TGSIM_COLS if is_tg else NGSIM_COLS
    for path in paths:
        print(f"  Reading {path.name}", flush=True)
        df = pd.read_csv(path, usecols=cols, thousands=",", low_memory=False,
                         encoding="utf-8-sig")
        raw_count += len(df)
        if not is_tg:
            locations = set(df["Location"].dropna().astype(str).str.strip().str.lower())
            if locations != {name.lower()}:
                raise ValueError(f"{path.name}: unexpected Location values {locations}")
        for col in cols:
            if col != "Location":
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if is_tg:
            d = df.rename(columns={"id": "vehicle", "run_index": "session",
                                   "xloc_kf": "x", "yloc_kf": "y",
                                   "lane_kf": "lane", "speed_kf": "speed_reported",
                                   "acceleration_kf": "acc_reported"})
            clock = d["time"].to_numpy(dtype=float)
            tick = np.round(clock / RAW_DT)
            good_clock = np.abs(clock - tick * RAW_DT) <= 0.02
            d["frame"] = tick
        else:
            d = df.rename(columns={"Vehicle_ID": "vehicle", "Local_X": "x",
                                   "Local_Y": "y", "Lane_ID": "lane",
                                   "v_Vel": "speed_reported", "v_Acc": "acc_reported"})
            clock = d["Global_Time"].to_numpy(dtype=float)
            tick = np.round(clock / 100.0)
            good_clock = np.abs(clock - tick * 100.0) <= 2.0
            # Vehicle IDs may repeat across 15-minute recording periods.
            d["session"] = tick - d["Frame_ID"]
            d["frame"] = tick
            d[["x", "y", "speed_reported", "acc_reported"]] *= 0.3048
        keep = ["session", "vehicle", "frame", "x", "y", "lane",
                "speed_reported", "acc_reported"]
        d = d[keep]
        required = d[["session", "vehicle", "frame", "x", "y"]].to_numpy(dtype=float)
        good = good_clock & np.isfinite(required).all(axis=1)
        good &= (required[:, :3] == np.round(required[:, :3])).all(axis=1)
        bad_count += int((~good).sum())
        d = d.loc[good].copy()
        for k in ("session", "vehicle", "frame"):
            d[k] = d[k].astype("int64")
        frames.append(d)
        del df, d
    if not frames:
        raise ValueError(f"No files for {name}")
    d = pd.concat(frames, ignore_index=True)
    del frames
    # Duplicates in analysis fields: exact duplicates first; discard ambiguous keys.
    before = len(d)
    d = d.drop_duplicates()
    duplicates = before - len(d)
    conflict = d.duplicated(["session", "vehicle", "frame"], keep=False)
    n_conflicts = int(conflict.sum())
    d = d.loc[~conflict].sort_values(["session", "vehicle", "frame"])
    audit = {"dataset": name, "csv_parts": len(paths), "raw_rows": raw_count,
             "invalid_required_rows": bad_count, "duplicate_analysis_rows": duplicates,
             "conflicting_key_rows_removed": n_conflicts, "clean_rows": len(d),
             "sessions": d["session"].nunique(),
             "session_vehicle_pairs": len(d[["session", "vehicle"]].drop_duplicates()),
             "missing_reported_speed": int((~np.isfinite(d["speed_reported"])).sum())}
    return d, audit


def split_bounds(frames):
    """Chronological 70/15/15 by elapsed time within a recording."""
    first, last = int(frames.min()), int(frames.max())
    length = last - first + 1
    a = first + int(0.70 * length)
    b = first + int(0.85 * length)
    return {"train": (first, a), "validation": (a, b), "test": (b, last + 1)}


def unique_tick_bounds(ticks):
    """70/15/15 split by COUNT of unique recorded ticks (not unrecorded gaps)."""
    ticks = np.unique(ticks)
    n = len(ticks)
    a, b = int(0.70*n), int(0.85*n)
    if not 0 < a < b < n:
        raise ValueError("Insufficient timestamps to define three nonempty splits.")
    return { "train": (int(ticks[0]), int(ticks[a])),
             "validation": (int(ticks[a]), int(ticks[b])),
             "test": (int(ticks[b]), int(ticks[-1])+1) }

def original_session_quality(name, d):
    rows = []
    for session, g in d.groupby("session", sort=True):
        g = g.sort_values(["vehicle","frame"])
        f, v = g.frame.to_numpy(), g.vehicle.to_numpy()
        gaps = np.diff(f)[v[1:] == v[:-1]]
        rows.append(dict(dataset=name,session=int(session),rows=len(g),vehicles=g.vehicle.nunique(),
                         distinct_lane_ids=g.lane.nunique(),start_tick=int(f.min()),
                         end_tick_exclusive=int(f.max())+1,unique_raw_frames=g.frame.nunique(),
                         duration_seconds=(f.max()-f.min())*RAW_DT,
                         scene_missing_raw_frames=int(f.max()-f.min()+1-g.frame.nunique()),
                         consecutive_0p1s_fraction=float((gaps==1).mean()) if len(gaps) else np.nan))
    return rows

def remove_overlaps(name, d):
    """For NGSIM keep one recording per absolute timestamp.
    Earliest-starting recording wins; preserve its entire scene. Never join
    vehicles across recordings, even if their numeric IDs are the same.
    """
    before = d.groupby("session").size()
    stamps = d[["session","frame"]].drop_duplicates()
    starts = stamps.groupby("session").frame.min().sort_values()
    starts = starts.reset_index().sort_values(["frame","session"])
    rank = {int(s): i for i,s in enumerate(starts.session)}
    stamps["priority"] = stamps.session.map(rank)
    groups = {int(s): np.sort(g.frame.to_numpy()) for s,g in stamps.groupby("session")}
    overlaps=[]
    sessions = list(groups)
    for i,s in enumerate(sessions):
        for t in sessions[i+1:]:
            common = np.intersect1d(groups[s],groups[t])
            overlaps.append(dict(dataset=name,session_a=s,session_b=t,
                                 shared_raw_ticks=len(common),shared_observed_seconds=len(common)*RAW_DT))
    owners = stamps.sort_values(["frame","priority"]).drop_duplicates("frame",keep="first")
    owner = owners.set_index("frame").session
    keep = d.session.to_numpy() == d.frame.map(owner).to_numpy()
    retained = d.loc[keep].copy()
    after = retained.groupby("session").size()
    removals=[dict(dataset=name,session=int(s),clean_rows_before_overlap=int(n),
                   rows_retained=int(after.get(s,0)),overlap_rows_removed=int(n-after.get(s,0)))
              for s,n in before.items()]
    return retained, overlaps, removals

def assign_partitions(name, d):
    """Return per-row split labels and boundary manifest from actual timestamps."""
    d = d.copy()
    d["split"] = ""
    if name == "TGSIM":
        for session,x in d.groupby("session",sort=True):
            # TGSIM times are run-relative and cannot be compared globally.
            bounds=unique_tick_bounds(x.frame.to_numpy())
            for p,(lo,hi) in bounds.items():
                d.loc[(d.session==session)&d.frame.ge(lo)&d.frame.lt(hi),"split"]=p
    else:
        bounds=unique_tick_bounds(d.frame.to_numpy())
        for p,(lo,hi) in bounds.items():
            d.loc[d.frame.ge(lo)&d.frame.lt(hi),"split"]=p
    if not d.split.isin(SPLITS).all():
        raise RuntimeError("Unassigned observations.")
    return d

def validate_partition(name,d):
    """Verify ownership of each raw frame and globally ordered NGSIM splits."""
    if d.duplicated(["session","vehicle","frame"]).any():
        raise RuntimeError("Duplicate vehicle keys after cleaning.")
    if set(d.split.unique()) != set(SPLITS):
        raise RuntimeError("Missing one or more requested partitions.")
    keys=["session","frame"] if name=="TGSIM" else ["frame"]
    unique=d[["session","frame","split"]].drop_duplicates()
    if unique.duplicated(keys).any():
        raise RuntimeError("A raw scene timestamp belongs to multiple sessions or splits.")
    ranges = []
    groups=d.groupby("session",sort=True) if name=="TGSIM" else [(None,d)]
    for session,g in groups:
        last=None
        for split in SPLITS:
            f=g.loc[g.split==split,"frame"]
            if f.empty:
                raise RuntimeError(f"{name}/{session}/{split} has no raw observations.")
            if last is not None and f.min() <= last:
                raise RuntimeError("Partitions overlap or are not chronological.")
            last=f.max()
            ranges.append(dict(dataset=name,session="ALL" if session is None else str(session),
                               split=split,start_tick=int(f.min()),end_tick_exclusive=int(f.max())+1,
                               unique_raw_ticks=f.nunique(),raw_rows=len(f)))
    return ranges

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",type=Path,default=Path("original_dataset"))
    parser.add_argument("--output-dir",type=Path,default=Path("partitioned_dataset"))
    args=parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"Missing input folder: {args.input_dir}")
    if args.output_dir.resolve()==args.input_dir.resolve() or args.input_dir.resolve() in args.output_dir.resolve().parents:
        parser.error("Output directory must be outside the original data directory.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Output directory is not empty. Choose a new --output-dir.")
    paths=discover(args.input_dir)
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    audits=[]; quality=[]; overlap=[]; removals=[]; manifest=[]; ranges=[]
    for name,files in paths.items():
        print(f"Partitioning {name}",flush=True)
        d,audit=read_dataset(name,files)
        audit["expected_previous_full_raw_rows"]=EXPECTED_ROWS[name]
        audit["matches_previous_full_audit"]=audit["raw_rows"]==EXPECTED_ROWS[name]
        if not audit["matches_previous_full_audit"]:
            print(f"  NOTE: raw row count {audit['raw_rows']:,} differs from previous full audit {EXPECTED_ROWS[name]:,}. Check input.",flush=True)
        quality.extend(original_session_quality(name,d))
        if name!="TGSIM":
            d,pairs,removed=remove_overlaps(name,d)
            overlap.extend(pairs);removals.extend(removed)
            audit["overlap_rows_removed"]=int(sum(x["overlap_rows_removed"] for x in removed))
        else:
            audit["overlap_rows_removed"]=0
            removals.extend(dict(dataset=name,session=int(s),clean_rows_before_overlap=int(n),
                                 rows_retained=int(n),overlap_rows_removed=0)
                            for s,n in d.groupby("session").size().items())
        audit["retained_rows_after_overlap"]=len(d)
        audits.append(audit)
        d=assign_partitions(name,d)
        ranges.extend(validate_partition(name,d))
        for part in SPLITS:
            sel=d.loc[d.split==part,COLS].sort_values(["session","vehicle","frame"])
            filename=f"{name}_{part}.csv.gz"
            print(f"  {part}: {len(sel):,} rows -> {filename}",flush=True)
            for s,g in sel.groupby("session"):
                manifest.append(dict(dataset=name,session=int(s),split=part,filename=filename,
                                     start_tick_10Hz=int(g.frame.min()),end_tick_exclusive_10Hz=int(g.frame.max())+1,
                                     rows=len(g),raw_ticks=g.frame.nunique(),vehicles=g.vehicle.nunique()))
            sel.to_csv(out/filename,index=False,compression={"method":"gzip","compresslevel":1})
            del sel
        del d
    pd.DataFrame(audits).to_csv(out/"dataset_audit.csv",index=False)
    pd.DataFrame(quality).to_csv(out/"original_session_quality.csv",index=False)
    pd.DataFrame(overlap).to_csv(out/"original_session_overlap.csv",index=False)
    pd.DataFrame(removals).to_csv(out/"overlap_removals.csv",index=False)
    pd.DataFrame(manifest).to_csv(out/"partition_manifest.csv",index=False)
    pd.DataFrame(ranges).to_csv(out/"partition_time_ranges.csv",index=False)
    (out/"partition_configuration.json").write_text(json.dumps({
        "version":VERSION,"dataset_names":list(DATASETS),"splits":list(SPLITS),
        "input_files":{k:str(v[0].name) for k,v in paths.items()},
        "clock":"10 Hz integer ticks; NGSIM absolute Global_Time / 100; TGSIM run-relative",
        "ngsim_overlap":"one session per actual absolute tick; earliest recording start wins",
        "ngsim_split":"global chronological unique retained ticks, 70/15/15 per dataset",
        "tgsim_split":"chronological unique ticks within each run, 70/15/15",
        "units":"SI; NGSIM x=Local_X lateral, y=Local_Y longitudinal; TGSIM x/y unrotated",
        "completed":True},indent=2),encoding="utf-8")
    print("\nPartition audit:")
    print(pd.DataFrame(audits)[["dataset","raw_rows","clean_rows","overlap_rows_removed","retained_rows_after_overlap"]].to_string(index=False))
    print(f"\nCompleted. Partition files and audit reports: {out.resolve()}")
    print("Next: python dataset_analysis.py --data-dir "+str(out))

if __name__=="__main__":
    main()
