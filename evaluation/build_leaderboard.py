"""Builds leaderboard/leaderboard.json from the scored entries in leaderboard/entries/*.json.

An entry is the result.json of evaluation/score_submission.py plus a "meta" block written by the organizer:
  {"meta": {"id": "...", "name": "...", "kind": "organizer" | "baseline" | "participant" | "reference", "input": "...",
            "verified": true, "date": "YYYY-MM-DD", "link": "...", "notes": "..."},
   "clips": {slug: {...}}}            or  "runs": [{slug: {...}}, ...]  (several training seeds: averaged per clip)
Ranking (since 2026-12-09) uses Sync-C as in the papers (syncnet_python): the audio may be shifted by up to +-15 frames and the
best shift is read (c_min; d_min = the smallest distance), so the numbers sit on the same line as published tables. The
stricter in-time values read at shift 0 (Sync-C@0 = c0, Sync-D@0 = d0) are kept next to them.
Aggregation (as on the challenge page): Sync-C/D, Sync-C@0/D@0 and closure are means over clips; the
fixed-offset metrics, follow and range are averaged per speaker first, then over the 5 speakers (equal weight).
Auxiliary judge (organizer-scored with evaluation/score_stablesyncnet.py, when present in the clips): ss0 (StableSyncNet
similarity at the true timing), ss_acc (share of windows above 0.5) and ss_at0 (1 when the best audio shift is 0), means
over clips; ss0 is also compared with the reference entry.
Every entry is also compared clip by clip with the reference entry (the organizer's KoNet model): mean of
(KoNet minus entry) with a bootstrap 95% interval over clips (4,000 draws) and the number of clips ahead / behind.
An entry with meta.unranked (a text giving the reason) is listed without a rank; "reference" rows are never ranked.
Sets: korean60 (leaderboard/entries -> leaderboard/leaderboard.json, the public development set), hdtf75
(leaderboard/entries-hdtf75 -> leaderboard/leaderboard-hdtf75.json, the English HDTF board) and private (the hidden
private test, the official ranking: per-clip entries stay in a folder outside the repository, given with --entries,
and only the aggregate rows are written to leaderboard/leaderboard-private.json).
Usage: python evaluation/build_leaderboard.py [--set korean60|hdtf75] [--reference konet]
       python evaluation/build_leaderboard.py --set private --entries <folder outside the repository>
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BOARD = ROOT / "leaderboard"
PLAIN = ["c_min", "d_min", "c0", "d0", "closure", "ss0", "ss_acc", "ss_at0"]
BY_SPEAKER = ["win1", "win2", "win3", "margin1", "margin2", "margin3", "random", "follow", "range"]
PAIRED = ["c_min", "d_min", "c0", "d0", "win1", "win2", "win3", "margin1", "margin2", "margin3", "random", "ss0"]


def with_dmin(clips: dict[str, dict]) -> dict[str, dict]:
    """Paper-style Sync-D (the smallest mean distance over the +-15 frame shifts) from the stored distance curve."""
    for clip in clips.values():
        if "d_min" not in clip and "curve" in clip:
            clip["d_min"] = float(min(clip["curve"]))
    return clips


def clips_of(entry: dict) -> dict[str, dict]:
    if "clips" in entry:
        return with_dmin(entry["clips"])
    runs = [with_dmin(run) for run in entry["runs"]]
    shared = set.intersection(*(set(run) for run in runs))
    out = {}
    for slug in shared:
        first = runs[0][slug]
        row = {"speaker": first["speaker"], "offset": first.get("offset", 0)}
        for key in PLAIN + BY_SPEAKER:
            values = [run[slug][key] for run in runs if key in run[slug]]
            if len(values) == len(runs):
                row[key] = float(np.mean(values))
        out[slug] = row
    return out


def summary(clips: dict[str, dict]) -> dict:
    out = {"clips": len(clips)}
    for key in PLAIN:
        values = [c[key] for c in clips.values() if key in c]
        if values:
            out[key] = round(float(np.mean(values)), 4)
    speakers = sorted({c["speaker"] for c in clips.values()})
    for key in BY_SPEAKER:
        per = [np.mean([c[key] for c in clips.values() if c["speaker"] == p and key in c]) for p in speakers
               if any(key in c for c in clips.values() if c["speaker"] == p)]
        if per:
            out[key] = round(float(np.mean(per)), 4)
    out["in_time"] = round(float(np.mean([c.get("offset", 0) == 0 for c in clips.values()])), 3)
    out["late"] = round(float(np.mean([c.get("offset", 0) for c in clips.values()])), 2)
    return out


def paired(ours: dict, theirs: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    both = sorted(set(ours) & set(theirs))
    out = {"paired_clips": len(both)}
    for key in PAIRED:
        if not all(key in ours[s] and key in theirs[s] for s in both) or not both:
            continue
        diff = np.array([ours[s][key] - theirs[s][key] for s in both])
        draws = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)]
        out[f"diff_{key}"] = [round(float(diff.mean()), 4), round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4),
                              int((diff > 0).sum()), int((diff < 0).sum())]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="konet")
    parser.add_argument("--set", default="korean60", choices=["korean60", "hdtf75", "hdtf18", "private"])
    parser.add_argument("--entries", type=Path, default=None,
                        help="entries folder outside the repository (the hidden private test keeps its per-clip entries on the grader; "
                             "only the aggregate rows are written to leaderboard/leaderboard-private.json)")
    args = parser.parse_args()
    folder, output = ("entries", "leaderboard.json") if args.set == "korean60" else (f"entries-{args.set}", f"leaderboard-{args.set}.json")
    if args.set == "private" and args.entries is None:
        raise SystemExit("--set private needs --entries <folder outside the repository>")
    entries = {}
    for path in sorted((args.entries or BOARD / folder).glob("*.json")):
        entry = json.loads(path.read_text("utf-8"))
        entries[entry["meta"]["id"]] = entry
    reference = clips_of(entries[args.reference]) if args.reference in entries else None  # paired comparisons need it
    rows = []
    for key, entry in entries.items():
        clips = clips_of(entry)
        row = {**entry["meta"], **summary(clips)}
        if "runs" in entry:
            row["runs"] = len(entry["runs"])
            row["c0_runs"] = [round(float(np.mean([c["c0"] for c in run.values()])), 3) for run in entry["runs"]]
            row["d0_runs"] = [round(float(np.mean([c["d0"] for c in run.values()])), 3) for run in entry["runs"]]
            row["c_min_runs"] = [round(float(np.mean([c["c_min"] for c in run.values()])), 3) for run in entry["runs"]]
            row["d_min_runs"] = [round(float(np.mean([c["d_min"] for c in run.values()])), 3) for run in entry["runs"]]
            if all("ss0" in c for run in entry["runs"] for c in run.values()):
                row["ss0_runs"] = [round(float(np.mean([c["ss0"] for c in run.values()])), 4) for run in entry["runs"]]
        if reference is not None and key != args.reference:
            row.update(paired(reference, clips, zlib.crc32(key.encode())))
        rows.append(row)
    ranked = sorted([r for r in rows if r["kind"] != "reference" and not r.get("unranked")], key=lambda r: -r["c_min"])  # paper-style Sync-C
    for place, row in enumerate(ranked, 1):
        row["rank"] = place
    rows = ranked + [r for r in rows if r["kind"] != "reference" and r.get("unranked")] + [r for r in rows if r["kind"] == "reference"]  # unranked: shown for reference (reason in meta.unranked)
    board = {"set": args.set, "judge": "classic SyncNet (syncnet_v2.model); ranked by Sync-C at the best audio shift (as in the papers), Sync-C@0/D@0 kept",
             "reference": args.reference, "built": time.strftime("%Y-%m-%d %H:%M"), "entries": rows}
    (BOARD / output).write_text(json.dumps(board, ensure_ascii=False, indent=1), "utf-8")
    for row in rows:
        print(f"{row.get('rank', '-'):>2}  {row['name'][:40]:40s} {row['clips']:3d} clips  Sync-C {row['c_min']:.2f}  Sync-D {row['d_min']:.2f}  (@0 {row['c0']:.2f} / {row['d0']:.2f})  80ms {100 * row.get('win2', float('nan')):.1f}%")


if __name__ == "__main__":
    main()
