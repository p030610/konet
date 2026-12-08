from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch

from msync.data import MOTION_COLUMNS, Corpus, evaluation_windows, scan
from msync.evaluate import evaluate
from msync.fast import DeviceCorpus, HostCorpus
from msync.model import MotionSyncNet, ranking_loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True, help="Ditto feature root containing train/ and val/")
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--datasets", default="hdtf,voxceleb2")
    parser.add_argument("--korean-features", default="", help="feature root with train/aihub538 and dev/aihub538")
    parser.add_argument("--korean-share", type=float, default=0.5, help="share of training windows drawn from Korean")
    parser.add_argument("--korean-extra", default="", help="second Korean feature root (other cameras), train/aihub538 only")
    parser.add_argument("--korean-extra-views", default="", help="camera letters to take from --korean-extra, e.g. CG; empty = all")
    parser.add_argument("--extra", default="", help="another feature root with train/<name>, as ROOT=NAME (e.g. ../ta2-pack16=ta2)")
    parser.add_argument("--extra-share", type=float, default=0.25, help="share of training windows drawn from --extra")
    parser.add_argument("--korean-holdout", default="", help="comma-separated Korean speakers kept out of training entirely")
    parser.add_argument("--near-one", action="store_true", help="also use one-frame shifts as negatives (accurately timed data)")
    parser.add_argument("--elsewhere", type=int, default=0, help="extra negatives from other places of the same recording")
    parser.add_argument("--per-group", type=int, default=2, help="negatives per shift group (near, mid, far)")
    parser.add_argument("--tolerance", type=int, default=0,
                        help="frames by which the in-sync audio may be early/late; only shifts of 4+ frames are negatives")
    parser.add_argument("--ema", type=float, default=0.0, help="keep a running average of the weights with this decay; evaluate and save that")
    parser.add_argument("--motion", default="exp", choices=tuple(MOTION_COLUMNS),
                        help="exp = 63 expression values; full = all 265 values MotionDiT predicts")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--embed", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--batch-weight", type=float, default=0.5)
    parser.add_argument("--motion-noise", type=float, default=0.05, help="in units of each value's std")
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--eval-cap", type=int, default=48, help="max evaluation windows per segment")
    parser.add_argument("--korean-eval-cap", type=int, default=100)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--preload", action="store_true", help="hold the whole corpus on the device (needs a free GPU)")
    parser.add_argument("--seed", type=int, default=1701)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.cache, exist_ok=True)
    datasets = tuple(args.datasets.split(","))
    tag = "-".join(datasets) + ("" if args.motion == "exp" else f"-{args.motion}")

    val_segments = scan(args.features, "val", datasets)
    val_ids = {s.identity for s in val_segments}
    all_train = scan(args.features, "train", datasets)
    # The Ditto split puts some people in both train and val. Drop them from training so the
    # evaluation only contains speakers the model has never seen.
    train_segments = [s for s in all_train if s.identity not in val_ids]
    dropped = sorted({s.identity for s in all_train} & val_ids)
    korean_dev = None
    mass = None
    if args.korean_features:
        korean_train = scan(args.korean_features, "train", ("aihub538",))
        dev_segments = scan(args.korean_features, "dev", ("aihub538",))
        if not korean_train or not dev_segments:
            raise SystemExit("Korean train or dev features are missing")
        extra_tag = ""
        if args.korean_extra:
            # Recording names end in the camera letter (A = front, B..I = the other cameras).
            extra = [s for s in scan(args.korean_extra, "train", ("aihub538",))
                     if not args.korean_extra_views or s.clip[-1] in args.korean_extra_views]
            if not extra:
                raise SystemExit("no extra Korean recordings for the requested cameras")
            korean_train = korean_train + extra
            extra_tag = f"-x{args.korean_extra_views or 'all'}{len(extra)}"
        if {s.identity for s in korean_train} & {s.identity for s in dev_segments}:
            raise SystemExit("Korean train and dev share speakers")
        english_frames = sum(s.frames for s in train_segments)
        mass = {name: (1 - args.korean_share) * sum(s.frames for s in train_segments if s.dataset == name) / english_frames
                for name in datasets}
        mass["aihub538"] = args.korean_share
        if args.extra:
            root, name = args.extra.rsplit("=", 1)
            extra_train = scan(root, "train", (name,))
            if not extra_train:
                raise SystemExit(f"no training recordings under {root} for {name}")
            mass = {key: value * (1 - args.extra_share) for key, value in mass.items()}
            mass[name] = args.extra_share
            korean_train = korean_train + extra_train
            extra_tag += f"-{name}{len(extra_train)}"
        train_segments = train_segments + korean_train
        tag += f"-ko{len(korean_train)}{extra_tag}"
        korean_dev = Corpus(dev_segments, os.path.join(args.cache, f"exp-kodev{len(dev_segments)}-{args.motion}.npy"), args.motion)
    train = Corpus(train_segments, os.path.join(args.cache, f"exp-train-unseen-{tag}.npy"), args.motion)
    val = Corpus(val_segments, os.path.join(args.cache, f"exp-val-{tag}.npy"), args.motion)
    train_ids = {s.identity for s in train.segments}
    if train_ids & val_ids:
        raise SystemExit("train/val still share identities")

    # Held-out speakers stay in the loaded corpus (so one cache serves every fold) but are never drawn
    # for training and do not enter the normalisation statistics.
    holdout = {name for name in args.korean_holdout.split(",") if name}
    held_out = np.array([s.dataset == "aihub538" and s.identity in holdout for s in train.segments])
    if (holdout or args.near_one or args.elsewhere or args.tolerance) and not args.preload:
        raise SystemExit("--korean-holdout, --near-one, --elsewhere and --tolerance need --preload")
    if holdout and {s.identity for s, held in zip(train.segments, held_out) if held} != holdout:
        raise SystemExit("a held-out speaker is not in the Korean training data")
    train_ids = {s.identity for s, held in zip(train.segments, held_out) if not held}
    if train_ids & holdout:
        raise SystemExit("held-out speaker still in training")
    mean, std = train.statistics(held_out)
    model = MotionSyncNet(
        torch.from_numpy(mean), torch.from_numpy(std),
        width=args.width, depth=args.depth, embed=args.embed, dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    average = None
    if args.ema:
        average = copy.deepcopy(model).eval()
        for parameter in average.parameters():
            parameter.requires_grad_(False)
    korean_source = korean_windows = None
    if korean_dev is not None:
        if not args.preload:
            raise SystemExit("Korean training needs --preload")
        korean_source = DeviceCorpus(korean_dev, device)
        korean_windows = evaluation_windows(korean_dev, stride=4, cap=args.korean_eval_cap)
    if args.preload:
        train_source = DeviceCorpus(train, device, mass, held_out if holdout else None, args.near_one, args.tolerance)
        val_source = DeviceCorpus(val, device)
    else:
        train_source, val_source = HostCorpus(train, device, args.seed), HostCorpus(val, device, args.seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    windows = evaluation_windows(val, stride=4, cap=args.eval_cap)
    noise_scale = torch.from_numpy(std).to(device) * args.motion_noise

    # For the full-motion variant: how much of the score survives when head pose/position/scale are
    # replaced by their average, leaving only the expression values informative.
    first, last = MOTION_COLUMNS[args.motion]
    exp_first = MOTION_COLUMNS["exp"][0] - first
    mean_device = torch.from_numpy(mean).to(device)

    def hide_everything_but_expression(motion: torch.Tensor) -> torch.Tensor:
        hidden = motion.clone()
        hidden[..., :exp_first] = mean_device[:exp_first]
        return hidden

    log_path = os.path.join(args.out, "log.jsonl")

    def log(record: dict) -> None:
        record["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    log({
        "event": "start",
        "args": vars(args),
        "parameters": sum(p.numel() for p in model.parameters()),
        "dropped_from_train_because_in_val": {"identities": dropped, "segments": len(all_train) - len(train_segments)},
        "held_out": {"speakers": sorted(holdout), "segments": int(held_out.sum())},
        "train": {"segments": int((~held_out).sum()), "identities": len(train_ids),
                  "hours": sum(s.frames for s, held in zip(train.segments, held_out) if not held) / 25 / 3600,
                  "hours_by_dataset": {name: sum(s.frames for s, held in zip(train.segments, held_out) if s.dataset == name and not held) / 25 / 3600
                                       for name in sorted({s.dataset for s in train.segments})},
                  "window_share": mass},
        "korean_dev": None if korean_dev is None else {
            "segments": len(korean_dev.segments), "identities": len({s.identity for s in korean_dev.segments}),
            "hours": float(korean_dev.offsets[-1]) / 25 / 3600, "windows": len(korean_windows)},
        "val": {"segments": len(val.segments), "identities": len(val_ids), "hours": float(val.offsets[-1]) / 25 / 3600, "windows": len(windows)},
    })

    best = -1.0
    started = time.time()
    running: dict[str, float] = {}
    for step in range(1, args.steps + 1):
        progress = step / args.steps
        lr = args.lr * min(step / args.warmup, 0.5 * (1 + math.cos(math.pi * progress)) * 0.98 + 0.02)
        for group in optimizer.param_groups:
            group["lr"] = lr
        motion, audio, shifts = train_source.batch(args.batch, generator, args.per_group, args.elsewhere)
        motion = motion + torch.randn_like(motion) * noise_scale
        model.train()
        loss, stats = ranking_loss(model, motion, audio, args.batch_weight, shifts)
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if average is not None:
            with torch.no_grad():
                decay = min(args.ema, (1 + step) / (10 + step))
                for kept, new in zip(average.parameters(), model.parameters()):
                    kept.lerp_(new, 1 - decay)
        for key, value in stats.items():
            running[key] = running.get(key, 0.0) + value
        if step % 100 == 0:
            log({"event": "train", "step": step, "lr": lr, "steps_per_s": step / (time.time() - started),
                 **{key: value / 100 for key, value in running.items()}})
            running = {}
        if step % args.eval_every == 0 or step == args.steps:
            scored = model if average is None else average
            report = evaluate(scored, val_source, windows)
            if exp_first > 0:
                hidden = evaluate(scored, val_source, windows, edit=hide_everything_but_expression)
                report["expression_only_at_test_time"] = hidden["all"]
            selection = report["all"]["rank_mean_80_to_600ms"]
            if korean_source is not None:
                # With Korean in training the checkpoint is chosen on unseen Korean speakers.
                report["korean_dev"] = evaluate(scored, korean_source, korean_windows)
                selection = report["korean_dev"]["all"]["rank_mean_80_to_600ms"]
            state = {
                "architecture_id": model.architecture_id,
                "config": model.config,
                "motion": args.motion,
                "state_dict": scored.state_dict(),
                "step": step,
                "val": report,
                "args": vars(args),
            }
            torch.save(state, os.path.join(args.out, "latest.pt"))
            if selection > best:
                best = selection
                torch.save(state, os.path.join(args.out, "best.pt"))
            log({"event": "eval", "step": step, "best_selection": best, "report": report})
    log({"event": "done", "steps": args.steps, "minutes": (time.time() - started) / 60})


if __name__ == "__main__":
    main()
