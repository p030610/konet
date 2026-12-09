"""Render Korean clips with one set of MotionDiT weights, the same way as the existing E350 QA render
(Ditto's inference render.py): official Ditto inference code, fixed head pose
taken from the source picture (only expression is driven), neutral emotion, 50 steps, guidance 2, seed 1701.
Only the weights file differs between runs, and every clip starts from the same random state.

Environment RELATIVE_D=0 uses the predicted expression values as they are (absolute) instead of adding their
change since the first predicted frame to the source picture's expression (relative, the default and the E350 QA way).

Usage: render_ko.py <weights .pt> <input folder with cases.json and input/<slug>/{audio.wav,source.png}> <out folder> [shard/of]
"""
import json
import os
import random
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

DITTO = Path(os.environ.get("DITTO_ROOT", "ditto"))  # a local copy of the Ditto code and models also works
sys.dont_write_bytecode = True  # nothing is written under the Ditto folder
sys.path.insert(0, str(DITTO / "upstream_infer"))
sys.path.insert(0, os.environ.get("FIXED_POSE_DIR", str(Path(__file__).resolve().parent)))  # fixed_pose_trace.py (next to this file)
native_session = ort.InferenceSession


def bounded_session(*args, **kwargs):
    if kwargs.get("sess_options") is None:
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 3
        settings.inter_op_num_threads = 1
        kwargs["sess_options"] = settings
    return native_session(*args, **kwargs)


ort.InferenceSession = bounded_session
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
from inference import StreamSDK, seed_everything  # noqa: E402
from fixed_pose_trace import TraceStitch  # noqa: E402
from core.atomic_components import motion_stitch as stitch_module  # noqa: E402

LIPS = (6, 12, 14, 17, 19, 20)
# Which of the 21 expression keypoints follow the prediction: "lip6" (official Ditto: only the six lip points,
# everything else stays as in the source picture), "face21" (all of them, as in the earlier TA2 mouth study) or
# "face16" (all but the five eye points 11, 13, 15, 16, 18, which stay as in the source picture).
EXP_POINTS = os.environ.get("EXP_POINTS", "lip6")
LIP_GAIN = float(os.environ.get("LIP_GAIN", "0.75"))  # the lip points' offset from the source picture is multiplied by this
# FOLLOW_VIDEO=1: everything except the mouth follows the original recording instead of staying as in the source
# picture: head rotation, head position and size, and the 15 expression keypoints that are not lip points (eyes, brows,
# cheeks, jaw line) are taken from the motion values extracted from the recording (motion.npy of its feature folder),
# as a change against the recording frame that looks most like the source picture. The six lip points still come from
# MotionDiT (times LIP_GAIN). FOLLOW_SMOOTH: width of the moving average over the recorded values (1 = none).
FOLLOW_VIDEO = os.environ.get("FOLLOW_VIDEO", "0") == "1"
FOLLOW_SMOOTH = int(os.environ.get("FOLLOW_SMOOTH", "3"))
# FOLLOW_LIPS=1 (with FOLLOW_VIDEO=1): the six lip points are ALSO taken from the recording (unsmoothed) instead of from
# MotionDiT, i.e. the whole recorded motion is played through the renderer from the one source picture. This is the
# score a perfect motion prediction would get through this renderer (the ceiling for any MotionDiT).
FOLLOW_LIPS = os.environ.get("FOLLOW_LIPS", "0") == "1"
EN_FEATURES = os.environ.get("EN_FEATURES", "ditto/features/full/production/val")
OTHERS = [i for i in range(21) if i not in LIPS]
_follow_pose = None  # set for one frame by FollowStitch: change of pitch, yaw, roll (degrees), t and scale against the source
_native_fix = stitch_module._fix_exp_for_x_d_info_v2


def _degrees(bins: np.ndarray) -> np.ndarray:
    """[N, 66] angle bins -> [N] degrees (the official bin66_to_degree)."""
    bins = np.asarray(bins, dtype=np.float64).reshape(-1, 66)
    share = np.exp(bins - bins.max(1, keepdims=True))
    share /= share.sum(1, keepdims=True)
    return (share * np.arange(66)).sum(1) * 3 - 97.5


def recorded_motion(motion: np.ndarray) -> dict:
    """motion.npy [N, 328] (scale, pitch 66, yaw 66, roll 66, t 3, exp 63, kp 63) -> per-frame pose and expression."""
    out = dict(scale=motion[:, 0].astype(np.float64), pitch=_degrees(motion[:, 1:67]), yaw=_degrees(motion[:, 67:133]),
               roll=_degrees(motion[:, 133:199]), t=motion[:, 199:202].astype(np.float64),
               exp=motion[:, 202:265].astype(np.float64).reshape(-1, 21, 3))
    out["raw"] = {key: value.copy() for key, value in out.items()}
    if FOLLOW_SMOOTH > 1:
        kernel = np.hanning(FOLLOW_SMOOTH + 2)[1:-1]
        kernel /= kernel.sum()
        half = FOLLOW_SMOOTH // 2
        for key in ("scale", "pitch", "yaw", "roll", "t", "exp"):
            flat = out[key].reshape(len(motion), -1)
            padded = np.pad(flat, ((half, half), (0, 0)), mode="edge")
            out[key] = np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(flat.shape[1])], 1).reshape(out[key].shape)
    return out


def nearest_row(recorded: dict, source: dict) -> int:
    """The recording frame whose head angles and non-lip expression values are closest to the source picture's."""
    raw = recorded["raw"]
    cost = np.zeros(len(raw["pitch"]))
    for key in ("pitch", "yaw", "roll"):
        cost += ((raw[key] - _degrees(source[key])[0]) / max(raw[key].std(), 1.0)) ** 2
    gap = (raw["exp"] - np.asarray(source["exp"], dtype=np.float64).reshape(1, 21, 3))[:, OTHERS].reshape(len(cost), -1)
    cost += 3 * ((gap / np.maximum(raw["exp"][:, OTHERS].reshape(len(cost), -1).std(0), 1e-3)) ** 2).mean(1)
    return int(cost.argmin())


def _fix_with_gain(x_d_info, x_s_info, delta_eye, a1, a2, a3):
    x_d_info = _native_fix(x_d_info, x_s_info, delta_eye, a1, a2, a3)
    if LIP_GAIN != 1:
        gain = np.ones((21, 3), dtype=np.float32)
        gain[list(LIPS)] = LIP_GAIN
        base = x_s_info["exp"]
        x_d_info["exp"] = base + (x_d_info["exp"] - base) * gain.reshape(1, -1)
    if _follow_pose is not None:  # head pose: the source picture's pose plus the recording's change
        for key in ("pitch", "yaw", "roll"):
            x_d_info[key] = (_degrees(x_s_info[key]) + _follow_pose[key]).astype(np.float32)
        x_d_info["t"] = (np.asarray(x_s_info["t"]) + _follow_pose["t"]).astype(np.float32)
        x_d_info["scale"] = (np.asarray(x_s_info["scale"]) + _follow_pose["scale"]).astype(np.float32)
    return x_d_info


stitch_module._fix_exp_for_x_d_info_v2 = _fix_with_gain
# REPLAY=1: ignore the predicted expression values and drive the renderer with the values extracted from the
# original video (the case's feature_dir/motion.npy), relative to the frame the source picture was taken from.
# This shows what the renderer does when the motion is right, i.e. the ceiling for any MotionDiT.
REPLAY = os.environ.get("REPLAY", "0") == "1"
SEED = int(os.environ.get("SEED", "1701"))  # sampling noise of MotionDiT (the seed is set once per process)
# REPLAY_FROM=<earlier render set>: drive with that set's predicted expression values (exp.npz raw_exp) instead of
# predicting again, measured from the model's own most-closed frame instead of its first frame: the frame at the
# ANCHOR_SHARE quantile of the lip-point opening readout (READOUT npz: dims, mean, scale, weights). So the predicted
# mouth opens from the closed source picture, as the true motion does in REPLAY, instead of swinging around it.
REPLAY_FROM = os.environ.get("REPLAY_FROM", "")
KOREAN_FEATURES = os.environ.get("KOREAN_FEATURES", "data/korean/features/dev/aihub538")
READOUT = os.environ.get("READOUT", "")
ANCHOR_SHARE = float(os.environ.get("ANCHOR_SHARE", "0.03"))


class ReplayStitch(TraceStitch):
    replay = None  # (expression values [N,63] of the original video, row of the source picture)
    replay_frame = 0

    def __call__(self, source, driver, **kwargs):
        if self.replay is not None:
            values, row = self.replay
            driver = dict(driver)
            driver["exp"] = values[self.replay_frame][None].astype(np.float32)
            if self.d0 is None:
                self.d0 = {key: np.array(value, copy=True) for key, value in driver.items()}
                self.d0["exp"] = values[row][None].astype(np.float32)
            self.replay_frame += 1
        return super().__call__(source, driver, **kwargs)


class FollowStitch(TraceStitch):
    follow = None  # recorded_motion() of the whole recording, plus "ref" (row that matches the source picture; None = search)
    follow_frame = 0  # recording row of the frame rendered next

    def __call__(self, source, driver, **kwargs):
        global _follow_pose
        recorded = self.follow
        if recorded.get("ref") is None:
            recorded["ref"] = nearest_row(recorded, source)
        now, ref = min(self.follow_frame, len(recorded["pitch"]) - 1), recorded["ref"]
        driver = dict(driver)
        values = np.array(driver["exp"], dtype=np.float32).reshape(21, 3)
        if self.d0 is None:  # lip points: change since the first predicted frame; other points: change since the matching row
            start = values.copy()
            start[OTHERS] = recorded["exp"][ref][OTHERS]
            if FOLLOW_LIPS:
                start[list(LIPS)] = recorded["raw"]["exp"][ref][list(LIPS)]
            self.d0 = {key: np.array(value, copy=True) for key, value in driver.items()}
            self.d0["exp"] = start.reshape(1, 63)
        values[OTHERS] = recorded["exp"][now][OTHERS]
        if FOLLOW_LIPS:
            values[list(LIPS)] = recorded["raw"]["exp"][now][list(LIPS)]
        driver["exp"] = values.reshape(1, 63)
        _follow_pose = {key: recorded[key][now] - recorded[key][ref] for key in ("pitch", "yaw", "roll", "scale")}
        _follow_pose["t"] = (recorded["t"][now] - recorded["t"][ref])[None]
        self.follow_frame += 1
        try:
            return super().__call__(source, driver, **kwargs)
        finally:
            _follow_pose = None
import soundfile as sf  # noqa: E402


class CorrectedMotion:
    """Same wrapper as the E350 QA render: scale is held minus one, emotion is the neutral setting."""

    def __init__(self, inner):
        self.inner = inner
        self.neutral = np.full(8, .3 / 7, dtype=np.float32)
        self.neutral[4] = .7

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __call__(self, pose, condition, steps):
        pose = pose.copy()
        pose[..., 0] -= 1
        condition = condition.copy()
        condition[..., 1024:1032] = self.neutral
        result = self.inner(pose, condition, steps).copy()
        result[..., 0] += 1
        return result


def _stop_on_worker_failure(sdk) -> None:
    """The official pipeline keeps a worker thread's exception to itself, and close() can then wait forever on the other
    threads. This watcher prints the exception and ends the process (exit code 3); clips already finished keep their
    done.json, so running the same command again continues with the remaining clips."""
    sdk.stop_event.wait()
    time.sleep(3)
    error = getattr(sdk, "worker_exception", None)
    if error is not None:
        print("WORKER_FAILED", type(error).__name__, str(error)[:500], flush=True)
        traceback.print_exception(type(error), error, error.__traceback__)
        sys.stderr.flush()
        os._exit(3)


def render_case(sdk, row, inputs: Path, target: Path, weights: str) -> None:
    frames = row["frames"]
    target.mkdir(parents=True, exist_ok=True)
    receipt = target / "done.json"
    if receipt.is_file():
        return
    audio_path = inputs / "audio.wav"
    audio, rate = sf.read(audio_path, dtype="float32")
    if audio.ndim != 1 or rate != 16000 or len(audio) != frames * 640:
        raise ValueError(f"unexpected audio: {row['slug']}, {rate}, {audio.shape}")
    options = dict(emo=4, eye_f0_mode=True, ch_info=None, relative_d=os.environ.get("RELATIVE_D", "1") == "1", drive_eye=False,
                   delta_eye_arr=None, ctrl_info={}, overall_ctrl_info={}, fix_kp_cond=1,
                   fix_kp_cond_dim=[0, 202], overlap_v2=10, sampling_timesteps=int(os.environ.get("STEPS", "50")), smo_k_d=int(os.environ.get("SMO_K_D", "3")),
                   online_mode=False, use_d_keys=("exp",), flag_stitching=False,
                   v_min_max_for_clip=sdk.default_kwargs["v_min_max_for_clip"])
    video = target / "video.mp4"
    source_used = None
    anchor_row = None
    for name in row.get("sources", ["source.png"]):  # fallbacks if the face registration fails on a picture
        sdk.motion_stitch.reset_trace()
        try:
            sdk.setup(str(inputs / name), str(video), **options)
        except Exception as error:  # noqa: BLE001 - any registration failure moves on to the next picture
            print("SOURCE_FAILED", row["slug"], name, type(error).__name__, str(error)[:120], flush=True)
            continue
        if EXP_POINTS in ("face21", "face16"):  # keypoints from the prediction instead of held at the source picture
            follow = np.ones((21, 3), dtype=np.float32)
            if EXP_POINTS == "face16":
                follow[[11, 13, 15, 16, 18]] = 0  # eyes stay as in the source picture
            sdk.motion_stitch.fix_exp_a1 = follow.reshape(1, 63)
            sdk.motion_stitch.fix_exp_a2 = 1 - follow.reshape(1, 63)
        source_used = name
        if FOLLOW_VIDEO:
            if row.get("dataset") in ("hdtf", "voxceleb2"):
                folder, known = Path(EN_FEATURES, row["dataset"], row["slug"].split("_", 1)[1]), None
            else:  # Korean: the source picture's row is on record
                folder = Path(KOREAN_FEATURES, row["slug"])
                known = int(json.loads((inputs.parent.parent / "source-frames.json").read_text("utf-8"))[row["slug"]]["row"])
            found = sorted(folder.glob("segments/*/motion.npy"))
            motion = np.load(found[0])
            if len(found) != 1 or len(motion) < int(row["start_frame"]) + frames:
                raise ValueError(f"recorded motion does not cover the clip: {row['slug']}, {len(found)} segments, {len(motion)} rows")
            sdk.motion_stitch.follow = dict(recorded_motion(motion), ref=known)
            sdk.motion_stitch.follow_frame = int(row["start_frame"])
            sdk.motion_stitch.fix_exp_a1 = np.ones((1, 63), dtype=np.float32)
            sdk.motion_stitch.fix_exp_a2 = np.zeros((1, 63), dtype=np.float32)
            if not options["relative_d"]:
                raise ValueError("FOLLOW_VIDEO needs RELATIVE_D=1")
        if REPLAY and "feature_dir" not in row:  # Korean clip: the whole recording's motion, started at the clip
            found = sorted(Path(KOREAN_FEATURES, row["slug"], "segments").glob("*/motion.npy"))
            source_rows = json.loads((inputs.parent.parent / "source-frames.json").read_text("utf-8"))
            sdk.motion_stitch.replay = (np.load(found[0])[:, 202:265], int(source_rows[row["slug"]]["row"]))
            sdk.motion_stitch.replay_frame = int(row["start_frame"])
        elif REPLAY:
            row_index = 0 if name == "source-first.png" else row["source_local_frames"][row["sources"].index(name)]
            sdk.motion_stitch.replay = (np.load(Path(row["feature_dir"]) / "motion.npy")[:, 202:265], row_index)
            sdk.motion_stitch.replay_frame = 0
        elif REPLAY_FROM:
            with np.load(Path(REPLAY_FROM) / row["slug"] / "exp.npz") as pack:
                values = pack["raw_exp"].reshape(frames, 63).astype(np.float32)
            with np.load(READOUT) as readout:  # lip-point part of the opening readout (ta2_render_report.py)
                score = ((values[:, readout["dims"]] - readout["mean"]) / readout["scale"]) @ readout["weights"]
            row_index = int(np.argsort(score)[int(ANCHOR_SHARE * (len(score) - 1))])
            sdk.motion_stitch.replay = (values, row_index)
            sdk.motion_stitch.replay_frame = 0
            anchor_row = row_index
        break
    if source_used is None:
        print("SKIPPED", row["slug"], "no usable source picture", flush=True)
        return
    sdk.setup_Nd(N_d=frames, fade_in=-1, fade_out=-1, ctrl_info={})
    features = sdk.wav2feat.wav2feat(audio)
    if not frames <= len(features) <= frames + 1:
        raise ValueError(f"unexpected audio feature count: {row['slug']}, {features.shape}")
    sdk.audio2motion_queue.put(features[:frames])
    threading.Thread(target=_stop_on_worker_failure, args=(sdk,), daemon=True).start()
    sdk.close()
    pose = sdk.motion_stitch.save_trace(target)
    if len(sdk.motion_stitch.boundary_driver) != frames or (pose.source_pose_error_max > 1e-7 and not FOLLOW_VIDEO):
        raise ValueError(f"pose check failed: {pose}")
    partial = target / "mux.partial.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", sdk.tmp_output_path, "-i", str(audio_path),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                    "-movflags", "+faststart", str(partial)], check=True)
    partial.replace(video)
    Path(sdk.tmp_output_path).unlink(missing_ok=True)
    with np.load(target / "renderer-boundary.npz") as trace:  # keep only the predicted expression values (small)
        np.savez_compressed(target / "exp.npz", raw_exp=trace["raw_exp"], effective_exp=trace["effective_exp"])
    (target / "renderer-boundary.npz").unlink(missing_ok=True)
    receipt.write_text(json.dumps(dict(**row, weights=weights, seed=SEED, lip_range=pose.lip_max_temporal_range,
                                       source_used=source_used, relative_d=options["relative_d"],
                                       exp_points=EXP_POINTS, lip_gain=LIP_GAIN, replay=REPLAY,
                                       follow_video=FOLLOW_VIDEO, follow_lips=FOLLOW_LIPS, follow_smooth=FOLLOW_SMOOTH if FOLLOW_VIDEO else None,
                                       follow_ref=sdk.motion_stitch.follow["ref"] if FOLLOW_VIDEO else None,
                                       renderer_weights=os.environ.get("RENDERER_WEIGHTS", ""),
                                       replay_from=REPLAY_FROM, anchor_share=ANCHOR_SHARE if REPLAY_FROM else None, anchor_row=anchor_row,
                                       guidance=float(os.environ.get("GUIDANCE", "2")), steps=int(os.environ.get("STEPS", "50"))), indent=1))
    print("FINISHED", row["slug"], flush=True)


def main() -> None:
    weights, root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    shard, of = (int(v) for v in sys.argv[4].split("/")) if len(sys.argv) > 4 else (0, 1)
    seed_everything(SEED)
    model = DITTO / "models"
    sdk = StreamSDK(str(model / "ditto_cfg/v0.4_hubert_cfg_pytorch.pkl"), str(model / "ditto_pytorch"))
    renderer_weights = os.environ.get("RENDERER_WEIGHTS", "")
    if renderer_weights:  # fine-tuned warping network and decoder from renderer_finetune.py; everything else stays
        tuned = torch.load(renderer_weights, weights_only=False, map_location="cpu")
        sdk.warp_f3d.warp_net.model.load_state_dict(tuned["warp"])
        sdk.decode_f3d.decoder.model.load_state_dict(tuned["decoder"])
        print("RENDERER_WEIGHTS", renderer_weights, "step", tuned.get("step"), flush=True)
    inner = sdk.audio2motion.lmdm
    state = torch.load(weights, weights_only=False, map_location="cpu")
    for key in ("model", "model_state_dict"):
        if key in state:
            state = state[key]
            break
    inner.model.model.load_state_dict(state, strict=True)
    inner.model.clip_denoised = False
    inner.model.guidance_weight = float(os.environ.get("GUIDANCE", "2"))  # classifier-free guidance of MotionDiT
    sdk.audio2motion.lmdm = CorrectedMotion(inner)
    sdk.motion_stitch.__class__ = FollowStitch if FOLLOW_VIDEO else ReplayStitch if (REPLAY or REPLAY_FROM) else TraceStitch
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
    np_state, py_state = np.random.get_state(), random.getstate()
    cases = json.loads((root / "cases.json").read_text())
    for row in cases[shard::of]:
        inner.model.sampling_timesteps = None
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu)
        np.random.set_state(np_state)
        random.setstate(py_state)
        render_case(sdk, row, root / "input" / row["slug"], out / row["slug"], weights)
    print("ALL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
