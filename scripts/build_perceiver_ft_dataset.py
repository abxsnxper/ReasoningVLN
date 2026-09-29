"""
build_perceiver_ft_dataset.py -- perceiver fine-tuning dataset for Qwen3-VL-4B,
built from V6 replay ground truth.

Reuses measure_perception_miss.py's teleport-replay (zero perceiver/reasoner
API calls, byte-for-byte the same already-logged V6 poses) plus
semantic_support's semantic-mask -> candidate_categories mapping, at the SAME
tau_pix=0.005 visibility threshold (spatial_rules.THR.visible_pix_frac) the
verifier/PSR/LSR already use.

For every already-logged step (episode, pose) across measure_perception_miss's
V6_RUNS x (val_seen, val_unseen):
  - re-teleport to the logged pose and read RGB + semantic + depth (same
    agent.set_state + get_sensor_observations as measure_perception_miss.py's
    _teleport_and_observe -- just also keeping the "rgb" sensor it discards)
  - compute the ground-truth VISIBLE landmark table (>=0.5% pixels, mapped to
    allow_list canonical names via semantic_support.candidate_categories --
    the exact same function the runtime perceiver's own output is checked
    against in verifier.compute_psr)
  - write ONE training example per step: an image file + a target completion
    in the LIVE perceiver's own output schema ({"landmarks": [{"raw_name",
    "canonical_name", "spatial_hint", "confidence"}]}), using
    prompt_builder.PERCEIVER_SYSTEM / build_perceiver_prompt() verbatim as the
    system/user turns -- so the fine-tuned model trains on the exact prompt
    contract it will be served at inference time.

CRITICAL negative-example requirement: frames whose ground-truth visible-and-
checkable landmark list is EMPTY are NOT skipped -- they become an example
with "landmarks": []. This dataset exists specifically to teach the model to
say "nothing" when there's nothing there (the model's dominant real failure
mode is hallucinated furniture), so dropping empty frames would remove the
signal this dataset is FOR.

CRITICAL train/eval hygiene: the fine-tuned perceiver gets evaluated on
val_unseen NAVIGATION runs, so val_unseen frames must NEVER appear in
train.jsonl (or in this script's own internal val.jsonl) -- that would be
training on the exact poses/episodes the downstream eval later "tests" on.
ONLY val_seen steps are pooled for train/val here (see TRAIN_SPLIT below);
val_unseen is entirely untouched by this script and stays reserved for
navigation eval. main() asserts this on the written files before exiting.

  python scripts/build_perceiver_ft_dataset.py --smoke   # 20 examples -> data/perceiver_ft/smoke/
  python scripts/build_perceiver_ft_dataset.py            # full build -> data/perceiver_ft/{train,val}.jsonl
"""

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(os.path.join(_PROJECT_ROOT, "habitat-lab"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from vln_grounding import rollout  # noqa: E402
from vln_grounding import metrics as M  # noqa: E402
from vln_grounding import prompt_builder as pb  # noqa: E402
from vln_grounding.semantic_support import build_id2name, candidate_categories, mask_stats  # noqa: E402
from vln_grounding.spatial_rules import THR, relation_from_centroid, is_near  # noqa: E402
from measure_perception_miss import V6_RUNS  # noqa: E402

TAU_PIX = THR.visible_pix_frac  # 0.005, same frozen LSR/PSR visibility threshold

TRAIN_SPLIT = "val_seen"  # the ONLY split this script ever pools frames from --
                          # val_unseen is reserved entirely for navigation eval

OUT_DIR = os.path.join(_PROJECT_ROOT, "data", "perceiver_ft")
IMG_SIZE = 512    # same as vlm_client.frame_to_b64's default -- train/inference parity
JPEG_QUALITY = 85  # ditto


# --------------------------------------------------------------------------- #
# replay: teleport + read RGB/semantic/depth at an already-logged pose
# --------------------------------------------------------------------------- #
def _teleport_and_observe_rgb(env, position, heading_deg):
    """Same as measure_perception_miss._teleport_and_observe, but also keeps
    the "rgb" sensor (that function discards it -- it only needed
    semantic+depth). Returns (rgb[H,W,3] uint8, semantic[H,W] uint,
    depth[H,W] float32).

    Deliberately does NOT apply measure_perception_miss.MAX_DEPTH_M here (the
    /10.0 that makes replay depth match env.step()'s wrapped obs["depth"]
    convention used elsewhere in this codebase). Verified empirically while
    building this script: obs["depth"] as consumed by spatial_rules.py is
    ALREADY raw_meters/10 (env.step() divides by max_depth=10 regardless of
    the "near_max_m: 3.0 m" threshold being documented in true meters) -- so
    reusing that convention here made every single landmark register as
    "near" (indoor depths of a few meters, divided by 10 again, are always
    <=3.0). This script's spatial_hint is a fresh ground-truth label checked
    against nothing else in the pipeline (unlike PSR/LSR presence, which
    genuinely must stay unit-consistent with the live perceiver's checks), so
    it uses raw true-meter depth straight from the sim -- matching
    spatial_rules.THR.near_max_m's own documented units instead of
    propagating the pre-existing meters-vs-meters/10 mismatch into new
    training data."""
    import habitat_sim
    from habitat_sim.utils.common import quat_from_angle_axis

    agent = env.sim.get_agent(0)
    state = habitat_sim.AgentState()
    state.position = np.array(position, dtype=np.float32)
    state.rotation = quat_from_angle_axis(math.radians(heading_deg), np.array([0.0, 1.0, 0.0]))
    agent.set_state(state, reset_sensors=True)

    raw = env.sim.get_sensor_observations()
    rgb = np.asarray(raw["rgb"])
    if rgb.shape[-1] == 4:
        rgb = rgb[..., :3]
    sem = np.asarray(raw["semantic"])
    if sem.ndim == 3:
        sem = sem[..., 0]
    depth = np.asarray(raw["depth"]).astype(np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    return rgb.astype(np.uint8), sem, depth


def _save_rgb_jpeg(rgb, path, size=IMG_SIZE, quality=JPEG_QUALITY):
    """Same resize convention as vlm_client.frame_to_b64 (square resize to
    `size`), just written to a file instead of base64 -- so training images
    match what the perceiver is actually served at inference time."""
    img = Image.fromarray(rgb).resize((size, size))
    img.save(path, format="JPEG", quality=quality)


# --------------------------------------------------------------------------- #
# ground-truth visible-landmark table (with geometry, for spatial_hint)
# --------------------------------------------------------------------------- #
def visible_landmarks_with_geom(sem, depth, id2name, allow_list, tau_pix=TAU_PIX):
    """[{raw_category, canonical_name, pixel_fraction, centroid_x_frac,
    median_depth_m}] for every RAW ground-truth category whose aggregate
    pixel fraction >= tau_pix AND whose candidate_categories() mapping into
    allow_list is non-empty (the same "checkable" convention LSR/PSR use --
    an off-allow-list raw category is skipped, not counted as ground truth,
    since it isn't something the perceiver could ever correctly claim from
    its allow-list vocabulary). One canonical_name per entry (the perceiver's
    own schema emits one): raw_category itself if it's in the candidate set,
    else the alphabetically-first candidate, for determinism."""
    ids, counts = np.unique(sem, return_counts=True)
    total = int(sem.size)
    px_by_name = defaultdict(int)
    ids_by_name = defaultdict(list)
    for inst_id, px in zip(ids.tolist(), counts.tolist()):
        name = id2name.get(int(inst_id), "")
        if not name:
            continue
        px_by_name[name] += px
        ids_by_name[name].append(int(inst_id))

    out = []
    for name, px in px_by_name.items():
        frac = px / total if total else 0.0
        if frac < tau_pix:
            continue
        canon = candidate_categories(name, allow_list)
        if not canon:
            continue  # not auto-verifiable / off allow-list -- not ground truth here
        canonical_name = name if name in canon else sorted(canon)[0]

        mask = np.isin(sem, ids_by_name[name])
        frac2, cx_frac, med_depth = mask_stats(mask, depth)
        out.append({
            "raw_category": name,
            "canonical_name": canonical_name,
            "pixel_fraction": round(frac2, 5),
            "centroid_x_frac": None if cx_frac is None else round(cx_frac, 4),
            "median_depth_m": None if med_depth is None else round(med_depth, 3),
        })
    return sorted(out, key=lambda d: d["raw_category"])


def _spatial_hint(entry):
    """One of "left"|"right"|"front"|"near" (the perceiver's own schema only
    has room for one value). "near" takes precedence over direction when
    both are adjudicable -- distance is the more actionable cue for a
    navigation agent, and this mirrors the priority PSR/LSR give proximity
    elsewhere in this pipeline. Not itself checked by any existing verifier
    (compute_psr only checks presence), so this is a reasonable convention
    for the ground-truth label, not a re-derivation of a frozen rule."""
    near = is_near(entry["median_depth_m"], THR)
    if near:
        return "near"
    if entry["centroid_x_frac"] is not None:
        return relation_from_centroid(entry["centroid_x_frac"], THR)
    return None


# --------------------------------------------------------------------------- #
# training example assembly -- matches the LIVE perceiver's own prompt
# contract (prompt_builder.PERCEIVER_SYSTEM / build_perceiver_prompt) and
# output schema (schemas.PerceiverResult: {landmarks: [{raw_name,
# canonical_name, spatial_hint, confidence}]}).
# --------------------------------------------------------------------------- #
def make_example(visible, img_path, meta):
    landmarks = []
    for v in visible:
        landmarks.append({
            "raw_name": v["raw_category"],
            "canonical_name": v["canonical_name"],
            "spatial_hint": _spatial_hint(v),
            "confidence": 1.0,  # ground truth: certain
        })
    target = {"landmarks": landmarks}

    rel_img = os.path.relpath(img_path, _PROJECT_ROOT)
    example = {
        "images": [rel_img],
        "messages": [
            {"role": "system", "content": pb.PERCEIVER_SYSTEM},
            {"role": "user", "content": "<image>\n" + pb.build_perceiver_prompt()},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ],
        "meta": {**meta, "landmark_count": len(landmarks),
                 "canonical_names": sorted({lm["canonical_name"] for lm in landmarks})},
    }
    return example


# --------------------------------------------------------------------------- #
# replay driver
# --------------------------------------------------------------------------- #
def all_steps_flat(run_splits):
    """Flat list of (run_id, split, episode_id, step_record) for every
    non-loop-break-excluded, pose-valid step across every given (run_id,
    split) pair, in file order."""
    out = []
    for run_id, split in run_splits:
        traces_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces.jsonl")
        if not os.path.exists(traces_path):
            traces_path = os.path.join(_PROJECT_ROOT, "outputs", run_id, split, "traces.json")
        if not os.path.exists(traces_path):
            continue
        steps = M.load_steps(traces_path)
        if not steps:
            continue
        by_episode = defaultdict(list)
        for s in steps:
            by_episode[str(s["episode_id"])].append(s)
        for eid in sorted(by_episode):
            for s in sorted(by_episode[eid], key=lambda s: s.get("step_id", 0)):
                if bool((s.get("loop_break") or {}).get("loop_break_fired")):
                    continue
                pose = s.get("agent_pose") or {}
                if pose.get("position") is None or pose.get("heading_deg") is None:
                    continue
                out.append((run_id, split, eid, s))
    return out


def subsample_stride(flat_steps, n):
    """Evenly-strided sample of n items spread across the WHOLE flat list --
    unlike taking the first n (which can land entirely inside one episode/
    scene, as happened during development: the first 20 sequential steps of
    one episode were all genuinely empty per MP3D's semantic annotations,
    which is correct but useless as a smoke check since it can't demonstrate
    a positive example resolving). A stride across the full dataset instead
    spreads across many scenes/episodes so a small sample still has a
    realistic mix."""
    total = len(flat_steps)
    if total <= n:
        return list(flat_steps)
    stride = total / float(n)
    idxs = sorted({int(i * stride) for i in range(n)})
    return [flat_steps[i] for i in idxs]


def replay_and_build(selected_steps, allow_list, out_img_dir, verbose=False):
    """Replays exactly the given (run_id, split, episode_id, step_record)
    tuples and returns a list of assembled training examples (dicts, see
    make_example). Groups by (run_id, split, episode_id) so each episode is
    reset-to at most once, same targeted-reset pattern
    measure_perception_miss.replay_run uses."""
    os.makedirs(out_img_dir, exist_ok=True)
    examples = []
    id2name_cache = {}

    by_run_split = defaultdict(lambda: defaultdict(list))
    for run_id, split, eid, s in selected_steps:
        by_run_split[(run_id, split)][eid].append(s)

    for (run_id, split), steps_by_episode in by_run_split.items():
        wanted = set(steps_by_episode.keys())
        if not wanted:
            continue

        env = rollout.build_env(split, max_steps=60, verify=True)
        try:
            found = 0
            for _ in range(len(env.episodes)):
                if found >= len(wanted):
                    break
                env.reset()
                eid = str(env.current_episode.episode_id)
                if eid not in wanted:
                    continue
                found += 1
                scene_id = str(env.current_episode.scene_id)
                if scene_id not in id2name_cache:
                    id2name_cache[scene_id] = build_id2name(env.sim.semantic_scene, key="index")
                id2name = id2name_cache[scene_id]

                for s in sorted(steps_by_episode[eid], key=lambda s: s.get("step_id", 0)):
                    pose = s["agent_pose"]
                    step_id = s.get("step_id")
                    rgb, sem, depth = _teleport_and_observe_rgb(
                        env, pose["position"], pose["heading_deg"])
                    visible = visible_landmarks_with_geom(sem, depth, id2name, allow_list)

                    img_name = "{}__{}__ep{}__step{:03d}.jpg".format(run_id, split, eid, step_id)
                    img_path = os.path.join(out_img_dir, img_name)
                    _save_rgb_jpeg(rgb, img_path)

                    meta = {"run_id": run_id, "split": split, "episode_id": eid,
                            "step_id": step_id, "scene_id": scene_id}
                    ex = make_example(visible, img_path, meta)
                    examples.append(ex)

                    if verbose:
                        print("  [{}/{}] ep={} step={}  landmarks={}".format(
                            run_id, split, eid, step_id,
                            [lm["canonical_name"] for lm in
                             json.loads(ex["messages"][-1]["content"])["landmarks"]]))
        finally:
            env.close()

    return examples


# --------------------------------------------------------------------------- #
# --source train: poses sampled from R2R *train* reference paths (61 scenes,
# disjoint from val_unseen's 11) instead of logged V6 rollouts (3 scenes).
# Zero API calls -- no rollout needed, the reference path IS the pose source.
# --------------------------------------------------------------------------- #
def _scene(ep):
    return str(ep.scene_id).split("/")[-2]


def _heading_to(src, dst):
    """Same convention scripts/check_train_poses.py verifies (cos>0.99)."""
    return math.degrees(math.atan2(-(dst[0] - src[0]), -(dst[2] - src[2])))


def eval_scenes():
    """Every val_unseen scene -- the navigation eval (unseen_multiscene_44)
    covers all 11, so none may appear in training data."""
    import gzip
    p = os.path.join(_PROJECT_ROOT, "habitat-lab", "data", "datasets", "vln", "mp3d",
                     "r2r", "v1", "val_unseen", "val_unseen.json.gz")
    return {e["scene_id"].split("/")[-2] for e in json.load(gzip.open(p))["episodes"]}


def replay_train_paths(allow_list, out_img_dir, per_scene, seed, max_scenes=None, verbose=False):
    """per_scene episodes per train scene; at every reference-path waypoint,
    two frames: facing the next waypoint (on-route view) and a random heading
    (the walls/side views a real rollout spends much of its time looking at).
    Headings are seeded per (seed, episode, waypoint), so the build is
    reproducible regardless of habitat's episode iteration order."""
    import random
    os.makedirs(out_img_dir, exist_ok=True)
    rng = random.Random(seed)
    env = rollout.build_env("train", max_steps=60, verify=True)
    examples = []
    try:
        by_scene = defaultdict(list)
        for ep in env.episodes:
            by_scene[_scene(ep)].append(ep)
        scenes = sorted(by_scene)[:max_scenes]
        picked = [ep for s in scenes for ep in rng.sample(
            sorted(by_scene[s], key=lambda e: int(e.episode_id)), min(per_scene, len(by_scene[s])))]
        print("train: {} scenes, {} episodes picked".format(len(scenes), len(picked)))
        env.episodes = picked

        id2name_cache = {}
        for n in range(len(picked)):
            env.reset()
            ep = env.current_episode
            scene, eid = _scene(ep), str(ep.episode_id)
            if scene not in id2name_cache:
                id2name_cache[scene] = build_id2name(env.sim.semantic_scene, key="index")
            path = [list(p) for p in ep.reference_path]
            for k, wp in enumerate(path):
                fwd = (_heading_to(wp, path[k + 1]) if k + 1 < len(path)
                       else _heading_to(path[k - 1], wp) if k else 0.0)
                rand = random.Random("{}-{}-{}".format(seed, eid, k)).uniform(-180.0, 180.0)
                for tag, h in (("fwd", fwd), ("rand", rand)):
                    rgb, sem, depth = _teleport_and_observe_rgb(env, wp, h)
                    visible = visible_landmarks_with_geom(sem, depth, id2name_cache[scene], allow_list)
                    img_path = os.path.join(out_img_dir, "r2rtrain__{}__ep{}__wp{:02d}_{}.jpg".format(
                        scene, eid, k, tag))
                    _save_rgb_jpeg(rgb, img_path)
                    meta = {"run_id": "r2r_train_refpath", "split": "train", "episode_id": eid,
                            "step_id": k, "heading": tag, "scene_id": str(ep.scene_id)}
                    examples.append(make_example(visible, img_path, meta))
            if verbose or (n + 1) % 50 == 0:
                print("  [{}/{}] scene={} ep={} -> {} examples".format(
                    n + 1, len(picked), scene, eid, len(examples)))
    finally:
        env.close()
    return examples


def _scene_of(ex):
    return ex["meta"]["scene_id"].split("/")[-2]


def assert_no_eval_scenes(examples, label):
    bad = eval_scenes() & {_scene_of(ex) for ex in examples}
    if bad or any(ex["meta"]["split"] != "train" for ex in examples):
        raise SystemExit("LEAKAGE in {}: eval scenes {} / non-train split present. Aborting.".format(label, bad))
    print("confirmed: 0 val_unseen scenes in {} ({} examples, {} scenes)".format(
        label, len(examples), len({_scene_of(ex) for ex in examples})))


# --------------------------------------------------------------------------- #
# split + summary + write
# --------------------------------------------------------------------------- #
def episode_key(ex):
    m = ex["meta"]
    return (m["run_id"], m["split"], m["episode_id"])


def train_val_split(examples, val_stride=10):
    """Episode-level split (never splits one episode's steps across both
    files, to avoid leakage): deterministically sorted unique episode keys,
    every `val_stride`-th one goes to val."""
    keys = sorted({episode_key(ex) for ex in examples})
    val_keys = set(keys[::val_stride])
    train, val = [], []
    for ex in examples:
        (val if episode_key(ex) in val_keys else train).append(ex)
    return train, val


def summarize(examples, label):
    n = len(examples)
    counts = [ex["meta"]["landmark_count"] for ex in examples]
    dist = Counter(counts)
    vocab = Counter()
    for ex in examples:
        for name in ex["meta"]["canonical_names"]:
            vocab[name] += 1
    n_empty = dist.get(0, 0)

    print("--- {} : {} examples ---".format(label, n))
    print("landmark-count distribution (count -> n_examples):")
    for k in sorted(dist):
        print("  {:>3} landmarks: {:5d} examples ({:.1%})".format(
            k, dist[k], dist[k] / n if n else 0.0))
    print("empty (0-landmark, negative) examples: {} ({:.1%})".format(
        n_empty, n_empty / n if n else 0.0))
    print("vocabulary coverage ({} / {} allow_list categories seen):".format(
        len(vocab), len(rollout.load_allow_list() or [])))
    for name, c in vocab.most_common():
        print("  {:<12} {:5d}".format(name, c))
    print()
    return dist, vocab


def write_jsonl(examples, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print("-> " + path + "  ({} examples)".format(len(examples)))


def assert_no_val_unseen(examples, label):
    """Hard-fails the build rather than silently writing a leaky file --
    see the module docstring's train/eval hygiene note."""
    leaked = [ex["meta"] for ex in examples if ex["meta"]["split"] != TRAIN_SPLIT]
    if leaked:
        raise SystemExit(
            "LEAKAGE in {}: {} examples from a non-{} split made it in "
            "(e.g. {}). Aborting write.".format(label, len(leaked), TRAIN_SPLIT, leaked[:3]))
    print("confirmed: 0 non-{} examples in {} ({} checked)".format(TRAIN_SPLIT, label, len(examples)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="build 20 examples into data/perceiver_ft/smoke/, "
                         "print a few full examples + landmark-count dist, no train/val write")
    ap.add_argument("--smoke-n", type=int, default=20)
    ap.add_argument("--val-stride", type=int, default=10,
                    help="every Nth episode (by sorted key) goes to val")
    ap.add_argument("--out-dir", default=None,
                    help="default data/perceiver_ft (runs) / data/perceiver_ft_r2rtrain (train)")
    ap.add_argument("--source", default="runs", choices=["runs", "train"],
                    help="runs: logged V6 val_seen poses (3 scenes, the original build). "
                         "train: R2R train reference paths (61 scenes, no val_unseen scene)")
    ap.add_argument("--per-scene", type=int, default=6, help="--source train: episodes per scene")
    ap.add_argument("--max-scenes", type=int, default=None, help="--source train: cap scenes (smoke)")
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()
    if args.out_dir is None:
        args.out_dir = OUT_DIR if args.source == "runs" else OUT_DIR + "_r2rtrain"

    allow_list = rollout.load_allow_list()
    print("allow_list ({} categories): {}".format(
        len(allow_list) if allow_list else 0, sorted(allow_list) if allow_list else None))
    print("tau_pix (visible_pix_frac):", TAU_PIX)
    print()

    if args.source == "train":
        if args.smoke:
            args.out_dir = os.path.join(args.out_dir, "smoke")
            args.max_scenes, args.per_scene = args.max_scenes or 2, 1
        examples = replay_train_paths(allow_list, os.path.join(args.out_dir, "images"),
                                      args.per_scene, args.seed, args.max_scenes, verbose=args.smoke)
        assert_no_eval_scenes(examples, "the full pooled example set")
        # episode-level val: every scene stays in train ("seen" = all 61 train
        # houses); generalisation to new houses is the multiscene nav eval's job
        train, val = train_val_split(examples, val_stride=args.val_stride)
        write_jsonl(train, os.path.join(args.out_dir, "train.jsonl"))
        write_jsonl(val, os.path.join(args.out_dir, "val.jsonl"))
        assert_no_eval_scenes(train, "train.jsonl")
        assert_no_eval_scenes(val, "val.jsonl")
        print()
        summarize(train, "TRAIN")
        summarize(val, "VAL")
        return

    # val_unseen is NEVER pooled here -- see TRAIN_SPLIT / the module
    # docstring's "train/eval hygiene" note. Only val_seen frames are eligible
    # for train.jsonl or this script's own internal val.jsonl.
    run_splits = [(run_id, TRAIN_SPLIT) for run_id, _label in V6_RUNS]

    if args.smoke:
        smoke_dir = os.path.join(args.out_dir, "smoke")
        flat = all_steps_flat(run_splits)
        selected = subsample_stride(flat, args.smoke_n)
        print("sampled {} of {} total available steps (strided across all "
             "run/splits)\n".format(len(selected), len(flat)))
        examples = replay_and_build(
            selected, allow_list, os.path.join(smoke_dir, "images"), verbose=True)
        print()
        write_jsonl(examples, os.path.join(smoke_dir, "train.jsonl"))
        print()

        print("=== sample examples ===")
        for ex in examples[:5]:
            tgt = json.loads(ex["messages"][-1]["content"])
            print(json.dumps({
                "image": ex["images"][0],
                "meta": ex["meta"],
                "landmarks": tgt["landmarks"],
            }, indent=2))
            print()

        summarize(examples, "SMOKE")
        return

    # ---- full build ----
    img_dir = os.path.join(args.out_dir, "images")
    flat = all_steps_flat(run_splits)
    print("{} total available steps across {} run/split(s)\n".format(
        len(flat), len(run_splits)))
    examples = replay_and_build(flat, allow_list, img_dir, verbose=False)
    assert_no_val_unseen(examples, "the full pooled example set")
    train, val = train_val_split(examples, val_stride=args.val_stride)

    write_jsonl(train, os.path.join(args.out_dir, "train.jsonl"))
    write_jsonl(val, os.path.join(args.out_dir, "val.jsonl"))
    assert_no_val_unseen(train, "train.jsonl")
    assert_no_val_unseen(val, "val.jsonl")
    print()
    summarize(examples, "ALL")
    summarize(train, "TRAIN")
    summarize(val, "VAL")


if __name__ == "__main__":
    main()
