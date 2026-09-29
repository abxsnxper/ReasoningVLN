"""
check_train_poses.py -- pre-flight checks before building a perceiver FT
dataset from R2R *train* reference paths (read-only, zero API calls).

  1. train-split env loads WITH semantics, and masks actually carry labels
  2. heading = atan2(-dx, -dz) really faces the next waypoint (numeric check
     on the agent's forward vector + saved frames to eyeball), and the
     nearest-obstacle heading really faces a wall (centre depth)
  3. "window": which raw MP3D category names exist, whether they map into the
     allow_list, and the best window pixel fraction reachable from the path
     (vs the 0.5% visibility threshold) -- saved with a red mask overlay so a
     wrong instance-id keying is visible at a glance

  python scripts/check_train_poses.py                 # 3 scenes -> outputs/pose_check/
  python scripts/check_train_poses.py --scenes 5
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# importing the builder sets sys.path + chdirs into habitat-lab/, same as running it
import build_perceiver_ft_dataset as B  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from vln_grounding import rollout  # noqa: E402
from vln_grounding.semantic_support import build_id2name, candidate_categories  # noqa: E402


def heading_to(src, dst):
    dx, dz = dst[0] - src[0], dst[2] - src[2]
    return math.degrees(math.atan2(-dx, -dz))


def forward_xz(env):
    from habitat_sim.utils.common import quat_rotate_vector
    f = quat_rotate_vector(env.sim.get_agent(0).get_state().rotation, np.array([0.0, 0.0, -1.0]))
    return np.array([f[0], f[2]]) / (np.linalg.norm([f[0], f[2]]) + 1e-9)


def centre_depth(depth):
    h, w = depth.shape
    return float(np.median(depth[h // 2 - 20:h // 2 + 20, w // 2 - 20:w // 2 + 20]))


def save(rgb, path, mask=None):
    img = rgb.copy()
    if mask is not None and mask.any():
        img[mask] = (0.5 * img[mask] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    Image.fromarray(img).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(B._PROJECT_ROOT, "outputs", "pose_check"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    allow_list = rollout.load_allow_list()
    fails = []

    env = rollout.build_env("train", max_steps=60, verify=True)
    try:
        seen = set()
        for _ in range(len(env.episodes)):
            if len(seen) >= args.scenes:
                break
            env.reset()
            ep = env.current_episode
            scene = str(ep.scene_id).split("/")[-2]
            if scene in seen:
                continue
            seen.add(scene)
            path = [list(p) for p in ep.reference_path]
            print("\n=== scene {}  ep {}  ({} waypoints)".format(scene, ep.episode_id, len(path)))

            # ---- check 1: semantics present and labelled
            id2name = build_id2name(env.sim.semantic_scene, key="index")
            named = {i: n for i, n in id2name.items() if n}
            print("[1] semantic objects: {} total, {} with a category name".format(len(id2name), len(named)))
            try:
                rgb, sem, depth = B._teleport_and_observe_rgb(env, path[0], heading_to(path[0], path[1]))
            except KeyError as exc:
                fails.append("{}: no semantic sensor ({}) -- env fell back to RGB-only".format(scene, exc))
                continue
            lab = np.vectorize(lambda i: bool(id2name.get(int(i))))(sem)
            vis = B.visible_landmarks_with_geom(sem, depth, id2name, allow_list)
            print("    start frame: {:.0%} of pixels labelled, visible landmarks: {}".format(
                lab.mean(), [v["canonical_name"] for v in vis]))
            if not named or lab.mean() < 0.2:
                fails.append("{}: masks look empty/unlabelled".format(scene))

            # ---- check 2a: heading faces the next waypoint
            for k in range(min(3, len(path) - 1)):
                h = heading_to(path[k], path[k + 1])
                rgb, sem, depth = B._teleport_and_observe_rgb(env, path[k], h)
                want = np.array([path[k + 1][0] - path[k][0], path[k + 1][2] - path[k][2]])
                cos = float(forward_xz(env) @ (want / (np.linalg.norm(want) + 1e-9)))
                print("[2] wp{}->wp{}: heading {:.0f} deg, cos(forward, to-next) = {:.3f}".format(k, k + 1, h, cos))
                if cos < 0.99:
                    fails.append("{} wp{}: heading formula off (cos={:.3f})".format(scene, k, cos))
                save(rgb, os.path.join(args.out, "{}_wp{}_facing_next.jpg".format(scene, k)))
                rgb_b, _, _ = B._teleport_and_observe_rgb(env, path[k], h + 180)
                save(rgb_b, os.path.join(args.out, "{}_wp{}_facing_back.jpg".format(scene, k)))

            # ---- check 2b: nearest-obstacle heading faces a wall
            pf = env.sim.pathfinder
            p0 = np.array(path[0], dtype=np.float32)
            hit = pf.closest_obstacle_surface_point(p0, 2.0)
            if hit is not None and np.isfinite(hit.hit_dist):
                h = heading_to(path[0], list(hit.hit_pos))
                rgb, sem, depth = B._teleport_and_observe_rgb(env, path[0], h)
                d = centre_depth(depth)
                print("[2] nearest obstacle {:.2f} m away; facing it, centre depth = {:.2f} m".format(hit.hit_dist, d))
                if d > hit.hit_dist + 1.0:
                    fails.append("{}: wall heading doesn't face the wall (centre depth {:.2f} m)".format(scene, d))
                save(rgb, os.path.join(args.out, "{}_facing_wall.jpg".format(scene)))
            else:
                print("[2] no obstacle within 2 m of wp0 -- wall check skipped")

            # ---- check 3: windows
            win_names = sorted({n for n in named.values() if "window" in n})
            print("[3] raw window-ish categories: {}".format(
                {n: sorted(candidate_categories(n, allow_list)) for n in win_names} or "NONE in this scene"))
            win_ids = [i for i, n in named.items() if "window" in n]
            best = (0.0, None)
            for wp in path:
                for h in range(0, 360, 30):
                    rgb, sem, depth = B._teleport_and_observe_rgb(env, wp, h)
                    m = np.isin(sem, win_ids)
                    if m.mean() > best[0]:
                        best = (float(m.mean()), (rgb, m))
            print("    best window pixel fraction along path: {:.4f} (threshold {})".format(best[0], B.TAU_PIX))
            if best[1] is not None:
                save(best[1][0], os.path.join(args.out, "{}_best_window.jpg".format(scene)))
                save(best[1][0], os.path.join(args.out, "{}_best_window_mask.jpg".format(scene)), best[1][1])
    finally:
        env.close()

    print("\n" + ("ALL AUTOMATIC CHECKS PASSED" if not fails else "FAILURES:\n  " + "\n  ".join(fails)))
    print("Now eyeball {}: *_facing_next should look down the route, *_facing_wall at a wall, "
          "*_best_window_mask red exactly on the window(s).".format(args.out))


if __name__ == "__main__":
    main()
