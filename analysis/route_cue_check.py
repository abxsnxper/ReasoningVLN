"""
route_cue_check.py -- sanity check of the --route-cue oracle line: for every step of a route-cue run, the
cue shown to the reasoner (perceiver.route in the trace) vs the ShortestPathFollower's next action from that
pose (goal radius 0.5 m, same settings as the reasoner datasets; agent teleported to the logged pose).
Expected: right ~ turn_right, left ~ turn_left, ahead ~ move_forward, behind ~ a turn. READ-ONLY (no API).

  python analysis/route_cue_check.py [traces_dir ...] [--out file.txt]
  (several dirs = one run split over shards, e.g. <split> and <split>_part1..3)
"""
import json
import math
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = os.path.join(ROOT, "outputs", "v6_qwenvl4bbase_seed100_percgroundtruth_pm_rg_rb13_rc", "val_unseen_multiscene_smoke")
CUES = ["ahead", "left", "right", "behind", "unknown"]
ACTS = ["move_forward", "turn_left", "turn_right", "stop", None]


def main():
    args = sys.argv[1:]
    out_path = None
    if "--out" in args:
        k = args.index("--out")
        out_path = os.path.abspath(args[k + 1])
        args = args[:k] + args[k + 2:]
    dirs = [os.path.abspath(x) for x in (args or [DEFAULT])]
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import build_reasoner_sft_dataset as SFT  # chdirs into habitat-lab
    import habitat_sim
    from habitat_sim.utils.common import quat_from_angle_axis
    from vln_grounding import rollout

    steps = []
    for d in dirs:
        # only episodes the dir FINISHED (an interrupted episode's partial steps may remain)
        fin = {str(json.loads(l)["episode_id"]) for l in open(os.path.join(d, "traces_episodes.jsonl"))}
        steps += [s for s in map(json.loads, open(os.path.join(d, "traces.jsonl"))) if str(s["episode_id"]) in fin]
    env = rollout.build_env("val_unseen", 160, verify=True)
    eps = {str(e.episode_id): e for e in env.episodes}
    ct, rows, cur = Counter(), [], None
    for s in steps:
        ep = eps[str(s["episode_id"])]
        if cur != ep.episode_id:
            rollout.load_episode(env, ep)
            follower, cur = SFT.follower_for(env), ep.episode_id
        cue = (s.get("perceiver") or {}).get("route")
        if cue is None:  # loop-breaker step: no perception, no cue
            continue
        pose = s["agent_pose"]
        st = habitat_sim.AgentState()
        st.position = np.array(pose["position"], dtype=np.float32)
        st.rotation = quat_from_angle_axis(math.radians(pose["heading_deg"]), np.array([0.0, 1.0, 0.0]))
        env.sim.get_agent(0).set_state(st, reset_sensors=True)
        a = SFT.next_action(follower, ep.goals[0].position)
        exp = SFT.ACTIONS[int(a)] if a is not None else None
        ct[(cue, exp)] += 1
        rows.append((s["episode_id"], s["step_id"], cue, exp, s["action"]))
    env.close()

    L = []
    print = lambda *a: L.append(" ".join(str(x) for x in a))  # noqa: E731,A001
    n = sum(ct.values())
    print("ROUTE CUE vs EXPERT NEXT ACTION -- {} steps, {} episodes ({})".format(n, len({r[0] for r in rows}), ", ".join(os.path.relpath(d, ROOT) for d in dirs)))
    print("  {:<9}".format("cue") + "".join("{:>14}".format(str(a)) for a in ACTS) + "{:>8}   {}".format("n", "agree"))
    agree_tot = 0
    for c in CUES:
        tot = sum(ct[(c, a)] for a in ACTS)
        if not tot:
            continue
        ok = {"ahead": ("move_forward",), "left": ("turn_left",), "right": ("turn_right",),
              "behind": ("turn_left", "turn_right")}.get(c, ())
        ag = sum(ct[(c, a)] for a in ok)
        agree_tot += ag
        print("  {:<9}".format(c) + "".join("{:>14d}".format(ct[(c, a)]) for a in ACTS) + "{:>8d}   {:.0%}".format(tot, ag / tot))
    print("  overall agreement {}/{} = {:.1%}".format(agree_tot, n, agree_tot / n if n else float("nan")))
    for eid in sorted({r[0] for r in rows}):
        rr = [r for r in rows if r[0] == eid]
        ab = {"ahead": "^", "left": "<", "right": ">", "behind": "v", "unknown": "?",
              "move_forward": "F", "turn_left": "L", "turn_right": "R", "stop": "S", None: "-"}
        print("\n  ep {}  cue    : {}".format(eid, "".join(ab[r[2]] for r in rr)))
        print("  ep {}  expert : {}".format(eid, "".join(ab[r[3]] for r in rr)))
        print("  ep {}  model  : {}".format(eid, "".join(ab[r[4]] for r in rr)))
    text = "\n".join(L) + "\n"
    sys.stdout.write(text)
    if out_path:
        open(out_path, "w").write(text)


if __name__ == "__main__":
    main()
