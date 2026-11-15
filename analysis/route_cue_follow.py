"""route_cue_follow.py -- how often the reasoner's action follows the route cue in a route-cue run
(ahead->move_forward, left->turn_left, right->turn_right, behind->either turn), per episode. READ-ONLY.
  python analysis/route_cue_follow.py <traces_dir> [<traces_dir> ...]"""
import json
import os
import sys
from collections import Counter

OK = {"ahead": ("move_forward",), "left": ("turn_left",), "right": ("turn_right",), "behind": ("turn_left", "turn_right")}
for d in sys.argv[1:]:
    st = [json.loads(l) for l in open(os.path.join(d, "traces.jsonl"))]
    eps = {str(e["episode_id"]): e for e in map(json.loads, open(os.path.join(d, "traces_episodes.jsonl")))}
    print(os.path.relpath(d))
    tot = Counter()
    for eid in dict.fromkeys(str(s["episode_id"]) for s in st):
        ss = [s for s in st if str(s["episode_id"]) == eid and (s.get("perceiver") or {}).get("route")]
        c = Counter((s["perceiver"]["route"], s["action"] in OK.get(s["perceiver"]["route"], ())) for s in ss)
        for k, v in c.items():
            tot[k] += v
        e = eps.get(eid, {})
        dtg = [s["habitat_metrics"]["distance_to_goal"] for s in st if str(s["episode_id"]) == eid]
        lb = [s.get("loop_break") for s in st if str(s["episode_id"]) == eid and (s.get("loop_break") or {}).get("loop_break_fired")]
        print("  ep {:>5}  follows cue {:3d}/{:3d}  | ".format(eid, sum(v for (q, ok), v in c.items() if ok), len(ss)) +
              "  ".join("{} {}/{}".format(q, c[(q, True)], c[(q, True)] + c[(q, False)]) for q in OK if c[(q, True)] + c[(q, False)]) +
              "  | DTG start {:.2f} min {:.2f} final {:.2f} | steps {} | end {}".format(
                  dtg[0], min(dtg), e.get("metrics", {}).get("distance_to_goal", float("nan")), len(e.get("steps", [])),
                  ("breaker:" + lb[-1]["reason"]) if lb else (e.get("steps") or [{}])[-1].get("action")))
    n = sum(tot.values())
    print("  ALL     follows cue {}/{} = {:.0%}  | ".format(sum(v for (q, ok), v in tot.items() if ok), n, sum(v for (q, ok), v in tot.items() if ok) / n) +
          "  ".join("{} {}/{}".format(q, tot[(q, True)], tot[(q, True)] + tot[(q, False)]) for q in OK if tot[(q, True)] + tot[(q, False)]))
