"""
replay_episode.py -- watch one episode navigate the house in a webpage.

Deterministic playback: reads the episode's recorded action sequence from
traces.jsonl (or legacy traces.json for old runs) and re-steps the habitat
sim through those exact actions (no model calls, no gateway), capturing the
first-person frame at every step. Writes a
single self-contained HTML file -- open it in a browser and scrub through the
run: first-person view, optional semantic map, the per-step trace (landmark,
relation, action, confidence, verifier verdict), and a top-down trajectory.

  python replay_episode.py --run v1_qwen3vlplus_seed100 --split val_seen --episode 105
  python replay_episode.py --run v1_qwen3vlplus_seed100 --split val_seen --episode 105 --semantic

Run it AFTER the main chain finishes (it uses the GPU/sim).
"""

import argparse, base64, io, json, os
import numpy as np
from PIL import Image

# habitat-lab/ holds outputs/ and the R2R scene/dataset paths this script reads.
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "habitat-lab"))


def find_traces(run, split):
    for c in (os.path.join("outputs", run, split, "traces.jsonl"),
              os.path.join("outputs", run, split, "traces.json"),
              os.path.join(run, split, "traces.jsonl"),
              os.path.join(run, split, "traces.json"), run):
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"traces.jsonl/traces.json not found for run={run} split={split}")


def _load_all_steps(traces_path):
    """traces.jsonl (current, line-delimited) or legacy traces.json (JSON array)."""
    if traces_path.endswith(".jsonl"):
        with open(traces_path) as f:
            return [json.loads(l) for l in f if l.strip()]
    return json.load(open(traces_path))


def load_episode_steps(traces_path, episode_id):
    steps = [s for s in _load_all_steps(traces_path)
             if str(s.get("episode_id")) == str(episode_id)]
    steps.sort(key=lambda s: s["step_id"])
    return steps


def b64(arr, size=384, quality=80):
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[2] == 4:
        a = a[..., :3]
    im = Image.fromarray(a.astype("uint8"))
    if size:
        im = im.resize((size, size))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def colorize(sem):
    sem = np.asarray(sem)
    if sem.ndim == 3:
        sem = sem[..., 0]
    rng = np.random.default_rng(0)
    out = np.zeros((*sem.shape, 3), np.uint8)
    for i in np.unique(sem):
        out[sem == i] = rng.integers(40, 255, 3)
    return out


def build_env(split, semantic):
    if semantic:
        from semantic_env import build_env_with_semantics
        return build_env_with_semantics(split, 300)
    import habitat
    cfg = habitat.get_config("benchmark/nav/vln_r2r.yaml")
    with habitat.config.read_write(cfg):
        cfg.habitat.dataset.data_path = "data/datasets/vln/mp3d/r2r/v1/{split}/{split}.json.gz"
        cfg.habitat.dataset.scenes_dir = "data/scene_datasets/"
        cfg.habitat.dataset.split = split
    return habitat.Env(config=cfg)


def resolve_actions(env):
    space = env.action_space
    keys = list(space.spaces.keys()) if hasattr(space, "spaces") else list(space)
    lower = {k.lower(): k for k in keys}
    def pick(name):
        return lower.get(name) or next((o for l, o in lower.items() if name in l), None)
    return {a: pick(a) for a in ["move_forward", "turn_left", "turn_right", "stop"]}


def instruction_of(ep):
    ins = getattr(ep, "instruction", None)
    if ins is not None and getattr(ins, "instruction_text", None):
        return ins.instruction_text
    return str(getattr(ep, "instruction_text", ""))


def panel_from_steps(steps):
    out = []
    for s in steps:
        tr = s.get("trace", {}) or {}
        ev = s.get("evaluator", {}) or {}
        evd = tr.get("evidence") or []
        lm = rel = ""
        if evd and isinstance(evd[0], dict):
            lm = evd[0].get("landmark", ""); rel = evd[0].get("visual_relation", "")
        out.append({
            "step": s["step_id"], "action": s["action"],
            "confidence": tr.get("confidence"),
            "span": tr.get("active_instruction_span", ""),
            "landmark": lm, "relation": rel,
            "landmark_visible": ev.get("landmark_visible"),
            "spatial_valid": ev.get("spatial_relation_valid"),
            "error": s.get("error_label"),
            "dtg": (s.get("habitat_metrics") or {}).get("distance_to_goal"),
        })
    return out


HTML = """<!doctype html><html><head><meta charset="utf-8">
<title>Replay ep {EPISODE}</title>
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#0f1115;color:#e6e6e6}}
 .wrap{{max-width:980px;margin:0 auto;padding:18px}}
 h1{{font-size:16px;font-weight:600;margin:0 0 4px}}
 .instr{{color:#9aa4b2;font-size:13px;margin-bottom:14px;line-height:1.4}}
 .row{{display:flex;gap:16px;flex-wrap:wrap}}
 .views{{display:flex;gap:10px}}
 img.frame{{width:384px;height:384px;border-radius:8px;background:#000;object-fit:cover}}
 svg{{background:#151a22;border-radius:8px}}
 .panel{{flex:1;min-width:280px;background:#151a22;border-radius:8px;padding:14px;font-size:14px}}
 .k{{color:#8b95a5;display:inline-block;width:130px}}
 .v{{color:#e6e6e6}}
 .ok{{color:#4ade80}} .bad{{color:#f87171}} .na{{color:#6b7280}}
 .controls{{display:flex;align-items:center;gap:12px;margin:14px 0}}
 input[type=range]{{flex:1}}
 button{{background:#2563eb;border:0;color:#fff;padding:7px 14px;border-radius:6px;cursor:pointer;font-size:14px}}
 .step{{font-variant-numeric:tabular-nums}}
 .err{{margin-top:8px;padding:6px 8px;border-radius:6px;background:#2a1518;color:#f87171;font-size:13px}}
 .noerr{{margin-top:8px;padding:6px 8px;border-radius:6px;background:#0f2417;color:#4ade80;font-size:13px}}
</style></head><body><div class="wrap">
<h1>Episode {EPISODE} &middot; {SPLIT} &middot; {NSTEPS} steps</h1>
<div class="instr">"{INSTRUCTION}"</div>
<div class="row">
  <div class="views">
    <div><div style="font-size:12px;color:#8b95a5;margin-bottom:4px">first-person</div><img id="fp" class="frame"></div>
    {SEMBLOCK}
    <div><div style="font-size:12px;color:#8b95a5;margin-bottom:4px">top-down path</div>
      <svg id="map" width="200" height="384" viewBox="0 0 200 384"></svg></div>
  </div>
  <div class="panel" id="panel"></div>
</div>
<div class="controls">
  <button id="play">Play</button>
  <input id="scrub" type="range" min="0" max="{MAXIDX}" value="0">
  <span class="step" id="stepnum">0 / {MAXIDX}</span>
</div>
</div>
<script>
const FRAMES={FRAMES};
const SEM={SEM};
const PANEL={PANEL};
const POSES={POSES};
const fp=document.getElementById('fp'), panel=document.getElementById('panel');
const scrub=document.getElementById('scrub'), stepnum=document.getElementById('stepnum');
const playBtn=document.getElementById('play'), sem=document.getElementById('semimg');
const N=PANEL.length;
// map setup
const xs=POSES.map(p=>p[0]), ys=POSES.map(p=>p[1]);
const minx=Math.min(...xs),maxx=Math.max(...xs),miny=Math.min(...ys),maxy=Math.max(...ys);
function mapx(x){{const w=(maxx-minx)||1;return 20+(x-minx)/w*160;}}
function mapy(y){{const h=(maxy-miny)||1;return 20+(y-miny)/h*344;}}
const svg=document.getElementById('map');
let poly='<polyline points="'+POSES.map(p=>mapx(p[0])+','+mapy(p[1])).join(' ')+'" fill="none" stroke="#3b82f6" stroke-width="2"/>';
svg.innerHTML=poly+'<circle id="dot" r="5" fill="#f87171"/>';
function fmt(v){{return v===null||v===undefined?'<span class=na>n/a</span>':v;}}
function bool(v){{if(v===true)return '<span class=ok>true</span>';if(v===false)return '<span class=bad>false</span>';return '<span class=na>not verifiable</span>';}}
function render(i){{
  fp.src='data:image/jpeg;base64,'+FRAMES[Math.min(i,FRAMES.length-1)];
  if(sem&&SEM.length)sem.src='data:image/jpeg;base64,'+SEM[Math.min(i,SEM.length-1)];
  const p=PANEL[i];
  panel.innerHTML=
    '<div><span class=k>step</span><span class=v>'+p.step+'</span></div>'+
    '<div><span class=k>action</span><span class=v>'+p.action+'</span></div>'+
    '<div><span class=k>confidence</span><span class=v>'+fmt(p.confidence)+'</span></div>'+
    '<div><span class=k>instruction span</span><span class=v>'+fmt(p.span)+'</span></div>'+
    '<div><span class=k>landmark</span><span class=v>'+fmt(p.landmark)+' ('+fmt(p.relation)+')</span></div>'+
    '<div><span class=k>landmark visible</span><span class=v>'+bool(p.landmark_visible)+'</span></div>'+
    '<div><span class=k>relation valid</span><span class=v>'+bool(p.spatial_valid)+'</span></div>'+
    '<div><span class=k>distance to goal</span><span class=v>'+(p.dtg==null?'n/a':p.dtg.toFixed(2)+' m')+'</span></div>'+
    (p.error?('<div class=err>error: '+p.error+'</div>'):'<div class=noerr>no error label</div>');
  const d=document.getElementById('dot'); d.setAttribute('cx',mapx(POSES[Math.min(i,POSES.length-1)][0])); d.setAttribute('cy',mapy(POSES[Math.min(i,POSES.length-1)][1]));
  stepnum.textContent=i+' / '+(N-1);
  scrub.value=i;
}}
let playing=false,timer=null;
playBtn.onclick=()=>{{playing=!playing;playBtn.textContent=playing?'Pause':'Play';
  if(playing){{timer=setInterval(()=>{{let i=+scrub.value;if(i>=N-1){{playing=false;playBtn.textContent='Play';clearInterval(timer);return;}}render(i+1);}},350);}}
  else clearInterval(timer);}};
scrub.oninput=()=>render(+scrub.value);
render(0);
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val_seen")
    ap.add_argument("--episode", required=True)
    ap.add_argument("--semantic", action="store_true")
    ap.add_argument("--frame-size", type=int, default=384)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    traces = find_traces(args.run, args.split)
    steps = load_episode_steps(traces, args.episode)
    if not steps:
        raise SystemExit(f"episode {args.episode} not found in {traces}")
    actions = [s["action"] for s in steps]
    print(f"episode {args.episode}: replaying {len(actions)} recorded actions")

    env = build_env(args.split, args.semantic)
    names = resolve_actions(env)

    target = str(args.episode)
    obs = None
    for _ in range(len(env.episodes) + 1):
        obs = env.reset()
        if str(env.current_episode.episode_id) == target:
            break
    else:
        raise SystemExit(f"could not reach episode {target} via reset()")

    instr = instruction_of(env.current_episode)
    frames, sem_frames, poses = [], [], []

    def cap(o):
        frames.append(b64(o["rgb"], args.frame_size))
        if args.semantic and "semantic" in o:
            sem_frames.append(b64(colorize(o["semantic"]), args.frame_size))
        st = env.sim.get_agent_state()
        poses.append([float(st.position[0]), float(st.position[2])])

    cap(obs)
    for a in actions:
        obs = env.step(names.get(a) or names.get("turn_right"))
        cap(obs)
        if a == "stop":
            break
    env.close()

    panel = panel_from_steps(steps)
    n = min(len(panel), len(frames))
    panel, frames = panel[:n], frames[:n]
    if sem_frames:
        sem_frames = sem_frames[:n]
    poses = poses[:n] or [[0, 0]]

    semblock = ('<div><div style="font-size:12px;color:#8b95a5;margin-bottom:4px">semantic</div>'
                '<img id="semimg" class="frame"></div>') if sem_frames else ""
    html = HTML.format(
        EPISODE=args.episode, SPLIT=args.split, NSTEPS=len(panel),
        INSTRUCTION=instr.replace('"', "'"), MAXIDX=len(panel) - 1,
        SEMBLOCK=semblock,
        FRAMES=json.dumps(frames), SEM=json.dumps(sem_frames),
        PANEL=json.dumps(panel), POSES=json.dumps(poses))
    out = args.out or f"replay_{args.run}_{args.split}_ep{args.episode}.html"
    open(out, "w", encoding="utf-8").write(html)
    print("wrote", out, "-- open it in a browser")


if __name__ == "__main__":
    main()