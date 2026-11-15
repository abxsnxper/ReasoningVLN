"""
label_landmarks.py -- local labelling page for the 89 first-cited, in-vocabulary landmarks in
analysis/physical_landmark_labels.csv. Per landmark two keypresses: object_real (y/n), then canonical_correct (y/n).
b goes back one question. Every keypress rewrites the CSV (re-read first, only that one cell changes;
header and column order kept). Same design as label_categories.py.

  python analysis/label_landmarks.py            -> open http://127.0.0.1:8766
  python analysis/label_landmarks.py CSV PORT   (other sheet / port)
"""
import csv
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer  # single-threaded: saves never overlap
from urllib.parse import parse_qs, urlparse

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(_ROOT, "analysis", "physical_landmark_labels.csv")
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8766
RUNS = os.path.realpath(os.path.join(_ROOT, "runs"))
KEY = ("run", "step", "lm_idx")
FIELDS = ("object_real", "canonical_correct")


def read():
    with open(CSV_PATH, newline="") as fh:
        r = csv.DictReader(fh)
        return r.fieldnames, list(r)


def write(cols, rows):
    tmp = CSV_PATH + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, CSV_PATH)  # atomic: a crash mid-write never leaves a half-written sheet


def todo(rows):
    return [r for r in rows if r["first_cited"] == "y" and r["in_vocab"] == "y"]


PAGE = """<!doctype html><meta charset="utf-8"><title>Landmark labelling</title>
<style>
:root{--bg:#fff;--fg:#111;--mut:#666;--y:#2ca02c;--n:#d62728;--hi:#1f77b4}
@media (prefers-color-scheme:dark){:root{--bg:#111;--fg:#eee;--mut:#999}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px sans-serif}
main{max-width:1100px;margin:auto;padding:16px}
img{width:100%;max-height:65vh;object-fit:contain;background:#000}
.big{font-size:32px;font-weight:bold;margin:6px 0}
.q{padding:4px 8px;border-left:4px solid transparent}.q.on{border-color:var(--hi)}
.y{color:var(--y)}.n{color:var(--n)}.mut{color:var(--mut)}#prog{float:right}
</style>
<main>
<div><span id="where" class="mut"></span><span id="prog"></span></div>
<img id="img" alt="frame">
<div id="ins" class="mut"></div>
<div class="big">raw: <span id="raw"></span></div>
<div class="big">canonical: <span id="can"></span></div>
<div id="q0" class="q">object_real (raw name is something actually in the frame): <b id="v0"></b></div>
<div id="q1" class="q">canonical_correct (canonical name fits this specific object): <b id="v1"></b></div>
<p class="mut">y / n answers the highlighted question &middot; b = back</p>
<p id="msg" class="mut"></p>
</main>
<script>
const F=["object_real","canonical_correct"];
let rows=[],i=0,f=0,busy=false;
const $=id=>document.getElementById(id);
function show(){
  const r=rows[i];
  const done=rows.filter(x=>x.object_real&&x.canonical_correct).length;
  $("prog").textContent=`landmark ${Math.min(i+1,rows.length)}/${rows.length} · fully labelled ${done}/${rows.length}`;
  if(!r){$("raw").textContent="All rows done";$("can").textContent="";return;}
  $("where").textContent=`${r.run} step ${r.step} · landmark #${r.lm_idx} · confidence ${r.confidence}`;
  $("img").src="/img?p="+encodeURIComponent(r.frame);
  $("ins").textContent="Instruction: "+r.instruction;
  $("raw").textContent=r.raw_name;$("can").textContent=r.canonical_name;
  F.forEach((k,j)=>{$("v"+j).textContent=r[k]||"–";$("v"+j).className=r[k];$("q"+j).className="q"+(j===f?" on":"");});
  if(rows[i+1])new Image().src="/img?p="+encodeURIComponent(rows[i+1].frame);
}
async function set(v){
  const r=rows[i];if(!r||busy)return;busy=true;
  let res;
  try{res=await fetch("/set",{method:"POST",body:JSON.stringify({run:r.run,step:r.step,lm_idx:r.lm_idx,field:F[f],value:v})});}
  catch(e){$("msg").textContent="SAVE FAILED: server not reachable";return;}
  finally{busy=false;}
  if(!res.ok){$("msg").textContent="SAVE FAILED: "+await res.text();return;}
  r[F[f]]=v;$("msg").textContent=`saved ${r.run} step ${r.step} #${r.lm_idx} ${F[f]} = ${v}`;
  if(f===0)f=1;else{f=0;i++;}
  show();
}
function back(){if(f===1)f=0;else if(i>0){i--;f=1;}show();}
document.addEventListener("keydown",e=>{
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  const k=e.key.toLowerCase();
  if(k==="y"||k==="n")set(k);else if(k==="b")back();
});
fetch("/rows").then(r=>r.json()).then(d=>{
  rows=d;const j=rows.findIndex(x=>!x.object_real||!x.canonical_correct);
  if(j<0)i=rows.length;else{i=j;f=rows[j].object_real?1:0;}
  show();
});
</script>"""


class H(BaseHTTPRequestHandler):
    def send(self, code, body, ctype="text/plain; charset=utf-8"):
        body = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            return self.send(200, PAGE, "text/html; charset=utf-8")
        if u.path == "/rows":
            ins = {}
            cat = os.path.join(_ROOT, "analysis", "physical_frame_categories.csv")
            if os.path.exists(cat):  # instruction text lives in the category sheet
                ins = {(r["run"], r["step"]): r["instruction"] for r in csv.DictReader(open(cat))}
            rows = [dict(r, instruction=ins.get((r["run"], r["step"]), "")) for r in todo(read()[1])]
            return self.send(200, json.dumps(rows), "application/json")
        if u.path == "/img":
            p = os.path.realpath(os.path.join(_ROOT, parse_qs(u.query).get("p", [""])[0]))
            if not p.startswith(RUNS + os.sep) or not p.lower().endswith(".jpg") or not os.path.isfile(p):
                return self.send(404, "not found")  # only frames under runs/
            return self.send(200, open(p, "rb").read(), "image/jpeg")
        self.send(404, "not found")

    def do_POST(self):
        if self.path != "/set":
            return self.send(404, "not found")
        d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        if d.get("value") not in ("y", "n") or d.get("field") not in FIELDS:
            return self.send(400, "field must be object_real/canonical_correct and value y or n")
        cols, rows = read()  # re-read so edits made elsewhere are kept
        hit = [r for r in todo(rows) if all(r[k] == str(d[k]) for k in KEY)]
        if len(hit) != 1:
            return self.send(409, "row not found uniquely: {}".format([d.get(k) for k in KEY]))
        hit[0][d["field"]] = d["value"]
        write(cols, rows)
        self.send(200, "ok")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    assert os.path.exists(CSV_PATH), CSV_PATH
    print("Labelling {} ({} first-cited landmarks)\nOpen http://127.0.0.1:{}  (Ctrl+C to stop)".format(
        CSV_PATH, len(todo(read()[1])), PORT))
    HTTPServer(("127.0.0.1", PORT), H).serve_forever()
