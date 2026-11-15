"""
label_categories.py -- local labelling page for analysis/physical_frame_categories.csv (category_visible).
One row at a time: frame, instruction, category. Keys: y / n set category_visible and advance, b goes back.
Every keypress rewrites the CSV (re-read first, only that one cell changes; header and column order kept).

  python analysis/label_categories.py            -> open http://127.0.0.1:8765
  python analysis/label_categories.py CSV PORT   (other sheet / port)
"""
import csv
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer  # single-threaded: saves never overlap
from urllib.parse import parse_qs, urlparse

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(_ROOT, "analysis", "physical_frame_categories.csv")
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
RUNS = os.path.realpath(os.path.join(_ROOT, "runs"))
KEY = ("run", "step", "canonical_name")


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


PAGE = """<!doctype html><meta charset="utf-8"><title>Category labelling</title>
<style>
:root{--bg:#fff;--fg:#111;--mut:#666;--y:#2ca02c;--n:#d62728}
@media (prefers-color-scheme:dark){:root{--bg:#111;--fg:#eee;--mut:#999}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px sans-serif}
main{max-width:1100px;margin:auto;padding:16px}
img{width:100%;max-height:70vh;object-fit:contain;background:#000}
#cat{font-size:40px;font-weight:bold;margin:8px 0}
#val{font-size:28px;font-weight:bold}.y{color:var(--y)}.n{color:var(--n)}
.mut{color:var(--mut)}#prog{float:right}
</style>
<main>
<div><span id="where" class="mut"></span><span id="prog"></span></div>
<img id="img" alt="frame">
<div id="ins"></div>
<div id="cat"></div>
<div class="mut">raw names mapped here: <span id="raw"></span></div>
<p>category_visible: <span id="val"></span> &nbsp; <span class="mut">y = visible &middot; n = not visible &middot; b = back</span></p>
<p id="msg" class="mut"></p>
</main>
<script>
let rows=[],i=0,busy=false;
const $=id=>document.getElementById(id);
function show(){
  const r=rows[i];if(!r){$("cat").textContent="All rows done";return;}
  const fc=rows.filter(x=>x.first_cited==="y"), done=x=>x.category_visible!=="";
  $("prog").textContent=`row ${i+1}/${rows.length} · first-cited labelled ${fc.filter(done).length}/${fc.length} · all labelled ${rows.filter(done).length}/${rows.length}`;
  $("where").textContent=`${r.run} step ${r.step}${r.first_cited==="y"?" · FIRST CITED":""}`;
  $("img").src="/img?p="+encodeURIComponent(r.frame);
  $("ins").textContent="Instruction: "+r.instruction;
  $("cat").textContent=r.canonical_name;
  $("raw").textContent=r.raw_names;
  $("val").textContent=r.category_visible||"–";$("val").className=r.category_visible;
  if(rows[i+1])new Image().src="/img?p="+encodeURIComponent(rows[i+1].frame);
}
async function set(v){
  const r=rows[i];if(!r||busy)return;busy=true;
  let res;
  try{res=await fetch("/set",{method:"POST",body:JSON.stringify({run:r.run,step:r.step,canonical_name:r.canonical_name,value:v})});}
  catch(e){$("msg").textContent="SAVE FAILED: server not reachable";return;}
  finally{busy=false;}
  if(!res.ok){$("msg").textContent="SAVE FAILED: "+await res.text();return;}
  r.category_visible=v;$("msg").textContent=`saved ${r.run} step ${r.step} ${r.canonical_name} = ${v}`;
  if(i<rows.length)i++;show();
}
document.addEventListener("keydown",e=>{
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  const k=e.key.toLowerCase();
  if(k==="y"||k==="n")set(k);else if(k==="b"&&i>0){i--;show();}
});
fetch("/rows").then(r=>r.json()).then(d=>{rows=d;const j=rows.findIndex(x=>x.category_visible==="");i=j<0?rows.length:j;show();});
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
            return self.send(200, json.dumps(read()[1]), "application/json")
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
        if d.get("value") not in ("y", "n"):
            return self.send(400, "value must be y or n")
        cols, rows = read()  # re-read so edits made elsewhere are kept
        hit = [r for r in rows if all(r[k] == str(d[k]) for k in KEY)]
        if len(hit) != 1:
            return self.send(409, "row not found uniquely: {}".format([d.get(k) for k in KEY]))
        hit[0]["category_visible"] = d["value"]
        write(cols, rows)
        self.send(200, "ok")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    assert os.path.exists(CSV_PATH), CSV_PATH
    print("Labelling {}\nOpen http://127.0.0.1:{}  (Ctrl+C to stop)".format(CSV_PATH, PORT))
    HTTPServer(("127.0.0.1", PORT), H).serve_forever()
