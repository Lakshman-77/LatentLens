"""Self-contained comparison report for a completed run."""

from pathlib import Path
import json

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LatentLens | Validation results</title>
<style>
body{margin:5vw auto;padding:0 4vw;max-width:1120px;font:16px/1.55 system-ui;color:#182843;background:#f6f8fc}
header,section{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px}
strong{color:#16675d;letter-spacing:.12em}h1{font-size:clamp(28px,4vw,46px);letter-spacing:-.04em;margin:.45em 0}
p,small{color:#485c74}select{font:inherit;border:1px solid #cad5df;padding:8px;border-radius:7px;background:white}
div{overflow:auto;border:1px solid #dce3ee;border-radius:12px;background:white;margin:20px 0}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
td,th{padding:14px;border-bottom:1px solid #e9eef6}th{background:#edf2fa;font-size:14px}td:first-child,th:first-child{text-align:left}
.best{color:#086254;background:#dff6ed;font-weight:700}
</style>
<header><strong>LATENTLENS</strong><small id="sample"></small></header>
<h1>Digit recognition under noise</h1>
<section><label>Compare by <select id="metric"></select></label><label>Sort by noise level <select id="sort"></select></label></section>
<div><table><thead id="head"></thead><tbody id="body"></tbody></table></div>
<p id="note"></p>
<small>Each column uses the same validation images and corruption pattern across models. Noise is the probability of adding a standard normal sample to a pixel. Highlighted cells lead their column. Timing depends on system load and batch size. Separate runs can overlap.</small>
<script>
const records=RECORDS;
const el=id=>document.getElementById(id);
const levels=records[0].results.map(r=>r.noise);
const percent=n=>(100*n).toFixed(2)+'%';
const metrics={accuracy:'Accuracy',log_loss:'Cross-entropy',mse:'Reconstruction MSE',us_per_image:'Inference (µs/image)',fit_s:'Training (s)',bytes:'Checkpoint (KiB)'};
const names={dense:'Dense',pca:'PCA',ae:'Shallow AE',deep:'Deep AE',dae:'Denoising AE',cnn:'CNN'};
const sample=records[0];
el('sample').textContent=sample.train_count.toLocaleString()+' training images  /  '+sample.validation_count.toLocaleString()+' validation images';
for(const [key,label] of Object.entries(metrics)) el('metric').add(new Option(label,key));
levels.forEach((n,i)=>el('sort').add(new Option(percent(n),i)));
function draw(){
 const metric=el('metric').value, index=+el('sort').value;
 const score=r=>r[metric]===null?Infinity:r[metric]*(metric==='accuracy'?-1:1);
 const best=levels.map((_,i)=>Math.min(...records.map(row=>score(row.results[i]))));
 const format=x=>x===null?'—':metric==='accuracy'?percent(x):metric==='bytes'?(x/1024).toFixed(1):x.toFixed(metric==='mse'?5:3);
 el('head').innerHTML='<tr><th>Model</th><th>Features</th><th>Layout</th><th>Optimizer</th>'+levels.map(n=>'<th>'+(n?percent(n)+' noise':'Clean')+'</th>').join('')+'</tr>';
 el('body').innerHTML=records.slice().sort((a,b)=>score(a.results[index])-score(b.results[index])).map(row=>{
 const r=row.results[0];
 return '<tr><td>'+names[r.model]+'</td><td>'+r.dim+'</td><td>'+r.arch+'</td><td>'+r.optimizer+'</td>'+row.results.map((v,i)=>'<td class="'+(v[metric]!==null&&score(v)===best[i]?'best':'')+'">'+format(v[metric])+'</td>').join('')+'</tr>';
 }).join('');
 el('note').textContent=(metric==='accuracy'?'Higher':'Lower')+' is better. '+sample.config.epochs+' classifier epochs · '+sample.config.ae_epochs+' maximum autoencoder epochs · Seed '+sample.config.seed+'. Training time and file size are shared across noise levels.';
}
el('metric').onchange=el('sort').onchange=draw;draw();
</script></html>"""


def write_report(folder):
    records = []
    for file in sorted(Path(folder).glob("*.json")):
        record = json.loads(file.read_text())
        record.pop("history")
        records.append(record)
    if not records:
        raise ValueError("No experiment records")
    payload = json.dumps(records, allow_nan=False).replace("<", r"\u003c")
    (Path(folder) / "comparison.html").write_text(
        PAGE.replace("RECORDS", payload), encoding="utf-8"
    )
