"use strict";
const $=id=>document.getElementById(id);
const names={dense:"Dense network",pca:"PCA",ae:"Shallow AE",deep:"Deep AE",dae:"Denoising AE",cnn:"CNN"};
const colors={dense:"#5776d8",pca:"#09977e",ae:"#d9792e",deep:"#a04bc5",dae:"#6246dd",cnn:"#187caa"};
const keys=Object.keys(names), pct=v=>(v*100).toFixed(1)+"%";
const icons={reset:"M3 11a9 9 0 1 1 2 7 M3 4v7h7",down:"M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",trash:"M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7",shuffle:"M3 6h3q3 0 6 6t6 6h3m-4-4 4 4-4 4M3 18h3q2 0 4-3m4-6q2-3 4-3h3m-4-4 4 4-4 4",sliders:"M3 7h3m4 0h11M3 17h10m4 0h4M10 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0m7 10a2 2 0 1 1-4 0 2 2 0 1 1 4 0"};
function icon(name){return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[name]+'"/></svg>'}
document.querySelectorAll("[data-icon]").forEach(el=>el.innerHTML=icon(el.dataset.icon));
const canvas=$("digit"), ctx=canvas.getContext("2d",{willReadFrequently:true});
const indices=Object.fromEntries(digits.map(d=>[d,d==="8"?Math.min(8,samples[d].length-1):0]));
let clean,noisy,mode,label="8",seed=42,results={},active=new Set(keys),expanded=null,historyStack=[],drawing=false,upload=null,frame=0;
const clamp=v=>Math.max(0,Math.min(v,1));
function paint(c,x){
  const g=c.getContext("2d"), side=c.width/28;
  g.clearRect(0,0,c.width,c.height);
  for(let i=0;i<784;i++){
    g.fillStyle="rgba(255,255,255,"+clamp(x[i])+")";
    g.fillRect(i%28*side,Math.floor(i/28)*side,side,side);
  }
}
function thumbnail(x){
  const c=document.createElement("canvas");c.width=c.height=28;paint(c,x);return c;
}
function zoom(name,x){
  $("detail").textContent=name;
  $("large").replaceChildren();
  for(const [caption,v] of [["Clean",clean],["Noisy",noisy],...(x===noisy?[]:[["Reconstructed",x]])]){
    const div=document.createElement("div");div.append(thumbnail(v),caption);$("large").append(div);
  }
  if(x!==noisy){
    const div=document.createElement("div");
    div.append(colorMap(x.map((v,i)=>Math.abs(v-clean[i])),28,null,false),"Absolute error");
    $("large").append(div);
  }
  $("zoom").showModal();
}
$("close").onclick=()=>$("zoom").close();
function tile(name,x,sub){
  const b=document.createElement("button"), caption=document.createElement("span");
  caption.textContent=sub;b.className="tile";b.disabled=!clean;b.append(thumbnail(x),name,caption);
  b.onclick=()=>zoom(name,x);$("recons").append(b);
}
function best(p){return digits[p.indexOf(Math.max(...p))]}
function guess(d){
  const match=mode==="sample"?(d===label?"hit":"miss"):"";
  return '<span><b class="guess '+match+'">'+d+'</b></span>';
}
function rows(){
  $("predictions").replaceChildren();
  for(const key of keys){
    if(!active.has(key))continue;
    const r=results[key], row=document.createElement("button");
    row.className="row";row.style.setProperty("--color",colors[key]);row.disabled=!r;
    row.setAttribute("aria-expanded",String(expanded===key));
    const score=r?Math.max(...r.probs):0;
    row.innerHTML='<span class="model"><i class="dot"></i>'+names[key]+'</span>'+
      (r?guess(best(r.before))+guess(best(r.probs)):"<span>—</span><span>—</span>")+
      '<span class="conf"><span class="track"><i style="width:'+pct(score)+'"></i></span><span class="value">'+(r?pct(score):"—")+'</span></span>';
    row.onclick=()=>{expanded=expanded===key?null:key;rows()};
    $("predictions").append(row);
    if(r&&expanded===key){
      const detail=document.createElement("div");detail.className="probs";
      detail.innerHTML=digits.map((d,i)=>"<span><b>Digit "+d+"</b>"+pct(r.probs[i])+"</span>").join("");
      $("predictions").append(detail);
    }
  }
  $("count").textContent=active.size;
}
function render(){
  const level=+$("level").value/100, kind=$("kind").value;
  $("amount").textContent=Math.round(level*100)+"%";
  $("noiseHelp").textContent={gaussian:"Adds standard Gaussian noise to selected pixels. Only the preview is clipped.",mask:"Sets selected pixels to black, removing parts of the digit.","salt-pepper":"Replaces selected pixels with black or white at random."}[kind];
  $("inspectInput").disabled=$("explain").disabled=$("save").disabled=!clean;
  $("recons").replaceChildren();results={};
  const blank=new Float32Array(784);
  noisy=clean?corrupt(clean,kind,level,seed):blank;
  tile("Noisy input",noisy,clean?$("amount").textContent+" selected":"—");
  for(const key of keys){
    let r;
    if(clean){
      r=infer(key,noisy);r.before=level?infer(key,clean).probs:r.probs;
      results[key]=r;
    }
    if(["ae","deep","dae","pca"].includes(key)){
      if(r)r.mse=r.reconstruction.reduce((sum,v,i)=>sum+(v-clean[i])**2,0)/784;
      tile(names[key],r?r.reconstruction:blank,r?"MSE "+r.mse.toFixed(4):"—");
    }
  }
  rows();
}
function schedule(){cancelAnimationFrame(frame);frame=requestAnimationFrame(render)}
$("kind").onchange=$("level").oninput=schedule;
$("reroll").onclick=()=>{seed=(seed+1)>>>0;render()};
$("choices").innerHTML=keys.map(k=>'<label><input type="checkbox" checked value="'+k+'"> '+names[k]+'</label>').join("");
$("select").onclick=()=>$("choices").hidden=!$("choices").hidden;
$("choices").onchange=e=>{
  const box=e.target;
  if(box.checked)active.add(box.value);
  else if(active.size>1)active.delete(box.value);else box.checked=true;
  rows();
};
function sample(){
  clean=decode(samples[label][indices[label]]);
  paint(canvas,clean);
  $("pick").querySelectorAll("[data-digit]").forEach(b=>b.classList.toggle("active",b.dataset.digit===label));
  $("message").textContent="Validation sample "+(indices[label]+1)+" of "+samples[label].length+" for digit "+label+".";
  render();
}
for(const d of digits){
  const b=document.createElement("button");b.dataset.digit=d;b.textContent=d;
  b.onclick=()=>{label=d;sample()};$("pick").append(b);
}
const shuffle=document.createElement("button");shuffle.innerHTML=icon("shuffle");shuffle.title="Next example";shuffle.setAttribute("aria-label","Next example");
shuffle.onclick=()=>{indices[label]=(indices[label]+1)%samples[label].length;sample()};$("pick").append(shuffle);

// Crop foreground and center its intensity centroid, preserving the aspect ratio.
function normalize(image){
  const {width:w,height:h,data}=image, gray=new Float32Array(w*h);
  let border=0,count=0;
  for(let i=0;i<gray.length;i++){
    const a=data[4*i+3]/255;
    gray[i]=(.299*data[4*i]+.587*data[4*i+1]+.114*data[4*i+2])*a/255;
    if(i<w||i>=w*(h-1)||i%w===0||i%w===w-1){border+=gray[i];count++}
  }
  const invert=border/count>.5;
  let left=w,right=0,top=h,bottom=0,mass=0,sx=0,sy=0;
  for(let i=0;i<gray.length;i++){
    const v=gray[i]=clamp(((invert?1-gray[i]:gray[i])-.12)/.88);
    if(v<.14)continue;
    const x=i%w,y=Math.floor(i/w);
    left=Math.min(left,x);right=Math.max(right,x);top=Math.min(top,y);bottom=Math.max(bottom,y);
    mass+=v;sx+=x*v;sy+=y*v;
  }
  if(!mass)return null;
  const scale=20/Math.max(right-left+1,bottom-top+1);
  const out=new Float32Array(784);
  for(let y=top;y<=bottom;y++)for(let x=left;x<=right;x++){
    const x0=(x-sx/mass-.5)*scale+14,y0=(y-sy/mass-.5)*scale+14;
    for(let j=Math.max(0,Math.floor(y0));j<Math.min(28,y0+scale);j++)
      for(let i=Math.max(0,Math.floor(x0));i<Math.min(28,x0+scale);i++)
        out[28*j+i]+=gray[y*w+x]*(Math.min(i+1,x0+scale)-Math.max(i,x0))*(Math.min(j+1,y0+scale)-Math.max(j,y0));
  }
  return out;
}
function drawState(){
  $("undo").disabled=!historyStack.length;
  $("hint").hidden=!!clean;$("hint").textContent="Draw a digit here";
  $("message").textContent="Supported digits: 1, 3, 4, 8 and 9.";
  render();
}
function restoreDrawing(){
  ctx.clearRect(0,0,392,392);
  if(historyStack.length)ctx.putImageData(historyStack.at(-1),0,0);
  clean=historyStack.length?normalize(historyStack.at(-1)):null;
  drawState();
}
$("undo").onclick=()=>{historyStack.pop();restoreDrawing()};
$("clear").onclick=()=>{historyStack=[];restoreDrawing()};
function stroke(e){
  const box=canvas.getBoundingClientRect();
  ctx.lineTo((e.clientX-box.left)*392/box.width,(e.clientY-box.top)*392/box.height);ctx.stroke();
}
canvas.onpointerdown=e=>{
  if(mode==="upload"){ $("file").click();return }
  if(mode!=="draw"||drawing)return;
  e.preventDefault();canvas.setPointerCapture(e.pointerId);drawing=true;$("hint").hidden=true;
  ctx.beginPath();ctx.strokeStyle="white";ctx.lineWidth=+$("brush").value;ctx.lineCap=ctx.lineJoin="round";stroke(e);stroke(e);
};
canvas.onpointermove=e=>{if(drawing&&canvas.hasPointerCapture(e.pointerId))stroke(e)};
canvas.onlostpointercapture=()=>{
  if(!drawing)return;
  drawing=false;
  const image=ctx.getImageData(0,0,392,392);
  historyStack.push(image);if(historyStack.length>25)historyStack.shift();
  clean=normalize(image);drawState();
};
function showUpload(){
  clean=upload;paint(canvas,clean||new Float32Array(784));$("hint").hidden=!!clean;
  $("hint").textContent="Drop an image or click here";
  $("message").textContent="One digit on a plain background. PNG, JPEG or WebP · 1, 3, 4, 8, 9 only.";
  render();
}
let pending=0;
async function load(file){
  if(!file)return;
  const token=++pending;
  try{
    if(!["image/png","image/jpeg","image/webp"].includes(file.type)||file.size>10000000)throw Error();
    const img=await createImageBitmap(file);
    if(token!==pending){img.close();return}
    const c=document.createElement("canvas"), s=Math.min(1,512/Math.max(img.width,img.height));
    c.width=Math.max(1,Math.round(img.width*s));c.height=Math.max(1,Math.round(img.height*s));
    const g=c.getContext("2d");
    g.drawImage(img,0,0,c.width,c.height);img.close();
    const pixels=g.getImageData(0,0,c.width,c.height);
    let opaque=0,light=0;
    for(let i=0;i<pixels.data.length;i+=4)if(pixels.data[i+3]>128){opaque++;light+=pixels.data[i]}
    if(light<opaque*128){
      g.globalCompositeOperation="destination-over";g.fillStyle="white";g.fillRect(0,0,c.width,c.height);
    }
    upload=normalize(g.getImageData(0,0,c.width,c.height));
    if(!upload)throw Error();
    if(mode==="upload")showUpload();
  }catch{
    if(token!==pending)return;
    upload=null;
    if(mode==="upload"){showUpload();$("message").textContent="No digit found. Try a high-contrast PNG, JPEG or WebP under 10 MB."}
  }
}
$("file").onchange=e=>{load(e.target.files[0]);e.target.value=""};
$("choose").onclick=()=>$("file").click();
canvas.ondragover=e=>e.preventDefault();
canvas.ondrop=e=>{e.preventDefault();switchMode("upload");load(e.dataTransfer.files[0])};
function switchMode(next){
  mode=next;
  $("sources").querySelectorAll("button").forEach(b=>b.classList.toggle("active",b.dataset.mode===mode));
  canvas.classList.toggle("pen",mode==="draw");
  $("pick").hidden=mode!=="sample";$("clear").hidden=$("drawing").hidden=mode!=="draw";
  $("uploading").hidden=mode!=="upload";$("hint").hidden=true;
  if(mode==="sample")sample();else if(mode==="draw")restoreDrawing();else showUpload();
}
$("sources").onclick=e=>{if(e.target.dataset.mode)switchMode(e.target.dataset.mode)};
$("reset").onclick=()=>{
  pending++;upload=expanded=null;historyStack=[];seed=42;label="8";active=new Set(keys);
  for(const d of digits)indices[d]=d==="8"?Math.min(8,samples[d].length-1):0;
  $("choices").hidden=true;$("choices").querySelectorAll("input").forEach(b=>b.checked=true);
  $("level").value=20;$("kind").value="gaussian";$("brush").value=30;switchMode("sample");
};
$("save").onclick=()=>{
  render();
  const data={mode,label:mode==="sample"?label:null,kind:$("kind").value,level:+$("level").value/100,seed,digits,
    clean:Array.from(clean),noisy:Array.from(noisy),models:{}};
  for(const key of active){
    const r=results[key];
    data.models[key]={checkpoint:models[key].file,clean:best(r.before),prediction:best(r.probs),cleanScores:r.before,scores:r.probs,mse:r.mse,reconstruction:r.reconstruction?Array.from(r.reconstruction):undefined};
  }
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:"application/json"}));
  a.download="latentlens-experiment.json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
function table(head,rows){
  return "<table><tr>"+head.map(x=>"<th>"+x+"</th>").join("")+"</tr>"+rows.map(row=>"<tr>"+row.map(x=>"<td>"+x+"</td>").join("")+"</tr>").join("")+"</table>";
}
function curves(){
  const data=bundle.robustness, vals=data.results.filter(r=>r.kind===$("metric").value);
  const levels=Array.from(new Set(vals.map(r=>r.probability)));
  const x=q=>55+815*q/Math.max(...levels),y=a=>265-242*a;
  let svg='<svg viewBox="0 0 910 305" role="img" aria-label="Validation accuracy versus corruption probability">';
  for(let i=0;i<=100;i+=20)svg+='<path stroke="#e5e6ed" d="M55 '+y(i/100)+'H870"/><text x="6" y="'+(y(i/100)+4)+'">'+i+'%</text>';
  for(const q of levels)svg+='<text text-anchor="middle" x="'+x(q)+'" y="290">'+Math.round(q*100)+'%</text>';
  const rows=keys.map(k=>{
    const series=vals.filter(v=>v.model.endsWith("-"+k));
    svg+='<polyline fill="none" stroke="'+colors[k]+'" stroke-width="2.5" points="'+series.map(v=>x(v.probability)+","+y(v.accuracy)).join(" ")+'"/>';
    for(const v of series)svg+='<circle cx="'+x(v.probability)+'" cy="'+y(v.accuracy)+'" r="4" fill="'+colors[k]+'"><title>'+names[k]+" · "+pct(v.accuracy)+" accuracy</title></circle>";
    return ['<span style="color:'+colors[k]+'">●</span> '+names[k],...series.map(v=>pct(v.accuracy))];
  });
  $("curves").innerHTML=svg+"</svg>"+table(["Model",...levels.map(q=>Math.round(q*100)+"% noise")],rows);
  $("about").textContent="Accuracy across "+data.validation_count.toLocaleString()+" validation images and "+data.noise_seeds.length+" corruption seeds. The clean baseline uses one pass.";
}
function timing(){
  const data=bundle.benchmark, vals=data.results.filter(r=>r.operation===$("operation").value);
  const groups=Array.from(new Set(vals.map(r=>r.batch)));
  $("speed").innerHTML=table(["Batch size","Original NumPy","Optimized NumPy","PyTorch","NumPy speedup"],groups.map(b=>{
    const group=vals.filter(v=>v.batch===b), get=k=>group.find(r=>r.engine===k);
    return [b,...["phase2","numpy","torch"].map(k=>get(k).median_ms.toFixed(3)+" ms"),get("numpy").speedup_vs_phase2.toFixed(2)+"×"];
  }));
  $("conditions").textContent="Median CPU time per batch over "+data.repeats+" repeats on "+data.cpu+" with one thread. These timings were recorded in Python, outside this browser.";
}
$("metric").innerHTML=$("kind").innerHTML;
$("metric").onchange=curves;$("operation").onchange=timing;
$("bench").hidden=!bundle.robustness&&!bundle.benchmark;
$("rob").hidden=!bundle.robustness;$("performance").hidden=!bundle.benchmark;
function view(stats){
  $("inspector").hidden=$("atlas").hidden=true;
  $("explain").classList.remove("active");$("space").classList.remove("active");
  $("lab").hidden=stats;$("stats").hidden=!stats;
  $("play").classList.toggle("active",!stats);$("bench").classList.toggle("active",stats);
  if(stats){
    if(bundle.robustness)curves();
    if(bundle.benchmark)timing();
  }
}
$("bench").onclick=()=>view(true);$("play").onclick=()=>view(false);
switchMode("sample");
