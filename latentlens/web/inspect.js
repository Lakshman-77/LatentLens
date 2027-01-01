
// Shared display scale for class evidence, activation strength and absolute error.
const palette=[[21,23,41],[85,49,161],[207,62,131],[255,130,63],[255,237,134]];
function rgb(t){
  const a=clamp(t)*4,i=Math.min(3,Math.floor(a));
  return palette[i].map((v,j)=>Math.round(v+(palette[i+1][j]-v)*(a-i)));
}
function colorMap(values,side,background=null,normalize=true){
  const canvas=document.createElement("canvas"),g=canvas.getContext("2d");
  const n=background?28:side;
  canvas.width=canvas.height=n;
  const image=g.createImageData(n,n);
  const scale=normalize?values.reduce((a,b)=>Math.max(a,b),1e-12):1;
  for(let p=0;p<n*n;p++){
    const x=Math.max(0,(p%n+.5)*side/n-.5),y=Math.max(0,(Math.floor(p/n)+.5)*side/n-.5);
    const left=Math.floor(x),top=Math.floor(y),dx=x-left,dy=y-top;
    const at=(a,b)=>values[Math.min(b,side-1)*side+Math.min(a,side-1)];
    const value=((at(left,top)*(1-dx)+at(left+1,top)*dx)*(1-dy)+(at(left,top+1)*(1-dx)+at(left+1,top+1)*dx)*dy)/scale;
    const color=rgb(value);
    if(background)for(let c=0;c<3;c++)color[c]=.61*color[c]+.39*(clamp(background[p])*255+10);
    image.data.set([...color,255],4*p);
  }
  g.putImageData(image,0,0);
  return canvas;
}
function figure(c,caption){
  const div=document.createElement("div");div.className="figure";div.append(c,caption);return div;
}
function framed(c,rect,dash=false){
  const result=document.createElement("canvas"),g=result.getContext("2d");
  result.width=result.height=336;
  g.imageSmoothingEnabled=false;g.drawImage(c,0,0,336,336);
  if(rect){
    const [l,t,r,b]=rect.map(v=>v*336/c.width);
    g.strokeStyle=dash?"#fff":"#55ffb1";g.lineWidth=4;
    if(dash)g.setLineDash([8,5]);
    g.strokeRect(l+2,t+2,r-l-4,b-t-4);
  }
  return result;
}
function openPanel(id){
  view(false);$("lab").hidden=true;$(id).hidden=false;
  $("play").classList.remove("active");
  $(id==="atlas"?"space":"explain").classList.add("active");
  window.scrollTo(0,0);
}
let trace,cnn,input,stage=2,channel=0,cell=0;
function inspect(noise){
  if(!clean)return;
  render();openPanel("inspector");
  input=noise?noisy:clean;
  $("useClean").classList.toggle("active",!noise);$("useNoise").classList.toggle("active",noise);
  trace=[];cnn=infer("cnn",input,trace);
  const predicted=best(cnn.probs);
  $("cnnScore").textContent="CNN predicts "+predicted+" · "+pct(Math.max(...cnn.probs));
  $("sourceImg").replaceChildren(thumbnail(input),noise?$("amount").textContent+" · "+$("kind").selectedOptions[0].textContent:"Clean input");
  $("classes").replaceChildren();
  digits.forEach((d,i)=>{
    const b=document.createElement("button"),heat=gradcam(trace,cnn,i);
    const score=document.createElement("b");score.textContent=pct(cnn.probs[i]);
    b.append(colorMap(heat,8,input,false),"Digit "+d,score);
    b.onclick=()=>{
      for(const el of $("classes").children)el.classList.toggle("active",el===b);
      $("overlay").replaceChildren(colorMap(heat,8,input,false),"Grad-CAM · "+d);
      $("camHelp").textContent=Math.max(...heat)>0?
        "Warm areas highlight positive evidence for digit "+d+" at the last convolution. Each heatmap uses its own scale. Select another digit to compare.":"No positive Grad-CAM response for digit "+d+".";
    };
    $("classes").append(b);if(predicted===d)b.click();
  });
  $("flow").replaceChildren();
  ["Conv 1 + ReLU","Max pool 1","Conv 2 + ReLU","Max pool 2","Dense + ReLU","Softmax"].forEach((name,i)=>{
    const b=document.createElement("button"),size=document.createElement("small"),t=trace[i];
    size.textContent=t?[t.side,t.side,t.channels].join(" × "):i===4?cnn.code.length+" neurons":"5 classes";
    b.append(name,size);b.onclick=()=>showStage(i);$("flow").append(b);
  });
  showStage(stage);
}
$("inspectInput").onclick=$("explain").onclick=$("useNoise").onclick=()=>inspect(true);
$("useClean").onclick=()=>inspect(false);
$("back").onclick=()=>view(false);

function showStage(i){
  stage=i;
  Array.from($("flow").children).forEach((el,k)=>el.classList.toggle("active",i===k));
  $("spatial").hidden=i>=4;$("denseLayer").hidden=i<4;
  const values=i<4?trace[i].values:i===4?cnn.code:cnn.probs;
  $("sparsity").textContent=values.filter(v=>v>0).length+" / "+values.length+" active";
  if(i===5){
    $("denseLayer").innerHTML=table(["Digit","Logit","Probability"],digits.map((d,j)=>[d,cnn.logits[j].toFixed(3),pct(cnn.probs[j])]));
  }else if(i===4){
    const peak=Math.max(...values);
    $("denseLayer").innerHTML="<b>Hidden activations</b><div class='neurons'>"+Array.from(values,(v,j)=>'<i title="Unit '+(j+1)+' · '+v.toFixed(4)+'" style="background:rgb('+rgb(v/(peak||1))+')"></i>').join("")+'</div><p class="small">Brighter cells have higher activations. Peak unit '+(values.indexOf(peak)+1)+' · '+peak.toFixed(3)+'</p>';
  }else{
    const t=trace[i];
    const maps=Array.from({length:t.channels},(_,index)=>{
      const data=values.filter((_,p)=>p%t.channels===index);
      return {index,data,mean:data.reduce((a,b)=>a+b,0)/data.length};
    });
    if($("sortMaps").value==="mean")maps.sort((a,b)=>b.mean-a.mean);
    $("channels").replaceChildren();
    for(const m of maps){
      const b=document.createElement("button");b.dataset.index=m.index;
      b.title="Channel "+(m.index+1)+" · mean "+m.mean.toFixed(3);
      b.append(colorMap(m.data,t.side),"Ch "+(m.index+1));
      b.onclick=()=>{channel=m.index;showCell(m.data.indexOf(Math.max(...m.data)))};
      $("channels").append(b);
    }
    channel=values.indexOf(values.reduce((a,b)=>Math.max(a,b),0))%t.channels;
    $("peak").click();
  }
}
$("sortMaps").onchange=()=>showStage(stage);
$("peak").onclick=()=>{
  const t=trace[stage],v=t.values.filter((_,p)=>p%t.channels===channel);
  showCell(v.indexOf(Math.max(...v)));
};
function showCell(index){
  cell=index;
  const t=trace[stage],n=t.side,x=index%n,y=Math.floor(index/n);
  const map=t.values.filter((_,p)=>p%t.channels===channel);
  const gradient=neuronGradient(trace,stage,channel,index),{gm,box}=gradientPatch(gradient);
  const bounds=bundle.fields[stage][index];
  for(const b of $("channels").children)b.classList.toggle("active",+b.dataset.index===channel);
  $("neuron").textContent="Channel "+(channel+1)+" · neuron view";
  const activation=framed(colorMap(map,n),[x,y,x+1,y+1]);
  activation.tabIndex=0;activation.style.cursor="crosshair";
  activation.setAttribute("aria-label","Activation grid. Use arrow keys to select a neuron.");
  activation.onclick=e=>{
    const box=activation.getBoundingClientRect(),at=v=>Math.max(0,Math.min(n-1,Math.floor(n*v)));
    showCell(at((e.clientY-box.top)/box.height)*n+at((e.clientX-box.left)/box.width));
  };
  activation.onkeydown=e=>{
    const move={ArrowLeft:x?-1:0,ArrowUp:y?-n:0,ArrowRight:x<n-1?1:0,ArrowDown:y<n-1?n:0}[e.key];
    if(move!==undefined){e.preventDefault();showCell(cell+move);$("images").querySelector("canvas").focus({preventScroll:true})}
  };
  $("images").replaceChildren(figure(activation,"Activation"),figure(framed(thumbnail(input),bounds,true),"Receptive field"),figure(framed(colorMap(gm,28),box),"Guided backprop"));
  $("cellInfo").textContent="Row "+(y+1)+" · Column "+(x+1)+" · Activation "+map[index].toFixed(3);
  const size=bounds[2]-bounds[0];
  $("fieldHelp").textContent="This unit sees a "+size+" × "+size+" pixel patch. "+(box?"Its smoothed absolute guided gradient peaks inside the green region (50% threshold).":"This neuron has no guided response. Try another location or channel.");
}

// Project the current input into the same fitted display plane as validation examples.
const cloud=bundle.atlas, ink=["#5e49dc","#0e9882","#d46a1e","#b83787","#217db9"];
for(const k of keys)$("embedding").add(new Option(names[k],k));
$("embedding").value="cnn";
function project(space,code){
  const point=[0,0];
  for(let i=0;i<code.length;i++)for(let j=0;j<2;j++)
    point[j]+=(code[i]-space.mean[i])*space.basis[i][j];
  return point;
}
function atlasImage(i){
  return Float32Array.from(atob(cloud.images[i]),v=>v.charCodeAt(0)/255);
}
function loadPoint(i){
  label=digits[cloud.labels[i]];
  const current=atlasImage(i);
  const bytes=new Uint8Array(current.buffer);
  const text=btoa(String.fromCharCode(...bytes));
  let at=samples[label].indexOf(text);
  if(at<0){at=samples[label].length;samples[label].push(text)}
  indices[label]=at;$("level").value=0;switchMode("sample");view(false);
  window.scrollTo(0,0);
}
function drawSpace(){
  const tsne=$("projection").selectedIndex===1;
  const k=$("embedding").value,space=models[k].space,points=tsne?space.tsne:space.points;
  const live=clean&&!tsne?[project(space,infer(k,clean).code),project(space,infer(k,noisy).code)]:[];
  const range=[...points,...live];
  const domain=[0,1].map(j=>[Math.min(...range.map(p=>p[j])),Math.max(...range.map(p=>p[j]))]);
  function xy(p){
    const t=p.map((v,i)=>(v-domain[i][0])/(domain[i][1]-domain[i][0]||1));
    return [36+t[0]*555,300-t[1]*277];
  }
  $("variance").textContent=tsne?"Local neighborhoods":pct(space.variance)+" variance shown";
  let svg='<svg viewBox="0 0 620 334" aria-label="Two-dimensional feature projection">';
  for(let x=60;x<620;x+=60)svg+='<path stroke="#e9e8f4" d="M'+x+' 0v310"/>';
  for(let y=30;y<310;y+=40)svg+='<path stroke="#e9e8f4" d="M20 '+y+'h600"/>';
  if(!tsne)svg+='<text x="290" y="326">PC 1</text><text transform="translate(16 181) rotate(-90)">PC 2</text>';
  points.forEach((p,i)=>{
    const [x,y]=xy(p),actual=cloud.labels[i],pred=space.prediction[i];
    svg+='<circle data-id="'+i+'" cx="'+x+'" cy="'+y+'" r="4.5" fill="'+ink[actual]+'" stroke="'+(actual===pred?"none":"#17142c")+'"><title>True '+digits[actual]+' · predicted '+digits[pred]+'</title></circle>';
  });
  live.forEach((p,i)=>{
    const [x,y]=xy(p);
    svg+='<circle pointer-events="none" cx="'+x+'" cy="'+y+'" r="'+(i?8:12)+'" stroke="'+(i?"#ed5526":"#19172a")+'" stroke-width="3" fill="none"/>';
  });
  $("plot").innerHTML=svg+"</svg>";
  $("legend").innerHTML=digits.map((d,i)=>'<span><i class="dot" style="--color:'+ink[i]+'"></i>'+d+'</span>').join("")+(live.length?'<span>◯ Clean</span><span style="color:#d6431d">◯ Noisy</span>':"");
  $("projectionHelp").textContent="PCA projection of "+space.mean.length+(k==="dense"||k==="cnn"?" hidden activations":" encoded features")+" on "+points.length+" clean validation images. Color indicates the true digit. Dark outlines mark errors. Nearby points can differ in the original space.";
  if(tsne)$("projectionHelp").textContent="t-SNE of "+points.length+" validation examples. Color shows the true digit and outlines mark errors. Compare local neighbors only. Switch to PCA for live input markers.";
  function selectCases(ids,title){
    const chosen=new Set(ids);
    $("selection").textContent=title+" · "+ids.length;
    $("plot").querySelectorAll("[data-id]").forEach(c=>c.style.opacity=chosen.has(+c.dataset.id)?".9":".23");
    $("cases").replaceChildren();
    for(const i of ids){
      const b=document.createElement("button");
      b.append(thumbnail(atlasImage(i)),digits[cloud.labels[i]]+" → "+digits[space.prediction[i]]);
      b.title="True digit → prediction. Open in playground.";b.onclick=()=>loadPoint(i);
      $("cases").append(b);
    }
    if(!ids.length)$("cases").textContent="No examples in this group.";
  }
  const all=points.map((_,i)=>i);
  $("plot").onclick=e=>{
    const dot=e.target.closest("[data-id]");
    if(dot)selectCases([+dot.dataset.id],"Selected point");
  };
  $("matrix").innerHTML="<span></span>"+digits.map(d=>"<b>"+d+"</b>").join("");
  space.counts.forEach((row,i)=>{
    const head=document.createElement("b");head.textContent=digits[i];$("matrix").append(head);
    row.forEach((count,j)=>{
      const b=document.createElement("button"),rate=space.rates[i][j];
      b.textContent=$("units").selectedIndex?pct(rate):count;
      b.style.background=i===j?"rgba(101,73,220,"+(.09+.76*rate)+")":count?"#ffe4d7":"#f5f6fa";
      if(i===j&&rate>.58)b.style.color="white";
      b.title="True "+digits[i]+" · predicted "+digits[j];b.setAttribute("aria-label",b.title+" · "+b.textContent);
      b.onclick=()=>selectCases(all.filter(t=>cloud.labels[t]===i&&space.prediction[t]===j),digits[i]+" → "+digits[j]);
      $("matrix").append(b);
    });
  });
  const pair=space.most_common;
  $("facts").textContent=space.errors+" errors in "+points.length+" examples."+(pair?" Most frequent mistake: "+digits[pair[0]]+" → "+digits[pair[1]]+".":"");
  $("errors").onclick=()=>selectCases(all.filter(i=>space.prediction[i]!==cloud.labels[i]),"Misclassifications");
  $("allPoints").onclick=()=>selectCases(all,"All examples");
  if(space.errors)$("errors").click();else $("allPoints").click();
}
$("space").onclick=()=>{render();openPanel("atlas");drawSpace()};
$("projection").hidden=!models.cnn.space.tsne;
$("projection").onchange=$("embedding").onchange=$("units").onchange=drawSpace;
