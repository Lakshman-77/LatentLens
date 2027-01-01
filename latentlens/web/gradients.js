
// DL5B Grad-CAM uses the target logit and post-ReLU maps before the last pool.
function gradcam(trace,output,target){
  const w=models.cnn.weights, hidden=output.code;
  const [, ,conv,pool]=trace, weights=new Float64Array(conv.channels);
  for(let p=0;p<pool.values.length;p++){
    let gradient=0;
    for(let j=0;j<hidden.length;j++)if(hidden[j]>0)
      gradient+=w.W2.data[p*hidden.length+j]*w.W3.data[j*digits.length+target];
    weights[p%conv.channels]+=gradient/(conv.side**2);
  }
  const heat=new Float64Array(conv.side**2);
  for(let i=0;i<conv.values.length;i++)heat[Math.floor(i/conv.channels)]+=weights[i%conv.channels]*conv.values[i];
  const scale=Math.max(0,...heat)+1e-8;
  return heat.map(v=>Math.max(0,v)/scale);
}

// Scatter one neuron's gradient through the selected pooling switches and filters.
function neuronGradient(trace,layer,channel,cell,guided=true){
  let delta=new Float64Array(trace[layer].values.length);
  delta[cell*trace[layer].channels+channel]=1;
  for(let i=layer;i>=0;i--){
    const {side,channels,values,winners}=trace[i];
    if(winners){
      const input=new Float64Array(trace[i-1].values.length);
      for(let p=0;p<delta.length;p++)input[winners[p]]+=delta[p];
      delta=input;
      continue;
    }
    const filter=models.cnn.weights["W"+i/2], [,depth,k]=filter.shape;
    const input=new Float64Array((side+k-1)**2*depth);
    for(let p=0;p<delta.length;p++){
      const dy=delta[p];
      if(!dy||values[p]<=0||(guided&&dy<0))continue;
      const position=Math.floor(p/channels), row=Math.floor(position/side),col=position%side;
      let wi=(p%channels)*depth*k*k;
      for(let c=0;c<depth;c++)for(let a=0;a<k;a++)for(let b=0;b<k;b++)
        input[((row+a)*(side+k-1)+col+b)*depth+c]+=dy*filter.data[wi++];
    }
    delta=input;
  }
  return delta;
}

// Three-pixel smoothing and the connected half-peak region from DL5B Q2b.
function gradientPatch(gradient){
  const gm=new Float64Array(784), edge=v=>Math.min(27,Math.max(0,v));
  for(let p=0;p<784;p++)for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++)
    gm[p]+=Math.abs(gradient[28*edge(Math.floor(p/28)+i)+edge(p%28+j)])/9;
  const peak=Math.max(...gm);
  if(!peak)return {gm,box:null};
  const queue=[gm.indexOf(peak)],seen=new Set(queue);
  let l=28,t=28,r=0,b=0;
  for(const p of queue){
    const x=p%28,y=Math.floor(p/28);
    l=Math.min(l,x);t=Math.min(t,y);r=Math.max(r,x+1);b=Math.max(b,y+1);
    for(const q of [x?p-1:-1,x<27?p+1:-1,p-28,p+28])
      if(gm[q]>=peak*.5&&!seen.has(q)){seen.add(q);queue.push(q)}
  }
  return {gm,box:[l,t,r,b]};
}
