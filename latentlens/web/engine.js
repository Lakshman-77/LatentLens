"use strict";
const decode = text => new Float32Array(Uint8Array.from(atob(text), c => c.charCodeAt(0)).buffer);
const {models,digits,samples}=bundle;
for(const model of Object.values(models)){
  for(const a of Object.values(model.weights)) a.data=decode(a.data);
}

// Weight matrices use the row-major layout of the original NumPy checkpoints.
function linear(x,w,b,activation){
  const width=w.shape[1], y=new Float64Array(b.data);
  for(let i=0;i<x.length;i++){
    if(x[i]===0)continue;
    for(let j=0;j<width;j++) y[j]+=x[i]*w.data[i*width+j];
  }
  if(activation) for(let i=0;i<width;i++) y[i]=activation(y[i]);
  return y;
}
function softmax(logits){
  const peak=Math.max(...logits), z=logits.map(v=>Math.exp(v-peak));
  const sum=z.reduce((a,b)=>a+b,0);
  return Array.from(z,v=>v/sum);
}

// A5A valid convolutions followed by ReLU and nonoverlapping max pooling.
function block(x,side,w,b,trace){
  const [filters,channels,k]=w.shape, n=(side-k+1)/2;
  const pool=new Float64Array(n*n*filters);
  const maps=trace&&new Float64Array(4*n*n*filters), winners=trace&&new Int32Array(pool.length);
  for(let f=0;f<filters;f++){
    for(let row=0;row<n*2;row++)for(let col=0;col<n*2;col++){
      let sum=b.data[f], wi=f*channels*k*k;
      for(let c=0;c<channels;c++)for(let i=0;i<k;i++){
        let p=((row+i)*side+col)*channels+c;
        for(let j=0;j<k;j++,p+=channels) sum+=x[p]*w.data[wi++];
      }
      const idx=((row>>1)*n+(col>>1))*filters+f;
      const pos=(row*2*n+col)*filters+f;
      if(trace)maps[pos]=Math.max(sum,0);
      if(sum>pool[idx] || (!(row%2||col%2) && trace)){
        pool[idx]=Math.max(sum,0);
        if(trace)winners[idx]=pos;
      }
    }
  }
  if(trace)trace.push({values:maps,side:n*2,channels:filters},{values:pool,side:n,channels:filters,winners});
  return pool;
}

function infer(key,x,trace){
  const w=models[key].weights;
  let z=x, reconstruction=null;
  if(key==="cnn"){
    z=block(block(x,28,w.W0,w.b0,trace),12,w.W1,w.b1,trace);
    z=linear(z,w.W2,w.b2,v=>Math.max(0,v));
    const logits=linear(z,w.W3,w.b3);
    return {probs:softmax(logits),reconstruction,code:z,logits};
  }
  if(key==="pca"){
    const dim=w.basis.shape[1], Q=w.basis.data, mu=w.mean.data;
    z=new Float64Array(dim);
    reconstruction=new Float64Array(mu);
    for(let i=0;i<784;i++)for(let j=0;j<dim;j++)z[j]+=(x[i]-mu[i])*Q[i*dim+j];
    for(let i=0;i<784;i++)for(let j=0;j<dim;j++)reconstruction[i]+=z[j]*Q[i*dim+j];
  }
  if(w.ae_W0){
    if(key==="deep"){
      z=linear(linear(z,w.ae_W0,w.ae_b0,Math.tanh),w.ae_W1,w.ae_b1);
      reconstruction=linear(linear(z,w.ae_W2,w.ae_b2,Math.tanh),w.ae_W3,w.ae_b3);
    }else{
      z=linear(x,w.ae_W0,w.ae_b0);
      reconstruction=linear(z,w.ae_W1,w.ae_b1);
    }
  }
  let code=z;
  for(let i=0;w["W"+i];i++){
    if(key==="dense"&&!w["W"+(i+1)])code=z;
    z=linear(z,w["W"+i],w["b"+i],w["W"+(i+1)]?Math.tanh:null);
  }
  return {probs:softmax(z),reconstruction,code};
}

// A fixed mask and noise field let every model see exactly the same pixels.
function corrupt(x,type,level,seed){
  function rand(){
    seed=(Math.imul(1664525,seed)+1013904223)>>>0;
    return (seed+.5)/4294967296;
  }
  return x.map(v=>{
    const selected=rand()<level, a=rand(), b=rand();
    if(!selected)return v;
    if(type==="mask")return 0;
    if(type==="salt-pepper")return +(a<.5);
    return v+Math.sqrt(-2*Math.log(a))*Math.cos(2*Math.PI*b);
  });
}
