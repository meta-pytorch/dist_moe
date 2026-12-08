'use strict';
// The article compares identical case IDs from two immutable measurement snapshots.
(() => {
  const $=id=>document.getElementById(id),V=Views,vr=VeraRubinData;
  const gbByID=new Map(StandaloneData.cases.map(r=>[r.id,r]));
  const state={kind:'balanced',ep:16,variant:'nvfp4:mega'};
  const formats=ep=>['bf16:standard','mxfp8:mega',...(ep<32?['nvfp4:mega']:[])];
  const name=r=>r.precision==='bf16'?'BF16':r.precision.toUpperCase()+' Mega';
  const number=(x,d=3)=>Number(x).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
  const pairs=vr.cases.map(r=>({gb:gbByID.get(r.id),vr:r}));

  /** Resolve an exact case, retaining the separate default and width controls. */
  function pair(ep,variant,category='single_layer',F=3072,imbalance=1){
    const [precision,pipeline]=variant.split(':');
    const found=pairs.find(p=>p.gb.ep===ep&&p.gb.precision===precision&&p.gb.pipeline===pipeline&&p.gb.category===category&&p.gb.F===F&&p.gb.imbalance===imbalance);
    if(!found)throw new Error('Unavailable Vera Rubin comparison case');
    return found;
  }
  const speedup=p=>p.gb.layerMS/p.vr.layerMS;
  const selected=pairs.filter(p=>p.gb.pipeline!=='staged');

  /** Choose a common, zero-based ruler for the two GPU series. */
  function scale(values){
    const maximum=Math.max(...values),raw=maximum/4,order=10**Math.floor(Math.log10(raw)),q=raw/order;
    const step=(q<=1?1:q<=2?2:q<=2.5?2.5:q<=5?5:10)*order;
    return {step,max:Math.ceil(maximum/step)*step};
  }

  /** Draw paired columns; each chart labels its metric and its reference. */
  function chart(items,metric){
    const value=(p,gpu)=>metric==='time'?p[gpu].layerMS:metric==='throughput'?p[gpu].usefulTFPerGPU:(p[gpu].layerMS/pair(p.gb.ep,state.variant)[gpu].layerMS)/p.gb.imbalance;
    const ruler=scale(items.flatMap(p=>['gb','vr'].map(g=>value(p,g))));
    const ticks=Array.from({length:Math.round(ruler.max/ruler.step)+1},(_,i)=>i*ruler.step);
    const heading=metric==='time'?'Iteration time (ms) ↓':metric==='throughput'?'Useful TFLOPs/s per GPU ↑':'Time growth / imbalance factor ↓';
    const title=p=>state.kind==='balanced'?name(p.gb):state.kind==='width'?`F = ${V.num(p.gb.F)}`:`${p.gb.imbalance}× imbalance`;
    return `<section class="vera-chart" data-metric="${metric}"><h4>${heading}</h4><div class="vera-chart-area"><div class="vera-plot" data-y-max="${ruler.max}">${ticks.map(x=>`<span class="vera-tick ${metric==='cost'&&x===1?'vera-reference':''}" style="bottom:${x/ruler.max*100}%"><b>${number(x,x<1?2:x<10?1:0)}</b></span>`).join('')}<div class="vera-groups" style="--groups:${items.length}">${items.map(p=>`<div class="vera-group" data-case="${V.esc(p.gb.id)}">${['gb','vr'].map(gpu=>`<div class="vera-track"><div class="vera-bar ${gpu}" data-provider="${gpu}" data-value="${value(p,gpu)}" style="height:${value(p,gpu)/ruler.max*100}%"><span>${number(value(p,gpu),metric==='throughput'?0:metric==='cost'?2:3)}</span></div></div>`).join('')}<div class="vera-condition">${V.esc(title(p))}${metric==='time'?`<strong>${number(speedup(p),2)}× speedup</strong>`:''}</div></div>`).join('')}</div></div></div></section>`;
  }

  /** Show raw rates and time from the exact same records as the paired columns. */
  function table(items){
    const headers=['Case / kernel','GPU','Iteration (ms)','Useful TFLOPs/s / GPU','Mean NVLink TX/RX (GB/s)','HBM model (TB/s)','VR200 speedup'];
    const rows=items.flatMap(p=>['gb','vr'].map(gpu=>{
      const r=p[gpu],label=state.kind==='balanced'?name(r):state.kind==='width'?`F = ${V.num(r.F)}`:`${r.imbalance}× imbalance`;
      const values=[V.esc(label),`<span class="vera-provider ${gpu}">${gpu==='gb'?'GB300':'VR200'}</span>`,number(r.layerMS,4),number(r.usefulTFPerGPU,0),`${number(r.nvlinkTXGBps,1)} / ${number(r.nvlinkRXGBps,1)}`,number(r.analyticalHBMGBps/1000,3),gpu==='vr'?`${number(speedup(p),2)}×`:'—'];
      return `<tr data-case="${V.esc(r.id)}" data-provider="${gpu}">${values.map((v,i)=>`<${i?'td':'th'} ${i?'':'scope="row"'} data-label="${V.esc(headers[i])}">${v}</${i?'td':'th'}>`).join('')}</tr>`;
    }));
    return `<table><thead><tr>${headers.map(h=>`<th scope="col">${h}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table>`;
  }

  /** Explain only the currently selected measured workload. */
  function caption(items){
    if(state.kind==='balanced'){
      const best=items.reduce((a,b)=>a.vr.usefulTFPerGPU>b.vr.usefulTFPerGPU?a:b);
      return `${name(best.vr)} at EP${state.ep}: ${number(best.gb.layerMS)} → ${number(best.vr.layerMS)} ms, a ${number(speedup(best),2)}× speedup. Useful throughput rises ${number(best.gb.usefulTFPerGPU,0)} → ${number(best.vr.usefulTFPerGPU,0)} TFLOPs/s per GPU.`;
    }
    const first=items[0],last=items.at(-1),gbGrowth=last.gb.layerMS/first.gb.layerMS,vrGrowth=last.vr.layerMS/first.vr.layerMS;
    if(state.kind==='width')return `F grows ${V.num(first.gb.F)} → ${V.num(last.gb.F)}: 4× counted GEMM work takes ${number(gbGrowth,2)}× time on GB300 and ${number(vrGrowth,2)}× on VR200. Useful throughput grows ${number(last.gb.usefulTFPerGPU/first.gb.usefulTFPerGPU,2)}× and ${number(last.vr.usefulTFPerGPU/first.vr.usefulTFPerGPU,2)}× respectively.`;
    return `At 8× imbalance, iteration time grows ${number(gbGrowth,2)}× on GB300 and ${number(vrGrowth,2)}× on VR200. Normalized time per nominal busiest-GPU row is ${number((1-gbGrowth/8)*100,1)}% and ${number((1-vrGrowth/8)*100,1)}% lower than balanced. The whole-layer iteration still takes longer; total counted routes stay fixed.`;
  }

  /** Synchronize measured EP/format choices, plots, and table without changing data. */
  function render(){
    const eps=state.kind==='width'?[16,64]:[8,16,32,64];
    if(!eps.includes(state.ep))state.ep=state.ep<32?16:64;
    $('vera-ep').innerHTML=eps.map(ep=>`<option value="${ep}" ${ep===state.ep?'selected':''}>${ep<32?'Inference':'Training'} · EP${ep}</option>`).join('');
    const available=formats(state.ep);
    if(!available.includes(state.variant))state.variant=state.ep<32?'nvfp4:mega':'mxfp8:mega';
    $('vera-variant').innerHTML=available.map(v=>`<option value="${v}" ${v===state.variant?'selected':''}>${V.esc(name(pair(state.ep,v).gb))}</option>`).join('');
    $('vera-variant-label').hidden=state.kind==='balanced';
    $('vera-kind').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.kind===state.kind)));
    const items=state.kind==='balanced'?available.map(v=>pair(state.ep,v)):state.kind==='width'?[1536,3072,6144].map(F=>pair(state.ep,state.variant,'width',F)):[1,4,8].map(i=>pair(state.ep,state.variant,'single_layer',3072,i));
    $('vera-config').textContent=`${state.ep<32?'Inference · forward':'Training · forward + backward'} · EP${state.ep} · ${state.kind==='width'?name(items[0].gb)+' · balanced routing':state.kind==='imbalance'?name(items[0].gb)+' · F = 3,072 · same total routes':'F = 3,072 · balanced routing'} · GB300 vs Vera Rubin (VR200)`;
    $('vera-plots').innerHTML=chart(items,'time')+chart(items,state.kind==='imbalance'?'cost':'throughput');
    $('vera-table').innerHTML=table(items);
    $('vera-caption').textContent=caption(items);
  }
  /** Include the new comparison in the article's global reset action. */
  function reset(){Object.assign(state,{kind:'balanced',ep:16,variant:'nvfp4:mega'});render();}
  $('vera-kind').addEventListener('click',event=>{const button=event.target.closest('button');if(button){state.kind=button.dataset.kind;render();}});
  $('vera-ep').addEventListener('change',event=>{state.ep=Number(event.target.value);render();});
  $('vera-variant').addEventListener('change',event=>{state.variant=event.target.value;render();});
  $('reset').addEventListener('click',reset);
  $('vera-headline').textContent=`The VR200 run repeats all ${vr.meta.matchedCases} GB300 benchmark cases. Measured iteration-time speedups range ${number(vr.meta.speedupRange[0],2)}×–${number(vr.meta.speedupRange[1],2)}×, with a ${number(vr.meta.geometricMeanSpeedup,2)}× geometric mean over the full matrix.`;
  $('vera-summary').innerHTML=`<strong>${selected.length} matched comparisons</strong> in these views · BF16, MXFP8 Mega, and NVFP4 Mega · raw downloads retain all ${vr.meta.matchedCases} measured cases.`;
  const software=vr.meta.software;
  $('vera-method-note').textContent=`These are measured GPU-plus-software comparisons. VR200 uses CUDA ${software.vr200.cuda}, NCCL ${software.vr200.nccl}, and CuTe DSL ${software.vr200.cuteDSL}; GB300 uses CUDA ${software.gb300.cuda} and CuTe DSL ${software.gb300.cuteDSL}. Both use CUDA graphs with ten warmups and five 30-replay timing windows. HBM uses the same analytical byte model; NVLink TX/RX are hardware-counter means. The GB300 hardware-peak references above apply to GB300.`;
  render();
  window.VeraRubinApp={state,pair,render,reset,data:vr,selected};
})();
