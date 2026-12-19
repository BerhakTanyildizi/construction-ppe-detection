'use strict';
// Helpers for live video: matching boxes between analyses, moving them smoothly between
// two analysed frames, and keeping short-lived person numbers. No drawing, no network.
const Live=(()=>{
  function iou(a,b){
    const w=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0])),h=Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
    const both=w*h;return both/Math.max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-both);
  }
  // One-to-one pairs [i,j], best overlap first. Only items with the same key can match.
  function pair(a,b,key,min){
    const all=[];
    a.forEach((p,i)=>b.forEach((q,j)=>{if(key(p)===key(q)){const o=iou(p.box,q.box);if(o>=min)all.push([o,i,j])}}));
    all.sort((p,q)=>q[0]-p[0]);
    const left=new Set(),right=new Set(),out=[];
    for(const [,i,j] of all)if(!left.has(i)&&!right.has(j)){left.add(i);right.add(j);out.push([i,j])}
    return out;
  }
  // Items of analysis A moved towards analysis B. Unmatched items switch half way.
  function blend(A,B,k,key){
    const pairs=pair(A,B,key,.1),a=new Set(pairs.map(p=>p[0])),b=new Set(pairs.map(p=>p[1]));
    const out=pairs.map(([i,j])=>({...(k<.5?A[i]:B[j]),box:A[i].box.map((v,n)=>v+(B[j].box[n]-v)*k)}));
    return out.concat(k<.5?A.filter((_,i)=>!a.has(i)):B.filter((_,j)=>!b.has(j)));
  }
  // Status over the last second: the clear majority wins, otherwise 'unknown'.
  function vote(history,part){
    const n={seen:0,missing:0,unknown:0};history.forEach(h=>n[h[part]]++);
    const top=Math.max(n.seen,n.missing),low=Math.min(n.seen,n.missing);
    return top>=.4*history.length&&top>=2*low&&top>low?(n.seen>n.missing?'seen':'missing'):'unknown';
  }
  class Tracker{
    constructor(){this.reset()}
    reset(){this.tracks=[];this.next=1}
    // Adds no (number, null until confirmed) and show (status over the last second).
    update(people,t,still=false){
      if(this.tracks.some(k=>k.last>t+.05))this.reset();
      this.tracks=this.tracks.filter(k=>t-k.last<=1);
      const found=new Map(pair(people,this.tracks,()=>0,.25).map(([i,j])=>[i,this.tracks[j]]));
      people.forEach((p,i)=>{
        let k=found.get(i);
        if(!k){k={no:null,hits:0,history:[]};this.tracks.push(k)}
        k.box=p.box;k.last=t;k.hits++;
        k.history=k.history.filter(h=>t-h.t<=1&&h.t<t);k.history.push({t,helmet:p.helmet,vest:p.vest});
        if(k.no===null&&(still||k.hits>=3))k.no=this.next++;
        p.no=k.no;p.show={helmet:vote(k.history,'helmet'),vest:vote(k.history,'vest')};
      });
      return people;
    }
  }
  return {iou,pair,blend,vote,Tracker};
})();
