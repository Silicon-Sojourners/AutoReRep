import type {Run,Summary} from '../api'
import type {Point} from '../visual/model'
import type {Projection,Takeover,Trial} from './model'
import {chooseTrial} from './model'

export function verifiedDemo(run:Summary){
 const h=run.holdout
 return run.engine==='openlab'&&['1.0','5.9','6.0'].includes(run.engine_version??'')&&run.status==='completed'&&h?.reviewed===false&&
   h.validity==='V'&&h.direction===1&&h.level==='A'&&(h.n??0)>0&&Number.isFinite(h.scores?.candidate)
}
export function notebookSection(path:string,sections:{key:string}[]){
 const [, , section, trial]=path.split('/')
 // 5.6 deep links to a specific hypothesis must still open its design.
 if(section==='overview'&&trial)return 'design'
 return sections.some(s=>s.key===section)?section:'overview'
}
export function mechanismChoice(run:Pick<Run,'interactions'>,trial?:Pick<Trial,'id'|'from'>){
 const match=/^E([1-9]\d*)$/.exec(trial?.from||trial?.id||'')
 if(!match)return
 // A retried design may replace a draft. Never inherit a previous attempt's choice.
 return run.interactions?.findLast(c=>c.role==='design'&&c.round===Number(match[1]))?.selection
}
export function hasScores(trial?:Trial|null){
 const {audit}=trial||{}
 return !!(audit?.n&&audit.comparisons?.length&&Number.isFinite(audit.scores?.candidate))
}
export function visualTrial(run:Pick<Run,'lab'|'status'>){
 // Never choose by score. A failed last round must not hide earlier measurements.
 const selected=chooseTrial(run)
 if(hasScores(selected)||run.status!=='completed')return selected
 return [...(run.lab?.trials??[])].reverse().find(hasScores)??selected
}
export function projectionCloud(p?:Projection){
 if(!p?.points?.length||p.points.some(row=>row.length<2||!row.every(Number.isFinite)))return
 const labels=p.labels
 const classified=!!(labels?.length===p.points.length&&labels.every(x=>Number.isInteger(x)&&x>=0))
 const depth=p.variance?.[2]>0&&p.points.every(row=>row.length>=3)?p.points.map(row=>row[2]):undefined
 const points:Point[]=p.points.map(([x,y],i)=>[x,y,classified?labels![i]:0,i+1])
 return {points,space:{depth},classified}
}
export function layerSeries(layers:Takeover['layers']){
 const rows=layers.map((row,i)=>({
   ...row,ordinal:i+1,volume:row.shape.reduce((a,b)=>a*b,1)
 }))
 const high=Math.max(1,...rows.map(r=>r.volume))
 const stdMax=Math.max(0,...rows.map(r=>r.std??0))||1
 return rows.map(r=>({...r,height:Math.log1p(r.volume)/Math.log1p(high),
  scale:r.std!=null?r.std/stdMax:undefined}))
}
export function probabilityPairs(candidate:number[],other:number[]){
 if(!candidate.length||other.length!==candidate.length||[candidate,other].some(a=>a.some(v=>!Number.isFinite(v)||v<0)))return
 // The independent scorer caps -log(p_true) with a probability floor of 1e-15.
 const p=(loss:number)=>Math.max(1e-15,Math.exp(-loss))
 const pairs=candidate.map((v,i)=>({candidate:p(v),other:p(other[i]),row:i+1}))
 return {pairs,better:pairs.filter(q=>q.candidate>q.other).length,worse:pairs.filter(q=>q.candidate<q.other).length}
}
