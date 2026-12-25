import type { Run } from '../api'
import {datasets} from '../format'
import {t} from '../i18n'
import {decimal,intervention,measure,verdict,type LabAudit,type Trial} from './model'
import {colors,type Tone} from '../evidence/graph'
import {inquiryMap} from './inquiryMap'
import {taskMap} from './taskMap'
import {hasInquiry,type Hypothesis} from './inquiry'

export type Role='task'|'hypothesis'|'unit'|'method'|'experiment'|'audit'|'revision'|'hub'|'direction'|'trial'|'result'
  |'observation'|'cause'|'rival'|'fusion'|'forecast'|'probe'|'control'|'reflection'|'hypotheses'|'workspace'|'dynamics'|'memory'|'decision'|'patch'
export interface LabNode{
  id:string,kind:Role,label:string,title:string,caption:string,tone:Tone
  x:number,y:number,width:number,height:number,trial?:Trial
  body?:string,hypothesis?:Hypothesis,unit?:{unit_id:string,unit_title:string,method_id:string,method_title:string}
}
export type Link={from:string,to:string,path:string,color:string,id:string,branch:string}
export interface LabGraph {
  nodes:LabNode[],links:Link[],width:number,height:number,band:number
  rows?:{id:string,top:number,bottom:number}[]
}
export function neighbors(graph:LabGraph,id:string) {
  const parents=new Set<string>(),children=new Set<string>()
  for(const {from,to} of graph.links) {
    if(to===id)parents.add(from)
    if(from===id)children.add(to)
  }
  return {parents:graph.nodes.filter(n=>parents.has(n.id)),children:graph.nodes.filter(n=>children.has(n.id))}
}
export function judgment(a?:LabAudit|null):Tone{
  if(!a)return 'gray'
  if(a.validity==='X')return 'red'
  if(a.validity==='U'||!a.direction)return 'amber'
  return a.direction===1?'green':'red'
}
export function graphOf(run:Run, window?:{top:number,bottom:number}):LabGraph {
  if(run.lab?.kind==='taskbench'&&run.lab.trials.length)return taskMap(run,judgment)
  if(hasInquiry(run))return inquiryMap(run,judgment)
  const nodes:LabNode[]=[],links:Link[]=[]
  const add=(kind:Role,label:string,title:string,caption:string,tone:Tone,x:number,y:number,width:number,height:number,trial?:Trial)=>{
    const node={id:kind+(trial?'-'+trial.id:''),kind,label,title,caption,tone,x,y:y-height/2,width,height,trial}
    nodes.push(node)
    return node
  }
  const edge=(u:LabNode,v:LabNode,tone:Tone,path?:string)=>{
    links.push({id:u.id+'-'+v.id,from:u.id,to:v.id,color:colors[tone],branch:v.trial?.id||u.trial?.id||'',
      path:path||'M'+right(u)+' '+mid(u)+' H'+(v.x-6)})
  }
  const mid=(n:LabNode)=>n.y+n.height/2,right=(n:LabNode)=>n.x+n.width,center=(n:LabNode)=>n.x+n.width/2,bottom=(n:LabNode)=>n.y+n.height
  const lane=(a:LabNode,b:LabNode,x:number,y0=mid(a),y1=mid(b))=>{
    const s=Math.sign(y1-y0),r=Math.min(10,Math.abs(y1-y0)/2)
    if(!s)return 'M'+right(a)+' '+y0+' H'+(b.x-6)
    return 'M'+right(a)+' '+y0+' H'+(x-r)+' q'+r+' 0 '+r+' '+(s*r)+' V'+(y1-s*r)+' q0 '+(s*r)+' '+r+' '+(s*r)+' H'+(b.x-6)
  }
  const lab=run.lab,trials=lab?.trials||[],target=lab?.target
  const row=(i:number)=>99+196*i,last=row(Math.max(0,trials.length-1)),width=1220,band=last+93
  const y=window&&trials.length>2?Math.max(row(0),Math.min(last,(Math.max(0,window.top)+Math.min(band,window.bottom))/2)):(last+row(0))/2
  const goal=add('task',t('研究目标','Objective','Objectif'),run.brief?.title||run.title,datasets[run.dataset]||run.dataset,'blue',4,y,171,124)
  const ends:LabNode[]=[]
  if(!trials.length)return {nodes,links,width,height:band,band}
  let previous:LabNode|undefined
  for(const [i,tr] of trials.entries()){
    const cy=row(i),p=tr.plan,a=tr.audit
    const revision=previous?add('revision','',previous.trial!.id+' · '+t('修订','Revise','Révision'),'','violet',516,cy-98,154,29,tr):undefined
    const h=add('hypothesis','H'+(i+1)+' · '+t('研究假设','Claim','Hypothèse'),p.title,measure(p.metric),'blue',222,cy,174,114,tr)
    const unit=add('unit',p.unit_id,p.unit_title,'','blue',438,cy-43,193,62,tr)
    const method=add('method',p.method_id,p.method_title,'','violet',438,cy+43,193,62,tr)
    const version=tr.attempts.at(-1)?.version
    const code=add('experiment',tr.id+' · '+t('沙箱','Sandbox','Bac à sable'),
      p.site|| (version?'Python · v'+version:t('准备中','Preparing','Préparation')),
      p.mode?intervention(p.mode)+(version?' · v'+version:''):tr.files?.includes(tr.id+'.protocol.json')?t('已登记','Registered','Enregistré'):tr.state,'gray',670,cy,142,108,tr)
    const end=add('audit',t('独立复算','Audit','Vérification'),verdict(a),
      [a?.level,a?.validity,a?.scores?.candidate!=null?decimal(a.scores.candidate):''].filter(Boolean).join(' · '),judgment(a),849,cy,166,108,tr)
    edge(goal,h,'blue',lane(goal,h,194))
    edge(h,unit,'blue',lane(h,unit,415))
    edge(unit,method,'violet','M'+center(unit)+' '+bottom(unit)+' V'+(method.y-6))
    edge(method,code,'violet',lane(method,code,649))
    edge(code,end,end.tone)
    if(previous&&revision){
      edge(previous,revision,'violet','M'+center(previous)+' '+bottom(previous)+' V'+(mid(revision)-10)+' q0 10 -10 10 H'+(right(revision)+6))
      edge(revision,h,'violet','M'+revision.x+' '+mid(revision)+' H'+(center(h)+10)+' q-10 0 -10 10 V'+(h.y-6))
    }
    ends.push(end)
    previous=end
  }
  const scores=trials.filter(e=>e.audit?.scores?.candidate!=null).length
  const hub=add('hub','Evidence Hub',scores+' / '+trials.length+' '+t('有评分','scored','mesurés'),
    lab?.selected?t('选中','Selected','Retenu')+' '+lab.selected:t('汇总证据','Synthesis','Bilan'),'blue',1065,y,151,134)
  for(const end of ends)edge(end,hub,ends.length>2?'gray':end.tone,lane(end,hub,1036,mid(end),y+(ends.length===2?Math.sign(mid(end)-y)*20:0)))
  if(!target)return {nodes,links,width,height:band,band}
  const ty=band+85
  const d=add('direction',t('干预来源','Selected trial','Essai retenu'),target.from||lab?.selected||'',target.plan.method_title,'blue',218,ty,211,100,target)
  const trial=add('trial',t('独立留出','Holdout','Validation'),target.id+' · '+measure(target.plan.metric),
    target.audit?.scores?.candidate!=null?'n = '+target.audit.n+'  ·  '+decimal(target.audit.scores.candidate):target.state,'blue',511,ty,227,100,target)
  const result=add('result',t('验证结论','Decision','Décision'),lab?.review_note?t('见复核','Reviewed','Réexamen'):verdict(target.audit),
    [target.audit?.validity,target.audit?.level].filter(Boolean).join(' · '),lab?.review_note?'amber':judgment(target.audit),819,ty,196,100,target)
  edge(hub,d,'blue','M'+center(hub)+' '+bottom(hub)+' V'+(band-10)+' q0 10 -10 10 H'+(center(d)+10)+' q-10 0 -10 10 V'+(d.y-6))
  edge(d,trial,'blue')
  edge(trial,result,result.tone)
  return {nodes,links,width,height:ty+72,band}
}
