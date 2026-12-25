import type {Run} from '../api'
import {colors,type Tone} from '../evidence/graph'
import {t} from '../i18n'
import {decimal,intervention,measure,verdict,type Trial} from './model'
import type {LabGraph,LabNode,Link,Role} from './hub'
import {armLabel,inquiryFor,linksFor,signalFacts,statusOf,transferOf,patchResult} from './inquiry'

const cx=(n:LabNode)=>n.x+n.width/2, cy=(n:LabNode)=>n.y+n.height/2
const end=(n:LabNode)=>n.x+n.width, foot=(n:LabNode)=>n.y+n.height

// Within each round the upper ribbon contains exploratory evidence. The return
// ribbon contains the registered experiment and its independent audit alone.
export function inquiryMap(run:Run,judge:(audit:Trial['audit'])=>Tone):LabGraph {
 const nodes:LabNode[]=[],links:Link[]=[],rows:NonNullable<LabGraph['rows']>=[]
 const col=[18,253,501,749,997],w=198,width=1204
 function add(kind:Role,tr:Trial|undefined,column:number,y:number,height:number,label:string,title:string,
                caption:string,tone:Tone,body?:string,id=kind+(tr?'-'+tr.id:'')){
   const n:LabNode={id,kind,trial:tr,label,title,caption,tone,x:col[column],y,width:w,height,body}
   nodes.push(n)
   return n
 }
 function edge(a:LabNode,b:LabNode,tone:Tone='blue',path?:string){
  if(!path){
   if(a.x===b.x)path='M'+cx(a)+' '+foot(a)+' V'+(b.y-6)
   else {
    const sign=a.x<b.x?1:-1
    const start=sign>0?end(a):a.x,finish=(sign>0?b.x:end(b))-sign*6
    const mid=(start+finish)/2
    path='M'+start+' '+cy(a)+' C'+mid+' '+cy(a)+' '+mid+' '+cy(b)+' '+finish+' '+cy(b)
   }
  }
  links.push({id:a.id+'>'+b.id,from:a.id,to:b.id,branch:b.trial?.id||a.trial?.id||'',color:colors[tone],path})
 }
 const {trials,target,selected,takeover}=run.lab!
 const goal=add('task',undefined,0,14,92,t('研究目标','Objective','Objectif'),run.brief?.title||run.title,'','blue')
 let offset=0,last:LabNode|undefined
 const ends:LabNode[]=[]
 const reflections=new Map<string,LabNode>()
 for(const [i,tr] of trials.entries()){
   const p=tr.plan, q=inquiryFor(run,tr), facts=signalFacts(takeover)
   const hypotheses=tr.inquiry?.hypotheses??[],work=tr.inquiry?.workspace??[],notes=tr.inquiry?.memories??[]
   const dyn=tr.inquiry?.dynamics, sources=linksFor(run,tr)
   const patches=work.filter(w=>patchResult(w))
   const active=hypotheses.find(h=>h.id===tr.inquiry?.active_hypothesis)
   const h=Math.max(244+124*(hypotheses.length-(active?1:0)),sources.length*111-10,
     246+(work.length?120:0)+(dyn?.arms?120:0)+(notes.length?120:0)+(patches.length?120:0))
   const top=offset+14,bottom=top+h,back=bottom+45
   const obs=add('observation',tr,0,i?top+43:top+112,i?156:134,
     tr.id+' · '+t('拟合观测','Fit signals','Observations'),facts[0]?.label||t('模型信号','Signals','Signaux'),
     facts[0]?.value||takeover?.model||'', 'blue',q.observation)
   if(facts.length)obs.title=facts.map(f=>f.label+' '+f.value).join(' · ')
   if(i===0)edge(goal,obs)
   else edge(goal,obs,'gray','M'+goal.x+' '+cy(goal)+' H2 V'+cy(obs)+' H'+(obs.x-6))
   let entry:LabNode|undefined,recall:LabNode|undefined
   if(work.length){
    entry=add('workspace',tr,0,top+260,101,t('自由探究','Open inquiry','Exploration'),work[0].question||work[0].tool,
      work.length+' '+t('次工具调用','tool calls','appels'),'blue')
    edge(obs,entry)
   }
   // A short training fork tests its own operator. It may have been superseded
   // before the formal trial, so connect it to its recorded hypothesis only.
   let patch:LabNode|undefined
   if(patches.length&&entry){
    const rows=patches.flatMap(w=>patchResult(w)!.tests)
    const sites=new Set(rows.flatMap(row=>row.sites))
    patch=add('patch',tr,0,top+380,101,t('正反向替换','Patching','Substitution'),
     [...sites].join(' · '),rows.length+' '+t('组试验','tests','tests'),'blue')
    edge(entry,patch)
   }
   const forkY=top+(work.length?380:260)+(patch?120:0)
   const forkParent=work.findLast(w=>w.tool==='dynamics'&&!w.error)?.hypothesis
   let fork:LabNode|undefined
   if(dyn?.arms){
    fork=add('dynamics',tr,0,forkY,101,t('训练分叉','Training forks','Trajectoires'),
     dyn.site||t('参数更新','Parameter updates','Mise à jour'),dyn.steps+' '+t('步','steps','pas')+' · n = '+dyn.rows,'blue')
    if(patch&&entry)edge(entry,fork,'blue','M'+entry.x+' '+cy(entry)+' H6 V'+cy(fork)+' H'+(fork.x-6))
    else edge(entry||obs,fork)
   }
   if(notes.length){
    recall=add('memory',tr,0,forkY+(fork?120:0),101,t('参考经验','Prior notes','Expérience'),
      notes[0].lesson,notes.length+' '+t('条记录','notes','notes'),'violet')
   }
   const branches=hypotheses.map((hyp,j)=>{
    const chosen=hyp===active
    const alt=add(chosen?'cause':'hypotheses',tr,1,top+j*124,107,tr.id+' · '+hyp.id,hyp.claim,
      (chosen?t('本轮选用','Selected','Retenue')+' · ':'')+statusOf(hyp.status),'blue',hyp.claim,
      chosen?'cause-'+tr.id:'branch-'+tr.id+'-'+j)
    alt.hypothesis=hyp
    edge(obs,alt)
    if(fork&&forkParent===hyp.id)edge(fork,alt)
    if(patch&&patches.some(w=>w.hypothesis===hyp.id))edge(patch,alt)
    for(const id of new Set(hyp.parents||[])){
     const parent=reflections.get(id)
     if(parent)edge(parent,alt,'violet','M'+parent.x+' '+cy(parent)+' H224 V'+cy(alt)+' H'+(alt.x-6))
    }
    return alt
   })
   const cause=branches.find(n=>n.kind==='cause')??add('cause',tr,1,top+hypotheses.length*124,107,
      tr.id+' · '+t('病因假设','Cause','Cause'),q.cause,'','blue',q.cause)
   const rival=add('rival',tr,1,bottom-107,107,t('竞争解释','Rival hypothesis','Alternative'),q.rival,'','gray',q.rival)
   if(!active)edge(obs,cause)
   edge(obs,rival,'gray')
   if(entry){
    // Initial measurements precede hypothesis generation and have no owner.
    const owners=new Set(work.filter(w=>w.phase!=='initial').map(w=>w.hypothesis).filter(Boolean))
    for(const b of branches)if(owners.has(b.hypothesis?.id))edge(entry,b)
   }
   if(recall)edge(recall,cause,'violet')
   if(last&&!hypotheses.length)edge(last,cause,'violet')
   const units=sources.map((source,k)=>{
     const y=top+(h-(sources.length*111-10))/2+k*111
     const u=add('unit',tr,2,y,101,String.fromCharCode(65+k)+' · '+source.unit_id,source.unit_title,source.method_title,'violet',
       source.role,'unit-'+tr.id+'-'+k)
     u.unit=source
     edge(cause,u,'violet')
     return u
   })
   let check:LabNode
   if(p.observation_only){
    const forecast=add('forecast',tr,3,top,107,t('假设预测','Prediction','Prédiction'),q.forecast,'','blue',q.forecast)
    if(units.length)for(const u of units)edge(u,forecast,'violet')
    else {edge(cause,forecast);edge(rival,forecast,'gray')}
    check=add('decision',tr,4,top,107,t('探究决定','Decision','Décision'),q.summary,'','gray',q.summary)
    edge(forecast,check)
   }else{
    const fusion=add('fusion',tr,3,top,107,
     sources.length>1?t('组合推导','Synthesis','Synthèse'):t('数学推导','Derivation','Dérivation'),q.synthesis,'','violet',q.synthesis)
    for(const u of units)edge(u,fusion,'violet')
    const custom=!!tr.inquiry?.no_probe
    const control=add('control',tr,3,bottom-107,107,custom?t('正式对照','Control','Témoin'):t('探查对照','Probe control','Témoin du test'),q.control,'','violet',q.control)
    edge(fusion,control,'violet')
    edge(rival,control,'gray','M'+cx(rival)+' '+foot(rival)+' v10 q0 10 10 10 H'+(cx(control)-10)+' q10 0 10 -10 V'+(foot(control)+6))
    const forecast=add('forecast',tr,4,top,107,t('机制预测','Prediction','Prédiction'),q.forecast,'','blue',q.forecast)
    edge(fusion,forecast)
    const count=tr.inquiry?.history?.length??0
    const y=bottom-107
    const probe=custom?add('decision',tr,4,y,107,t('独立设计','Custom design','Conception libre'),q.summary,'','blue',q.summary):
      add('probe',tr,4,y,107,t('拟合区微实验','Fit probe','Micro-test')+(count?' × '+(count+1):''),q.measured,q.readout,'blue',q.summary)
    edge(forecast,probe);edge(control,probe,'violet')
    check=probe
   }
   const transfer=tr.inquiry?transferOf(tr.inquiry,p):undefined
   const hyp=add('hypothesis',tr,4,back,106,tr.id+' · '+(transfer?.title||t('干预假设','Intervention','Intervention')),
      p.title,p.from_probe?t('正式对照','Control','Témoin')+' · '+armLabel(p.from_probe,tr.inquiry):
       (p.site?t('方案位置','Plan site','Site')+' · '+p.site:measure(p.metric)),p.from_probe?'blue':'gray')
   edge(check,hyp,hyp.tone)
   const v=tr.attempts.at(-1)?.version
   const code=add('experiment',tr,3,back,106,p.observation_only?t('观察记录','Observation','Observation'):v?'Python · v'+v:t('方案审阅','Review','Examen'),
     p.observation_only?p.site||tr.state:v?p.site||tr.state:t('暂无干预代码','No code','Sans code'),v?intervention(p.mode):tr.state,'gray')
   edge(hyp,code)
   const a=tr.audit
   const audit=add('audit',tr,2,back,106,a?.scores?t('独立复算','Audit','Vérification'):t('审查记录','Review','Revue'),verdict(a),
    [a?.level,a?.validity,decimal(a?.scores?.candidate)].filter(x=>x&&x!=='—').join(' · '),judge(a))
   edge(code,audit,audit.tone)
   ends.push(audit)
   const note=tr.next_question||tr.analysis||a?.summary||tr.state
   last=add('reflection',tr,1,back,106,
    tr.next_question?t('修订方向','Next question','Révision'):t('本轮解读','Interpretation','Interprétation'),note,'','violet',note)
   edge(audit,last,'violet')
   reflections.set(tr.id,last)
   rows.push({id:tr.id,top:offset,bottom:foot(audit)+14})
   offset=foot(audit)+42
 }
 const n=trials.filter(s=>s.audit?.scores?.candidate!=null).length
 const hub=add('hub',undefined,0,offset-148,126,'Evidence Hub',n+' / '+trials.length+' '+t('有评分','scored','mesurés'),
   selected?t('选中','Selected','Retenu')+' '+selected:t('汇总证据','Synthesis','Bilan'),'blue')
 for(const a of ends){
   // A dedicated collection rail bypasses the hypotheses of later rounds.
   edge(a,hub,'gray','M'+cx(a)+' '+foot(a)+' v10 q0 10 -10 10 H245 q-11 0 -11 '+(a===ends.at(-1)?'-11':'11')+' V'+cy(hub)+' H'+(end(hub)+6))
 }
 const band=offset
 if(target){
   const d=add('direction',target,1,offset+15,104,t('入选诊断','Selected trial','Essai retenu'),
     target.from||selected||'',target.plan.method_title,'blue')
   const trial=add('trial',target,2,offset+15,104,t('独立留出','Holdout','Validation'),
     target.id+' · '+measure(target.plan.metric),target.audit?.n?'n = '+target.audit.n:target.state,'blue')
   const result=add('result',target,3,offset+15,104,t('验证结论','Decision','Décision'),
     run.lab?.review_note?t('见复核','Reviewed','Réexamen'):verdict(target.audit),
     target.audit?.scores?.candidate!=null?decimal(target.audit.scores.candidate):target.state,run.lab?.review_note?'amber':judge(target.audit))
   edge(hub,d,'blue','M'+cx(hub)+' '+foot(hub)+' V'+(cy(d)-10)+' q0 10 10 10 H'+(d.x-6))
   edge(d,trial);edge(trial,result,result.tone)
   rows.push({id:target.id,top:offset,bottom:offset+132})
   offset+=132
 }
 return {nodes,links,width,height:offset,band,rows}
}
