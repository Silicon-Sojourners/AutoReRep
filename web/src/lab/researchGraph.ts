import {t} from '../i18n'
import {score,statusText,hypothesisLabel,type Hypothesis,type Direction,type Evidence,type Grounding,type Study} from '../projects/model'
import {panelReading,type PanelPerformance} from '../projects/performance'
import {interventionReading} from '../projects/intervention'
import {change,effect,testLabel,trialTitle,type MethodDesign} from '../projects/studyResults'
import {methodRecords} from '../projects/actions'
import {chosenStep,revisionSource,roleText,verdictText,verdictCode,type HubDecision} from '../projects/hub'
import {mathReview,type MathReviewView} from '../projects/mathReview'
import {benchmarkLabel,comparisonRows,fitGain,operatorLabel,predictionLabel,replications,scoredResult,type DiagnosticTrial,type TrainingProbe} from '../projects/benchmark'

export const lanes=['O','H','E','D','I'] as const
export const registeredLanes=['O','H','K','D','I'] as const
export const decisionLanes=['O','H','K','D','E','I'] as const
export const inquiryLanes=['O','H','D','F'] as const
export type Lane=typeof lanes[number]|'F'|'K'
export const color={O:'#506689',H:'#305ec4',E:'#127d8d',K:'#087d73',D:'#6554b8',I:'#22698f',F:'#127d8d'}
export function headings(inquiry=false,hasHub=false){
 return {
  O:t('观测记录','Observations','Observations'),
  H:t('研究假设','Hypotheses','Hypothèses'),
  K:hasHub?t('方法与前提','Methods & checks','Méthodes et tests'):t('设计参考','Design references','Références de conception'),
  E:hasHub?t('审计与决策','Audit & decision','Audit et décision'):t('检验依据','Evidence','Éléments probants'),
  D:hasHub?t('训练候选','Fit trials','Essais sur entraînement'):inquiry?t('训练集内诊断','Training diagnostics','Diagnostic interne'):t('干预方向','Directions','Pistes'),
  F:t('独立测试','Independent test','Test indépendant'),
  I:hasHub?t('目标集','Target','Jeu cible'):t('干预验证','Interventions','Interventions')
 }
}
export interface Point {
 benchmark?:boolean
 trial?:DiagnosticTrial
 probe?:TrainingProbe
 selectedTrial?:boolean
 math?:MathReviewView
 id:string,lane:Lane,title:string,status:string,site:string,references:string[]
 measured?:boolean
 reading?:string
 source?:{unit:string,method:string,paper?:string,premise?:string,limit?:string,sections?:string[],designs:MethodDesign[],checks:NonNullable<Study['prerequisites']>}
 signal?:ReturnType<typeof panelReading>
 signalStatus?:PanelPerformance['status']
 intervention?:ReturnType<typeof interventionReading>
 hypothesis?:Hypothesis,evidence?:Evidence,direction?:Direction
 observation?:Grounding['observations'][number]
 decision?:HubDecision
 pairedWith?:string
}
export function researchGraph(study:Study){
 const nodes:Point[]=[]
 const decisions=study.retired?[]:study.hub?.decisions??[]
 if(!study.retired){
  for(const o of study.grounding?.observations??[])nodes.push({
   id:o.id,title:o.title||o.finding,lane:'O',site:o.sites?.join(' · '),status:o.command!=null?'#'+o.command:'',references:[],observation:o
  })
  for(const h of study.hypotheses??[]){
   // Switching to an existing hypothesis must not redraw it as a newly derived one.
   const revision=revisionSource(study,h)
   nodes.push({
    id:h.id,title:h.claim,lane:'H',site:h.site,status:hypothesisLabel(h,study.active_hypothesis),
    references:[...h.parents||[],...h.observations||[],...(revision?[revision.id]:[])],hypothesis:h
   })
  }
  for(const e of study.evidence??[]){
   const intervention=e.kind==='intervention'||e.kind==='performance'&&study.evaluations?.some(m=>m.id===e.id&&m.stage==='target')
   const decision=decisions.find(d=>d.evidence===e.id)
   const freeze=e.direction_id&&decisions.find(d=>d.choice==='freeze'&&d.selected===e.direction_id)
   const evaluation=intervention?study.evaluations?.find(m=>m.id===e.id):undefined
   const r=study.study_results
   const reading=r&&r.final&&evaluation?.stage==='target'?(decision?'Δ':testLabel())+' '+change(effect(r.final,r.higher),r.unit):
    evaluation&&!r&&Number.isFinite(evaluation.scores?.candidate)?evaluation.metric.toUpperCase()+' '+score(evaluation.metric,evaluation.scores.candidate):
    decision?verdictText(decision):e.n!=null?'n = '+e.n+(e.n_groups!=null?' · '+e.n_groups+' '+t('个独立组','groups','groupes'):''):undefined
   nodes.push({
    id:e.id,title:e.summary,reading,lane:intervention?'I':'E',site:e.site,
    signal:r?undefined:panelReading(e),signalStatus:e.performance?.status,
    intervention:!r&&evaluation?interventionReading(evaluation):undefined,
    status:decision?verdictCode(decision):r&&evaluation?.stage==='target'?(e.reviewed?t('已审阅','Reviewed','Examiné'):t('待审阅','Awaiting review','En attente d’examen')):
      [e.validity,e.direction==null?'':e.direction>0?'+1':String(e.direction),e.level].filter(Boolean).join(' · '),
    references:[...(e.parents??[]),e.direction_id||(decision&&decision.trial!==e.id?decision.trial:e.hypothesis),
     ...(freeze&&evaluation?.stage==='target'?[freeze.id]:[])],evidence:e
   })
  }
  for(const decision of decisions){
   const {id,hypothesis,trial,parents}=decision
   const audit=nodes.find(n=>n.evidence?.hypothesis===hypothesis&&n.id===decision.evidence)
   nodes.push({id,lane:audit?.lane??'E',decision,site:'',pairedWith:study.study_results?audit?.id:undefined,
    title:chosenStep(decision),reading:verdictText(decision),status:verdictCode(decision),
    references:[...parents,trial,decision.evidence]})
  }
  const b=study.benchmark,r=scoredResult(b),inquiry=b?.inquiry
  const choice=b?.prospective?.choice??inquiry?.selection?.id
  for(const probe of inquiry?.training_probes??[])nodes.push({
   id:probe.id,lane:'D',probe,title:probe.title,site:probe.site,references:[probe.hypothesis],
   status:t('仅拟合集探查','Training probe only','Sondage seul'),reading:fitGain(probe.full_training.mean)
  })
  for(const trial of inquiry?.trials??[]){
   const selectedTrial=choice===trial.id
   const math=mathReview(inquiry,trial.id)
   const origins=math?.leads.filter(lead=>lead.origin&&lead.result?.id===trial.id).map(lead=>lead.source)??[]
   nodes.push({
    id:trial.id,lane:'D',trial,selectedTrial,title:trial.title,site:trial.site,math,
    status:trial.operator?operatorLabel(trial.operator):predictionLabel(trial),
    reading:trial.full_training?.rows.length
     ?t('拟合内','In-sample','En ajustement')+' '+fitGain(trial.full_training.mean)
     :fitGain(trial.stats.delta),
    references:[...new Set([trial.hypothesis,trial.parent,trial.training_probe??'',...origins].filter(id=>id&&id!==trial.id))]
   })
  }
  const replication=replications(b)?.replication
  if(b&&r)nodes.push({
   id:'F1',lane:inquiry?'F':'E',benchmark:true,title:replication?t(replication.n+' 个验证种子均值','Mean of '+replication.n+' held-out seeds','Moyenne de '+replication.n+' graines'):t('独立测试集性能对比','Independent test performance','Performance sur test indépendant'),
   status:benchmarkLabel(b.status),reading:replication?fitGain(replication.mean)+' · '+replication.positive+'/'+replication.n+' '+t('正增益','positive','positifs'):comparisonRows(r)[0].delta+' · n = '+r.n,site:'',
   references:inquiry?inquiry.trials?.filter(trial=>trial.id===choice).map(trial=>trial.id)??[]:b.design?.hypothesis?[b.design.hypothesis]:[]
  })
  // Cards are citations. Only connect a method when a saved design cites
  // a unit/method pair that this study actually opened.
  const registered=study.study_results
  const citations=new Map<MethodDesign,string[]>()
  if(registered){
   const sources=methodRecords(study).sources,used=new Map<string,Point>()
   // K1… are immutable numerical checks, not UI identifiers for citations.
   const prefix=study.hub||study.prerequisites?.length?'C':'K'
   for(const plan of [...registered.trials,registered.design]){
    if(!plan)continue
    const refs:string[]=[]
    for(const pair of new Set(plan.units??[])){
     const record=sources.get(pair)
     if(!record)continue
     const key=plan.hypothesis+'/'+pair
     let point=used.get(key)
     if(!point){
      const [unit,method]=pair.split('/')
      const checks=study.prerequisites?.filter(k=>k.hypothesis===plan.hypothesis&&k.method===method)??[]
      point={id:prefix+(used.size+1),lane:'K',title:record.method||method,status:unit,
       reading:checks.length?method+' · '+checks[0].id+(checks.length>1?' +'+(checks.length-1):''):method,
       references:[plan.hypothesis],site:'',source:{unit,method,paper:record.unit,premise:record.premise,limit:record.limit,sections:record.sections,designs:[],checks}}
      used.set(key,point)
      nodes.push(point)
     }
     const designs=point.source!.designs
     if(!designs.some(d=>d.derivation===plan.derivation&&d.rival===plan.rival&&d.falsifier===plan.falsifier))designs.push(plan)
     refs.push(point.id)
    }
    if(refs.length)citations.set(plan,refs)
   }
  }
  for(const d of study.directions??[]){
   const results=study.study_results,trial=results?.trials.find(item=>item.id===d.id)
   const refs=trial?citations.get(trial):undefined
   const hypothesis=trial?.hypothesis||d.hypothesis
   const parents=trial?.parents??d.parents??[]
   nodes.push({
    id:d.id,title:trial?trialTitle(trial):d.operation,lane:'D',site:d.target||d.site||'',measured:!!trial,
    reading:results&&trial?t('训练','Train','Entraînement')+' '+change(effect(trial.result,results.higher),results.unit):undefined,
    status:results?.selected===d.id?[roleText(trial?.role),t('已选','Selected','Retenu')].filter(Boolean).join(' · '):roleText(trial?.role)||(study.validated?.includes(d.id)?t('已验证','Validated','Validée'):statusText(d.status)),
    references:[...parents.filter(id=>id!==d.hypothesis&&id!==hypothesis),...refs??[hypothesis]],direction:d
   })
  }
 }
 const index=new Map(nodes.map(n=>[n.id,n]))
 // Only explicit identifiers are edges. Evidence can also precede a revised hypothesis.
 const edges=nodes.flatMap(n=>[...new Set(n.references)].filter(id=>id!==n.id&&index.has(id)).map(id=>({from:id,to:n.id})))
 return {nodes,index,edges,inquiry:!!study.benchmark?.inquiry&&!study.retired,hasHub:!!study.hub&&!!study.study_results&&!study.retired}
}
export type ResearchGraph=ReturnType<typeof researchGraph>
export function neighborhood(g:ResearchGraph,key:string,transitive=false){
 const parents=new Set<string>(),children=new Set<string>()
 const walk=(forward:boolean,seen:Set<string>)=>{
  const pending=[key]
  while(pending.length){
   const id=pending.pop()
   for(const e of g.edges){
    const next=forward?e.to:e.from
    if((forward?e.from:e.to)!==id||next===key||seen.has(next))continue
    seen.add(next)
    if(transitive)pending.push(next)
   }
  }
 }
 walk(false,parents);walk(true,children)
 return {parents,children,all:new Set([key,...parents,...children])}
}

export function layout(g:ResearchGraph,width:number,key:string,focus:boolean,height=Infinity){
 const context=neighborhood(g,key,true)
 const order:readonly Lane[]=g.hasHub?decisionLanes:g.inquiry?[...lanes,'F']:g.nodes.some(n=>n.lane==='K')?[...registeredLanes,'E']:lanes
 const shown=order.filter(lane=>g.nodes.length?g.nodes.some(n=>n.lane===lane):lane!=='O'&&(!g.inquiry||lane!=='E'&&lane!=='I'))
 const gap=g.hasHub?Math.max(30,Math.min(42,Math.floor((width-870)/6))):shown.length===5?51:66,margin=g.hasHub?14:25
 // The audit and its decision share the same trial and H. Keep all explicit
 // parents in the drawer but draw their common ancestry once on the canvas.
 const displayed=g.hasHub?g.edges.filter(({from,to})=>{
  const n=g.index.get(to)!
  if(n.pairedWith&&g.index.get(n.pairedWith)?.references.includes(from))return false
  if(n.evidence?.direction_id&&n.evidence.hypothesis===from&&g.index.has(n.evidence.direction_id))return false
  if(n.evidence&&n.references.some(id=>g.index.get(id)?.decision?.trial===from))return false
  if(n.direction&&g.index.get(from)?.decision?.choice==='revise'&&
    g.index.get(n.direction.hypothesis)?.references.includes(from))return false
  // A revised H may explicitly cite H1, D1, E1 and J1 in the same lineage.
  // Preserve independent branches, without drawing four parallel return lines.
  if(n.hypothesis)return !n.references.some(id=>{
   const ref=g.index.get(id)
   return ref?.decision?.evidence===from||ref?.evidence?.direction_id===from||ref?.evidence?.hypothesis===from
  })
  return true
 }):g.edges
 const longLinks=displayed.some(e=>Math.abs(shown.indexOf(g.index.get(e.to)!.lane)-shown.indexOf(g.index.get(e.from)!.lane))>1)
 const compact=g.nodes.some(n=>n.measured)||g.inquiry&&!g.nodes.some(n=>n.intervention||n.evidence)
 const top=longLinks?88:compact?60:70
 const w=Math.max(g.hasHub?130:170,Math.floor((width-2*margin-(shown.length-1)*gap)/shown.length))
 const columns=shown.map((lane,i)=>({lane,x:margin+i*(w+gap),nodes:g.nodes.filter(n=>n.lane===lane&&(!focus||context.all.has(n.id)))}))
 // Each audit and its follow-up remain two selectable records within one row.
 const paired=new Map<string,Point>()
 for(const col of columns)for(const n of col.nodes){
  if(n.pairedWith&&!paired.has(n.pairedWith)&&col.nodes.some(p=>p.id===n.pairedWith))paired.set(n.pairedWith,n)
 }
 const grouped=new Set(paired.values())
 const rows=columns.map(c=>({...c,nodes:c.nodes.filter(n=>!grouped.has(n))}))
 // A large method catalogue should not compress the claims and audits beside it.
 // Only source cards have a two-line form. Keep paired records tall enough for both buttons.
 const tracks=rows.map(c=>{
  const short=c.lane==='K'&&c.nodes.every(n=>n.source)
  const minimum=short?40:paired.size&&['D','E','I'].includes(c.lane)?100:compact?67:104
  const room=Math.floor((height-top)/Math.max(1,c.nodes.length))
  return {...c,dy:Math.max(minimum,Math.min(132,room))}
 })
 const content=Math.max(0,...tracks.map(c=>c.nodes.length*c.dy))
 const boxes=tracks.flatMap(({nodes,x,dy})=>nodes.flatMap((n,i)=>{
  const h=Math.min(116,dy-(dy<72?6:dy<102?8:12))
  const y=top+Math.round((content-nodes.length*dy)/2)+i*dy,decision=paired.get(n.id)
  if(!decision)return [{n,x,w,h,y,paired:false}]
  const half=Math.floor(h/2)
  return [{n,x,w,h:half,y,paired:true},{n:decision,x,w,h:h-half,y:y+half,paired:true}]
 }))
 const byId=new Map(boxes.map(b=>[b.n.id,b]))
 let lane=0
 const links=displayed.flatMap(({from,to})=>{
  const a=byId.get(from),b=byId.get(to)
  if(!a||!b)return []
  const active=!!key&&(key===from||key===to)
  const direct=b.x-a.x===w+gap
  const colorKey=color[b.n.lane]
  const x1=a.x+w,x2=b.x-6,y1=a.y+a.h/2,y2=b.y+b.h/2
  let path:string
  if(paired.get(from)===b.n)return []
  const curve=Math.min(gap-6,38)
  if(direct)path='M'+x1+' '+y1+' C'+(x1+curve)+' '+y1+','+(x2-curve)+' '+y2+','+x2+' '+y2
  else if(a.x-b.x===w+gap){
   const aim=b.x+w+6
   const lift=Math.min(30,Math.floor(Math.min(a.h,b.h)*.31))
   path='M'+a.x+' '+(y1-lift)+' C'+(a.x-24)+' '+(y1-lift)+','+(aim+24)+' '+(y2-lift)+','+aim+' '+(y2-lift)
  }
  else if(a.x===b.x){
   const x=a.x+w+19
   path='M'+x1+' '+y1+' Q'+x+' '+y1+' '+x+' '+(y1+Math.sign(y2-y1)*16)+' V'+(y2-Math.sign(y2-y1)*16)+' Q'+x+' '+y2+' '+(x1+6)+' '+y2
  }else{
   // The channels between columns keep long dependencies out of node text.
   const back=b.x<a.x,sign=back?-1:1,yy=63+(lane++%4)*6
   const s=back?a.x:x1,e=back?b.x+w+6:x2
   const p=s+sign*Math.min(22,gap/2),q=e-sign*Math.min(20,gap/2-6)
   const start=y1-Math.min(25,a.h*.28),end=y2-Math.min(25,b.h*.28)
   const r=8
   path=`M${s} ${start} H${p-sign*r} Q${p} ${start} ${p} ${start-r} V${yy+r} Q${p} ${yy} ${p+sign*r} ${yy} H${q-sign*r} Q${q} ${yy} ${q} ${yy+r} V${end-r} Q${q} ${end} ${q+sign*r} ${end} H${e}`
  }
  return [{id:from+'→'+to,path,active,dim:!!key&&!active&&!focus,color:active?colorKey:'color-mix(in srgb,'+colorKey+' 48%,#dce8f7)'}]
 })
 return {width:w*shown.length+gap*(shown.length-1)+margin*2,height:top+content,boxes,links,columns,w}
}
