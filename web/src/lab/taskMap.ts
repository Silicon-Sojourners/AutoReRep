import {t} from '../i18n'
import {colors,type Tone} from '../evidence/graph'
import type {Run} from '../api'
import type {LabGraph,LabNode,Role} from './hub'
import {decimal,measure,verdict,type Trial} from './model'
import {evidenceLabel,localizationOf,sourceGroups,trialEvidence} from './research'

// The right-hand checks are siblings. A performance verdict must never be
// drawn as a causal parent of the proposed explanation.
export function taskMap(run:Run,judge:(audit:Trial['audit'])=>Tone):LabGraph{
 const nodes:LabNode[]=[],links:LabGraph['links']=[],rows:NonNullable<LabGraph['rows']>=[]
 const x=[20,263,503,743,983],width=1204,w=190
 const mid=(n:LabNode)=>n.y+n.height/2
 function add(kind:Role,col:number,y:number,label:string,title:string,tone:Tone,trial?:Trial,caption='',body?:string,id=kind+'-'+(trial?.id||'')){
  const node={id,kind,x:x[col],y:y-52,width:w,height:104,label,title,caption,body,tone,trial}
  nodes.push(node)
  return node as LabNode
 }
 function edge(a:LabNode,b:LabNode,tone:Tone='blue',path?:string){
  const start=a.x+w,end=b.x-6,m=(start+end)/2
  links.push({from:a.id,to:b.id,id:a.id+'>'+b.id,color:colors[tone],branch:b.trial?.id||a.trial?.id||'',
   path:path||'M'+start+' '+mid(a)+' C'+m+' '+mid(a)+' '+m+' '+mid(b)+' '+end+' '+mid(b)})
 }
 const goal=add('task',0,79,t('研究目标','Objective','Objectif'),run.brief?.title||run.title,'blue',undefined,measure(run.lab?.metric))
 const past=new Map<string,LabNode>()
 let offset=0
 for(const tr of run.lab!.trials){
  const design=tr.task_study,notes=trialEvidence(run,tr.id),sources=sourceGroups(design?.sources)
  const h=Math.max(266,120*sources.length+26),center=offset+h/2
  const localization=localizationOf(run,tr)
  const hypothesis=add('hypothesis',1,center+(localization?61:0),tr.id+' · '+t('初步判断','Diagnosis','Diagnostic'),design?.diagnosis||tr.plan.claim||tr.plan.title,'blue',tr)
  const head=localization?add('patch',1,center-61,tr.id+' · '+t('表征替换','Patching','Substitution'),localization.claim,
    localization.result?'blue':'gray',tr,localization.sites?.join(' + ')):hypothesis
  if(localization)edge(head,hypothesis,'blue','M358 '+(head.y+104)+' V'+(hypothesis.y-5))
  const parents=Array.from(new Set(notes?.parents??tr.parents??[])).flatMap(id=>past.get(id)??[])
  if(!parents.length)edge(goal,head,'blue','M210 79 H227 V'+mid(head)+' H257')
  parents.forEach((parent,i)=>{
   const at=mid(head)+(i-(parents.length-1)/2)*Math.min(18,72/parents.length)
   const path=mid(parent)+82===offset?'M115 '+(mid(parent)+52):'M20 '+mid(parent)+' H6'
   edge(parent,head,'violet',path+' V'+at+' H257')
  })
  const units=sources.map((s,i)=>{
   const methods=Array.from(new Set(s.items.map(item=>item.method).filter(Boolean)))
   const roles=s.items.map(item=>[item.method?'`'+item.method+'`':'',item.role].filter(Boolean).join(' ')).join('\n\n')
   const u=add('unit',2,center+(i-(sources.length-1)/2)*120,s.id,s.title||s.id,'violet',tr,methods.join(' · '),roles,'unit-'+tr.id+'-'+i)
   u.unit={unit_id:s.id,unit_title:s.title,method_id:'',method_title:''}
   edge(hypothesis,u,'violet')
   return u
  })
  const procedure=add('experiment',3,center,tr.id+' · '+t('干预设计','Intervention','Intervention'),tr.plan.title,'blue',tr,'',design?.procedure)
  for(const source of units.length?units:[hypothesis])edge(source,procedure,'violet')
  const hypothesisTest=add('decision',4,center-61,t('机制预测','Prediction','Prévision'),evidenceLabel(notes?.mechanism),
   notes?.mechanism==='contradicted'?'red':notes?.mechanism==='exploratory'?'blue':'gray',tr,'',design?.prediction)
  const audit=add('audit',4,center+61,t('性能诊断','Performance','Performance'),verdict(tr.audit),judge(tr.audit),tr,
   measure(tr.plan.metric)+' · '+decimal(tr.audit?.scores?.candidate))
  edge(procedure,hypothesisTest,hypothesisTest.tone)
  edge(procedure,audit,audit.tone)
  const y=offset+h+57
  const review=add('reflection',0,y,tr.id+' · '+t('研究回顾','Reflection','Synthèse'),tr.next_question||tr.analysis||tr.state,'violet',tr,'',tr.analysis||tr.next_question)
  // Return on separate rails to avoid suggesting a link between the checks.
  edge(audit,review,'violet','M1078 '+(audit.y+104)+' V'+y+' H216')
  edge(hypothesisTest,review,'violet','M1173 '+mid(hypothesisTest)+' H1190 V'+(y+24)+' H216')
  past.set(tr.id,review)
  rows.push({id:tr.id,top:offset,bottom:y+69})
  offset=y+82
 }
 const band=offset
 const target=run.lab!.target
 if(target){
  const y=offset+70
  const from=past.get(target.from||run.lab!.selected||'')
  const selected=add('direction',1,y,t('已选方案','Selected','Sélection'),target.from||run.lab!.selected||target.plan.title,'blue',target)
  const trial=add('trial',2,y,t('独立留出','Holdout','Validation'),target.id+' · '+measure(target.plan.metric),'blue',target,target.audit?.n?'n = '+target.audit.n:'')
  const result=add('result',3,y,t('留出结果','Holdout result','Résultat'),verdict(target.audit),judge(target.audit),target,decimal(target.audit?.scores?.candidate))
  if(from)edge(from,selected,'blue','M210 '+mid(from)+' H235 V'+y+' H257')
  edge(selected,trial)
  edge(trial,result,result.tone)
  rows.push({id:target.id,top:offset,bottom:y+68})
  offset=y+78
 }
 return {nodes,links,rows,band,width,height:offset}
}
