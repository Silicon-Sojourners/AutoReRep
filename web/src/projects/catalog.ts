import type {Summary} from '../api'
import {datasets,recentHint,taskCaption} from '../format'
import {ui,t,primaryText} from '../i18n'
import type {StudySummary,Source} from './model'
import {decimal,measure} from '../lab/model'
import {fitChange,scoredResult,type Benchmark,type BenchmarkSummary} from './benchmark'

type Brief=Pick<StudySummary,'summary'|'executive_summary'>&Partial<Pick<StudySummary,'status'|'retired'|'benchmark'|'project_result'>>&{conclusion?:string}
export function outcome(study:Pick<Brief,'benchmark'|'status'|'retired'>){
 const b:BenchmarkSummary|undefined=study.benchmark
 if(!b||b.status!=='scored'||study.status!=='completed'||study.retired||!Number.isInteger(b.test_count)||b.test_count<=0)return
 const r='result' in b?scoredResult(b as Benchmark):undefined
 const pair='result' in b?r?{baseline:r.baseline[b.metric],candidate:r.candidate[b.metric],seed:(b as Benchmark).seed,development:'seed_review' in b}:undefined:b.outcome
 if(!pair||![pair.baseline,pair.candidate].every(Number.isFinite))return
 const percent=['accuracy','balanced_accuracy','macro_f1'].includes(b.metric)
 const format=(n:number)=>percent?Number((100*n).toFixed(2))+'%':decimal(n)
 const seed=pair.development?primaryText('开发种子','Development seed','Graine initiale'):primaryText('种子','Seed','Graine')
 const suffix=pair.seed!=null?' · '+seed+' '+pair.seed:pair.development?' · '+seed:''
 const mean='replication_mean' in pair?pair.replication_mean:undefined
 const spread=mean==null||!Number.isFinite(mean)?'':percent?fitChange(mean)+' '+primaryText('个百分点','pp','points'):(mean>0?'+':'')+decimal(mean)
 return {label:measure(b.metric)+suffix,a:format(pair.baseline),b:format(pair.candidate),n:b.test_count,spread}
}
export function localized(study:Brief){
 const versions=study.executive_summary
 const readout=versions?.[ui.primary]?.trim()
 if(ui.primary==='fr')return readout||versions?.en||study.summary||''
 const candidates=[readout,study.summary,study.conclusion].filter((v):v is string=>!!v?.trim())
 // A missing translation must not silently substitute a differently worded interpretation.
 const matches=(v:string)=>/\p{Script=Han}/u.test(v)===(ui.primary==='zh')
 if(readout&&matches(readout))return readout
 const project=study.project_result
 if(study.status==='completed'&&!study.retired&&project?.basis==='replication'&&project.delta!=null&&Number.isFinite(project.delta)){
   const gain=project.metric==='accuracy'?fitChange(project.delta)+' pp':decimal(project.delta)
   return primaryText('验证种子平均增益','Mean replication gain','Gain moyen de réplication')+' · '+measure(project.metric)+' '+gain
 }
 const result=project?.status==='unknown'?undefined:outcome(study)
 if(result)return primaryText('独立测试','Independent test','Test indépendant')+' · n = '+result.n+' · '+result.label+' '+result.a+' → '+result.b
 const matching=candidates.find(matches)
 if(matching)return matching
 return candidates.length||Object.keys(versions??{}).length
  ?primaryText('暂无中文摘要，可查看原始研究记录。','No English summary is available. See the original study record.','Consultez le texte original.')
  :''
}
export function projectTitle(item:Summary|StudySummary){
 const title=item.title||('project' in item?item.project.title:item.question)
 // Older probe titles included an intended shot count before a protocol was registered.
 const protocol='project' in item?item.project.source_protocol:item.source_protocol
 if(!item.benchmark&&!protocol?.constraints?.shots&&(item.project_result?.basis==='probe'||item.performance?.target==='untested')){
   return title.replace(/\s*(?:·\s*)?\d+[\s‑–-]*shot\b/gi,'').trim()||title
 }
 return title
}
export function mergeStudies(runs:Summary[],compat:StudySummary[]){
 const known=new Set(runs.map(s=>s.id))
 const current=runs.map(item=>{
   const title=projectTitle(item)
   return {
     id:item.id,title,goal:item.question,dataset:item.presentation?.scope||(item.lab_kind==='taskbench'&&item.brief?.title)||datasets[item.dataset]||item.dataset,
     hint:recentHint({...item,title}),item,legacy:undefined,autonomous:item.lab_kind==='autonomous',performance:item.performance,benchmark:item.benchmark,
     archived:!!item.archived,retired:!!item.retired,updated_at:item.updated_at,status:item.status,summary:localized(item),model:item.model
   }
 })
 const previous=compat.filter(s=>!known.has(s.id)).map(s=>{
   const title=projectTitle(s)
   return {
     id:s.id,title,goal:s.goal,dataset:s.project.dataset,hint:title+' · '+s.goal,
     item:undefined,legacy:s,autonomous:true,performance:s.performance,benchmark:s.benchmark,archived:!!s.archived,retired:!!s.retired,updated_at:s.updated_at,
     status:s.status,summary:localized(s),model:s.model
   }
 })
 return [...current,...previous].sort((a,b)=>Date.parse(b.updated_at)-Date.parse(a.updated_at))
}
export type StudyItem=ReturnType<typeof mergeStudies>[number]
export function sidebarTitle(title:string){
 const parts=title.split(' · ')
 if(parts.length<3||parts.some(part=>!part.trim()))return {heading:title,condition:''}
 return {heading:parts.slice(0,2).join(' · '),condition:parts.slice(2).join(' · ')}
}
export function recentStudies(items:StudyItem[]){
 const rows=items.filter(row=>!row.archived).slice(0,7)
 const titles=rows.map(row=>row.item?.lab_kind==='taskbench'?taskCaption(row.item):row.title)
 return rows.map((row,i)=>{
   const {heading,condition}=sidebarTitle(titles[i])
   if(titles.indexOf(titles[i])===titles.lastIndexOf(titles[i]))return {...row,heading,condition}
   const suffix=row.id.slice(0,6)
   const token=rows.some((other,j)=>i!==j&&titles[j]===titles[i]&&other.id.startsWith(suffix))?row.id:suffix
   return {...row,heading,condition:[condition,token].filter(Boolean).join(' · '),hint:row.hint+' · '+token}
 })
}
export const isCurrent=(item:StudyItem)=>item.item?.lab_kind==='autonomous'
export const origin=(item:StudyItem)=>isCurrent(item)?t('自主立项','Autonomous','Autonome'):t('历史项目','Previous study','Étude antérieure')
function matcher(query:string){
 const terms=query.toLocaleLowerCase().trim().split(/\s+/).filter(Boolean)
 return (fields:(string|undefined)[])=>{
   if(!terms.length)return true
   const text=fields.join(' ').toLocaleLowerCase()
   return terms.every(term=>text.includes(term))
 }
}
export function searchSources(sources:Source[],query:string){
 const matches=matcher(query)
 return sources.filter(p=>matches([p.id,p.title,p.dataset,p.venue,p.model,p.metric]))
}
export function searchStudies(all:StudyItem[],query:string,status:string,archived:boolean,scope='all'){
 const matches=matcher(query)
 return all.filter(row=>{
   if(scope!=='all'&&isCurrent(row)!==(scope==='current'))return false
   if(row.archived!==archived||status!=='all'&&(row.retired?'retired':row.status)!==status)return false
   return matches([row.id,row.title,row.goal,row.dataset,row.model,row.summary,row.benchmark?.name,row.benchmark?.metric,row.legacy?.project.venue,row.item?.task_id,row.item?.profile,row.item?.presentation?.title])
 })
}
export function routePage(hash:string){
 return hash.split(/[/?]/,1)[0]
}
export function destination(hash:string){
 const [page,id,section,...rest]=hash.split('/')
 if(page==='projects'&&id)return ['run',id,...(section?[section==='results'?'evidence':section==='activity'?'trace':section]:[]),...rest].join('/')
 if(page==='history'||page==='workspace')return ['demos','papers','tasks'].includes(id)?'workspace/'+id:'workspace'
 const target=routePage(hash)
 if((target==='run'||target==='copy')&&(!id||page!==target))return 'workspace'
 if(!['run','copy','knowledge','exhibition','new'].includes(target))return 'workspace'
 return hash
}
