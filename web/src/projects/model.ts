import {get, request, type RunStatus} from '../api'
import {t} from '../i18n'
import {inRange,localBounds,type Capacity} from '../intake/client'
import {decimal, measure} from '../lab/model'
import type {Performance,PanelPerformance,DesignReview} from './performance'
import type {Benchmark,BenchmarkSummary,DiagnosticRecord} from './benchmark'
import type {SourceProtocol} from './protocol'

export interface Pretrained {
  weights:string[]
  bytes:number
  weight_url?:string
  baseline?:{
    samples?:boolean
    metric:string, value:number, n:number, parameters:number,
    device:string, peak_mb?:number, scores:Record<string,number>
  }
}
export interface Source {
  reused_benchmark?:boolean
  registered?:boolean
  model?:string
  train_count?:number
  test_count?:number
  unit?:string
  higher?:boolean
  source_protocol?:SourceProtocol
  id:string
  title:string
  venue?:string
  paper_url?:string
  repo_url?:string
  commit?:string
  dataset:string
  has_data?:boolean
  metric:string
  data_note:string
  goal:string
  files:number
  holdout_used:boolean
  assessment_id?:string
  pretrained?:Pretrained
  geometry?:{name:string,n:number,frames:number,total:number,center:number[],extent:number,point:number,rmse:number,rel:number}[]
}
export interface Limits {
  minutes:number
  rounds:number
  gpu:boolean
  cpus:number
  memory_mb:number
}
export interface StudySummary {
  project_result?:import('./shelf').ProjectResult
  benchmark?:BenchmarkSummary
  performance?:Performance
  id:string
  retired?:boolean
  title?:string
  archived?:boolean
  executive_summary?:Partial<Record<'zh'|'en'|'fr',string>>
  project:Source
  goal:string
  model:string
  status:RunStatus
  created_at:string
  updated_at:string
  summary:string
}
export interface RouteNode {
  id:string
  title:string
  parents:string[]
  status:string
  note:string
}
export interface Action {
  at:string
  tool:string
  role:string
  summary:string
  detail:string
  node:string
}
export interface Comparison {
  against:string
  low:number
  high:number
  delta:number
}
export interface GroupBreakdown {
  benefited:number
  tied:number
  worsened:number
  group_mean_gain:number
  group_median_gain:number
  rescued?:number
  lost?:number
  prediction_changed?:number
  mae_reduction?:Record<string,number>
}
export interface Evaluation {
  id:string
  node:string
  claim:string
  prediction:string
  alternative:string
  control:string
  metric:string
  stage:'diagnosis'|'target'
  n:number
  scores:Record<string,number>
  comparisons:Comparison[]
  verdict:string
  reason:string
  units:string[]
  reviewed:boolean
  guards?:Record<string,number>
  by_arm?:Record<string,Record<string,number>>
  review?:string
  rationale?:string
  reference?:string
  analysis?:string
  command?:string
  mechanism?:string
  prediction_test?:{state:string,summary:string}
  guard_checks?:(Comparison&{metric:string,passed:boolean,max_drop?:number})[]
  n_groups?:number
  descriptive?:Record<'baseline'|'reference'|'control',GroupBreakdown>
  telemetry?:{stage:string,returncode:number,seconds:number,device?:string,peak_mb?:number,executed_files?:string[]}[]
  from?:string
}
export interface Study extends StudySummary, Limits {
  research?:import('./researchTrail').ResearchStep
  can_reopen_selection?:boolean
  hub?:import('./hub').DecisionHub
  study_results?:import('./studyResults').StudyResults
  source_protocol?:SourceProtocol
  benchmark?:Benchmark
  stage?:string
  active_hypothesis?:string
  grounding?:Grounding
  hypotheses?:Hypothesis[]
  routes?:MethodRoute[]
  evidence?:Evidence[]
  directions?:Direction[]
  validated?:string[]
  prerequisites?:{id:string,hypothesis:string,method:string,condition:string,command:string,minimum:number,maximum:number,status:string,value?:number,error?:string,readout?:{field:string,reduction:string,unit:string},opposite_signs?:number,reported_discrepancy?:{reported:number,host:number}}[]
  route:RouteNode[]
  events:Action[]
  evaluations:Evaluation[]
  conclusion:string
  files:string[]
  usage:{requests:number,tokens:number}
  elapsed?:number
  panels?:number
  hypothesis_panels?:number
  checkpoints?:{id:string,node:string,label:string}[]
}
export interface Grounding {
  version?:number
  resources?:{image?:string,gpu_memory_mb?:number,timeout?:number}
  task:{objective:string,estimand:string,evidence_level:string,baseline:string,scope:string}
  model:{entry:string,architecture:string,checkpoint:string,sites:string[],modifiable:string[]}
  data:{unit:string,relations:string[],splits:string,procedure:string}
  observations:{id:string,title:string,finding:string,command:number,sites:string[],device?:string,source?:string,output?:string,
    observation_type?:string,call?:number,slot?:number,axes?:string[],shape?:number[],paired_to?:string,noop?:boolean,unchanged?:boolean}[]
}
export interface Hypothesis {
  performance?:Performance
  context_ids?:string[]
  id:string,claim:string,estimand:string,prediction:string,falsifier:string,site:string,parents:string[],status:string,observations:string[]
}
export interface MethodRoute {
  id:string,hypothesis:string,specialist:string,baseline:string,confirmation:string,controls:string[],rationale:string
  methods:{unit:string,method:string,status:string,reason:string,support?:string,role?:string,level?:string,eligible?:boolean,unit_title?:string,method_title?:string}[]
}
export interface Evidence {
  reviewed?:boolean
  scoring?:string
  performance?:PanelPerformance
  design?:DesignReview
  task_scores?:{
    metric:string
    control_exposure?:{name:string,mean_abs_change:number,max_abs_change:number,exact_matches:Record<string,string>}[]
    gains:Record<string,number>
    scores:Record<'specialist'|'baseline',Record<string,number>>
    guard_declines:string[]
  }
  direction_id?:string
  analysis?:string
  gate?:boolean
  n?:number
  n_groups?:number
  route?:string
  checks?:{name:string,margin:number,low:number,high:number,passed:boolean}[]
  means?:Record<string,number|number[]>
  id:string,hypothesis:string,parents:string[],validity:string,direction:number|null,level:string|null,summary:string,protocol:string,kind:string,site:string
}
export interface Direction {
  site?:string
  predicted_change?:string
  control?:string
  stop?:string
  id:string,hypothesis:string,parents:string[],target:string,operation:string,scope:string,invariants:string[],status:string
}
export interface Catalog {projects:Source[],runs:StudySummary[]}
const base=(id:string)=>'projects/runs/'+encodeURIComponent(id)
export const projects={
  list:(signal?:AbortSignal)=>get<Catalog>('projects',signal),
  launch:(id:string,goal:string,limits:Limits,locale?:string)=>request<Study>('projects/'+encodeURIComponent(id)+'/start','POST',{goal:goal.trim(),...limits,locale}),
  researchSample:(id:string,index:number)=>'/api/runs/'+encodeURIComponent(id)+'/research-samples/'+index+'.png',
  study:(id:string,signal?:AbortSignal)=>get<Study>(base(id),signal),
  integrated:(id:string,signal?:AbortSignal)=>get<Study>('runs/'+encodeURIComponent(id),signal),
  patch:(id:string,update:{title:string}|{archived:boolean})=>request<unknown>(base(id),'PATCH',update),
  pause:(id:string)=>request<Study>(base(id)+'/pause','POST'),
  resume:(id:string,message:string,minutes:number)=>request<Study>(base(id)+'/resume','POST',{message:message.trim(),minutes}),
  read:(id:string,path:string,signal?:AbortSignal)=>get<{text:string}>(base(id)+'/file?'+new URLSearchParams({path}),signal),
  diff:(id:string,signal?:AbortSignal)=>get<{text:string}>(base(id)+'/diff',signal),
  diagnostic:async(id:string,trial:string)=>{
    const data=await request<DiagnosticRecord>(base(id)+'/diagnostics/'+encodeURIComponent(trial))
    if(data?.id!==trial||typeof data.source!=='string'||!data.source.trim())throw Error('Unavailable diagnostic source')
    return data
  },
  sample:(id:string,evaluation:string,index:number)=>request<import('./samples').SampleRow>(base(id)+'/samples/'+encodeURIComponent(evaluation)+'?index='+index),
  archive:(id:string)=>'/api/'+base(id)+'/bundle.zip'
}
export function validLimits(data:Limits,capacity?:Capacity){
  const max=localBounds(capacity)
  return inRange(data.minutes,1,1440)&&inRange(data.rounds,1,32)&&
    inRange(data.cpus,1,max.cpus)&&inRange(data.memory_mb,1536,max.memory)&&
    (!data.gpu||!capacity||!!max.gpu)
}
export function resumeMessage(study:Pick<Study,'goal'|'status'>,text:string){
  return text.trim()||(study.status==='completed'?study.goal.trim():'')
}
export const hasData=(item:Source)=>item.has_data??!!item.dataset
export function scope(item:Source,studyId?:string){
  if(!hasData(item))return t('自由探索','Exploration','Exploration')
  if(!item.holdout_used&&item.assessment_id&&item.assessment_id!==studyId)return t('评测分区已分配','Evaluation assigned','Évaluation attribuée')
  return item.holdout_used?t('留出已使用','Holdout used','Réserve utilisée'):t('留出可用','Holdout available','Réserve disponible')
}
export function httpLink(url?:string){
  if(!url)return
  try{
    const parsed=new URL(url)
    if(['http:','https:'].includes(parsed.protocol)&&!parsed.username&&!parsed.password)return parsed.href
  }catch{return}
}
export function statusText(key:string){
  const labels:Record<string,string>={
    retired:t('已撤回','Withdrawn','Retiré'),
    planned:t('待开展','Planned','Prévu'),active:t('进行中','In progress','En cours'),
    supported:t('获支持','Supported','Étayé'),limited:t('受限','Limited','Limité'),
    unresolved:t('未决','Unresolved','Indéterminé'),rejected:t('被反驳','Contradicted','Réfuté'),
    invalid:t('无效','Invalid','Invalide'),completed:t('已完成','Complete','Terminé'),
    exploratory:t('符合预测方向','Aligned with prediction','Sens attendu'),
    open:t('待探索','Open','À explorer'),pending:t('待验证','Pending','À vérifier'),
    inconclusive:t('无方向','Neutral','Neutre'),proposed:t('已提出','Proposed','Proposée'),
    validated:t('已验证','Validated','Validée'),
    provisional:t('初步支持','Provisional support','Appui provisoire'),
    closed:t('已收束','Closed','Clôturée'),
      measured:t('已测量','Measured','Mesurée'),
    confirmed:t('已确认','Confirmed','Confirmée'),falsified:t('被否证','Falsified','Réfutée'),analogy:t('类比','Analogy','Analogie'),
    contradicted:t('与预测相悖','Opposite direction','Sens contraire')
  }
  return Object.hasOwn(labels,key)?labels[key]:key
}
export function arm(key:string){
  const labels:Record<string,string>={
    candidate:t('候选方案','Candidate','Candidat'),baseline:t('原始基线','Baseline','Modèle initial'),
    control:t('竞争对照','Control','Témoin'),reference:t('独立参照','Reference','Référence')
  }
  return Object.hasOwn(labels,key)?labels[key]:key
}
export function stage(e:Pick<Evaluation,'stage'>){
  return e.stage==='target'?t('独立留出','Holdout','Réserve'):t('诊断','Diagnostic','Diagnostic')
}
export function hypothesisTests(s:Study){
  return s.retired?[]:s.evidence?.filter(e=>e.kind==='hypothesis')??[]
}
export function evidenceLabel(e:Evidence){
  if(e.validity==='X')return e.checks?.some(c=>c.name.startsWith('control_')&&c.high<0)
    ?t('对照需修订','Revise controls','Témoins à revoir')
    :t('设计需复核','Review design','Protocole à revoir')
  if(e.validity==='U')return t('待补证','More data needed','À approfondir')
  if(e.validity!=='V'||e.direction==null)return e.validity
  return [e.level,e.direction===1?statusText('supported'):e.direction===-1?t('低于要求','Below threshold','Sous le seuil'):statusText('inconclusive')].filter(Boolean).join(' · ')
}
export function routeLabel(status:string){
  return status==='limited'?t('路线待调整','Plan to revise','Piste à revoir'):statusText(status)
}
export function hypothesisLabel(h:Hypothesis,current?:string){
  if(h.id===current){
    if(h.status==='active'||h.status==='open')return t('当前假设','Current hypothesis','Hypothèse actuelle')
    return t('当前','Current','Actuelle')+' · '+mechanismLabel(h.status)
  }
  if(current&&h.status==='active')return t('历史分支','Earlier branch','Branche antérieure')
  return mechanismLabel(h.status)
}
function mechanismLabel(status:string){
  if(status==='unresolved')return t('机制待补证','Mechanism pending','Mécanisme à étayer')
  if(status==='supported')return t('假设获支持','Hypothesis supported','Hypothèse étayée')
  if(status==='limited')return t('低于假设预期','Below prediction','Sous la prédiction')
  return statusText(status)
}
export function assessmentLabel(study:Study,e:Evaluation){
  if(!study.evidence||e.verdict!=='supported')return statusText(e.verdict)
  if(e.stage==='diagnosis')return t('诊断获支持','Diagnostic support','Diagnostic étayé')
  const item=study.evidence.find(row=>row.kind==='intervention'&&row.id===e.id)
  return item?.direction_id&&study.validated?.includes(item.direction_id)&&item.validity==='V'&&item.direction===1?
    t('干预已验证','Intervention validated','Intervention validée'):t('分数改善，干预未确认','Score improved, intervention unconfirmed','Score amélioré, intervention non confirmée')
}
export function lowerIsBetter(metric:string){
  return ['mae','mse','rmse','peak_mae','log_loss','brier'].includes(metric)
}
export function primary(metric:string){
  return measure(metric)+(lowerIsBetter(metric)?' ↓':' ↑')
}
export function score(metric:string,value?:number){
  if(!Number.isFinite(value))return '—'
  if(metric==='accuracy'||metric==='miou')return decimal(value!*100)+'%'
  return decimal(value)+(metric==='psnr'?' dB':'')
}
export function latestEvidence(evaluations:Evaluation[]){
  return evaluations.findLast(e=>e.stage==='target')??evaluations.at(-1)
}
export function closestControl(e:Evaluation){
  if(e.verdict==='invalid')return
  const rows=['baseline','control','reference'].map(key=>e.comparisons?.find(row=>row.against===key))
  if(!rows.every((row):row is Comparison=>!!row&&[row.delta,row.low,row.high].every(Number.isFinite)))return
  return rows.reduce((a,b)=>a.delta<=b.delta?a:b)
}
export function gain(metric:string,value:number){
  const scaled=['accuracy','miou'].includes(metric)
  const suffix=scaled?' '+t('个百分点','pp','points'):metric==='psnr'?' dB':''
  return (value>0?'+':'')+decimal(scaled?value*100:value)+suffix
}
// One shared domain across all comparisons, including the no-effect line.
export function domain(rows:Comparison[]){
  const values=rows.flatMap(r=>[r.low,r.high,r.delta]).filter(Number.isFinite)
  const low=Math.min(0,...values), high=Math.max(0,...values)
  const pad=(high-low)*.08||1
  return (n:number)=>100*(n-low+pad)/(high-low+2*pad)
}
