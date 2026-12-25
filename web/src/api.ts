import type {LabConfig,Notebook,OpenDataset,Observations,TorchProject} from './lab/model'
import type {Research, ResearchMode, RunOptions} from './lab/research'
import {t,ui} from './i18n'
export type Dataset = 'kmnist' | OpenDataset
export type Mode = 'offline' | 'auto' | 'model'
export type Strategy = 'auto' | 'channel' | 'subspace'
export type RunStatus = 'queued' | 'running' | 'completed' | 'paused' | 'failed'
export type Objective = 'explore' | 'compress' | 'focused'
export interface Budget {
  limit:number,used:number,remaining:number,completed:number,eligible:number,
  active_seconds:number,max_minutes:number|null,stop?:string,holdout_used:boolean
}
export interface ResearchInput {
  objective?: Objective
  max_minutes?: number | null
  title: string
  question: string
  dataset: Dataset
  seed: number
  rounds: number
  goal: 'diagnosis' | 'intervention'
  mode: Mode
  strategy: Strategy
  fraction: number | null
  upload?: string
  initialization?:string
}
export interface Summary extends ResearchInput {
  registered?:boolean
  project_result?:import('./projects/shelf').ProjectResult
  source_protocol?:import('./projects/protocol').ProtocolSummary
  benchmark?:import('./projects/benchmark').BenchmarkSummary
  performance?:import('./projects/performance').Performance
  archived?:boolean
  retired?:boolean
  executive_summary?:Partial<Record<'zh'|'en'|'fr',string>>
  research?:Research
  profile?:string
  research_mode?:ResearchMode
  task_id?:string
  lab_kind?:string
  presentation?:{title?:string,scope?:string,note?:string,caveat?:string}
  engine_version?:string
  diagnosis?:Summary['holdout']
  holdout?:(Pick<Audit,'validity'|'direction'|'level'>&{id?:string,goal_progress?:import('./lab/model').LabAudit['goal_progress'],reviewed:boolean,n?:number,metric?:string,top1?:import('./lab/model').Top1,
    scores?:Partial<Record<'baseline'|'candidate'|'control'|'reference',number>>})|null
  brief?:{kind:string,title:string,objective:string,success:string,scope:string}
  engine?:'openlab'|'compression'
  unit_id?:string
  budget?:Budget
  selection?:{evidence:string,hypothesis:string,rank:number,criterion:string,low:number}
  id: string
  stage: string
  status: RunStatus
  created_at: string
  updated_at: string
  finished_at?: string | null
  summary: string
  round: number
  model: string
}
export interface Transfer {
  unit_id:string, method_id:string, title:string, method:string, role:string, domain:string,
  adaptation:string, limitation:string, evidence:string, relation:string, source_limit:string
}
export interface Companion {
  unit_id:string, method_id:string, title:string, meaning:string, n:number, sampled:boolean,
  unit:string, value?:number, issue?:string
}
export interface Hypothesis {
  rank?:number
  transfers?:Transfer[]
  id: string
  claim: string
  prediction: string
  limit: string
  strategy: 'channel' | 'subspace'
  fraction: number
  status: 'active' | 'supported' | 'limited' | 'rejected' | 'abstained'
  reason: string
  outcome?:string
  evidence?:string
  origin?:string
  draft?:{claim:string,prediction:string,limit:string,reason:string}
}
export interface Route {
  hypothesis_id: string
  units: (UnitInfo & { id: string, title: string, summary: string })[]
  candidates: { id: string, title: string, eligible:boolean, source?:{unit_id:string,evidence:string}, conditions:{title:string,value:number|null}[] }[]
  specialist: string | null
  baseline: string | null
  confirmation: string | null
  controls: string[]
  complete: boolean
}
export interface Metric {name: string, value: number, unit: string}
export interface Distribution {
  classes:{label:number,actual:number,predicted:number,recall:number|null,original_recall:number|null}[]
  missing:number[]
  top_confusions:{actual:number,predicted:number,count:number}[]
}
export type RecordData = Record<string, unknown>
export interface Audit {
  validity: 'V' | 'U' | 'X'
  direction: -1 | 0 | 1 | null
  level: 'D' | 'F' | 'A' | null
  eligible: boolean
  summary: string
  checks: {name: string, passed: boolean, detail: string}[]
  metrics: Metric[]
  distribution?:Distribution
  comparisons?: {name:string,delta:number,low:number,high:number,unit:string}[]
}
export interface Experiment {
  companions?:Companion[]
  id: string
  hypothesis_id: string
  kind: 'prerequisite' | 'hypothesis' | 'intervention'
  protocol: RecordData & {rank?:number,width?:number,split?:string,sample_size?:number,criteria?:string[],round_id?:number,methods?: Record<string,string>,margin_pp?:number}
  result: RecordData & {artifacts?:string[],checks?:Audit['checks'],effective_rank?:number} | null
  audit: Audit | null
}
export interface RunEvent {
  stage: string
  title: string
  summary: string
  time: string
  round: number
  details: RecordData
}
export interface MechanismChoice {
  observation:string,first:string,rival:string,choice:string,failure:string
}
export interface Run extends Summary {
  torch_project?:TorchProject
  lab?:Notebook
  interactions?:{role:string, round:number, tools:{name:string,args:RecordData,result:unknown}[],calls?:{model:string,tokens:number,tools:string[]}[],issue?:string,response?:unknown,draft?:unknown,selection?:MechanismChoice}[]
  events: RunEvent[]
  card: RecordData | null
  hypotheses: Hypothesis[]
  routes: Route[]
  experiments: Experiment[]
  directions: {id: string,hypothesis_id: string,operation: string,status:'pending'|'validated'|'delimited'|'rejected',source:string,protocol?:string,evidence?:string}[]
  validated:string[]
  commentary?:{interpretation:string,alternative:string}
  conclusion: string
  usage: {requests:number, tokens:number}
  error: string | null
  model_issue?:string
}
export interface Status {
  exhibition?:boolean
  notice?:string
  connected: boolean
  model: string
  kb: Stats
  datasets: {id: Dataset,title: string,available:boolean,description:string}[]
  version: string
}
export interface Settings {
  connected: boolean
  model: string
  mode: Mode
  kb_path: string
  libraries?: {paper?:string,extended?:string}
  data_dir: string
}
export type Kind = 'paper' | 'unit' | 'method'
export interface UnitMethod {id:string,title:string,type:string,evidence:string,executable:boolean}
export interface UnitInfo {
  title_en?:string
  collection?:string
  venue?:string
  evidence_role?:string
  domain?:string
  subtopic?:string
  paper_id?:string|null
  facets?:Record<string,string>
  methods?:UnitMethod[]
  match?:{fields:string[],terms:string[],reason:string,score:number}
}
export interface Entry extends UnitInfo {id: string, title: string, kind: Kind, group: string, companion?:string, executable?:boolean}
export type Hit = Entry & {summary:string,score:number}
export interface Stats {papers:number,units:number,methods:number,relations:number,source?:string}
export interface Network {
  nodes: Entry[]
  domains?:{id:string,title:string}[]
  families?:{id:string,title:string}[]
  edges: {source:string,target:string,type:string,executable?:boolean}[]
  stats: Stats
}
export interface Knowledge extends Entry {
  historical?:boolean
  content: string
  metadata: RecordData
  relations: (Entry & {type:string,source:string,target:string,evidence:string})[]
}

export async function request<T>(path: string, method='GET', payload?: unknown, signal?:AbortSignal): Promise<T> {
  const upload = payload instanceof FormData
  const response = await fetch('/api/' + path, {
    method,
    signal,
    headers: payload!==undefined && !upload ? { 'Content-Type': 'application/json' } : {},
    body: upload ? payload : JSON.stringify(payload)
  })
  if (!response.ok) {
    const issue = await response.json().catch(() => null)
    const detail = issue?.detail ?? issue?.message
    throw new Error(Array.isArray(detail) ? detail.map(item => item.msg ?? item).join(', ')
      : typeof detail === 'string' ? detail : t('本地服务错误','Local service error','Erreur du service local')+' '+response.status)
  }
  if (response.status === 204) return undefined as T
  return response.json()
}

export const get=<T>(path:string,signal?:AbortSignal)=>request<T>(path,'GET',undefined,signal)

export const api = {
  branch:(run:string,question:string,options:RunOptions)=>request<Run>('runs/'+encodeURIComponent(run)+'/continue','POST',{question:question.trim(),...options}),
  gallery:(id:string,curate=false,trial?:string)=>request<import('./gallery/model').Gallery>('runs/'+encodeURIComponent(id)+'/gallery'+(trial?'?trial='+encodeURIComponent(trial):''),curate?'POST':'GET'),
  initialize:(payload:FormData)=>request<{id:string,data:import('./visual/model').VisualData}>('initialize','POST',payload),
  discard:(id:string)=>request<void>('initialize/'+id,'DELETE'),
  visual:(id:string,experiment='')=>request<{data:import('./visual/model').VisualData,brief?:import('./visual/model').VisualBrief}>('visual/'+id+'?experiment='+encodeURIComponent(experiment)),
  guide:(id:string,experiment:string,question:string)=>request<import('./visual/model').VisualBrief>('visual/'+id+'/guide','POST',{experiment,question,locale:ui.primary}),
  status: (signal?:AbortSignal) => get<Status>('status',signal),
  runs: (signal?:AbortSignal) => get<Summary[]>('runs',signal),
  run: (id:string,signal?:AbortSignal) => get<Run>('runs/' + encodeURIComponent(id),signal),
  openlab:()=>request<LabConfig>('openlab'),
  observations:(run:string,trial:string)=>request<Observations>('runs/'+encodeURIComponent(run)+'/observations/'+encodeURIComponent(trial)),
  source:async(run:string,name:string,signal?:AbortSignal)=>{
    const response=await fetch('/api/runs/'+encodeURIComponent(run)+'/files/'+encodeURIComponent(name),{signal})
    if(!response.ok||response.headers.get('content-type')?.includes('text/html'))throw Error('Source unavailable')
    return response.text()
  },
  create: (input: ResearchInput) => request<Run>('runs','POST',input),
  action: (id:string, action:'stop'|'resume') => request<Run>('runs/' + encodeURIComponent(id) + '/' + action,'POST'),
  rename: (id:string,title:string) => request<void>('runs/' + encodeURIComponent(id),'PATCH',{ title }),
  archive:(id:string,archived:boolean)=>request<void>('runs/'+encodeURIComponent(id),'PATCH',{archived}),
  remove: (id:string) => request<void>('runs/' + encodeURIComponent(id),'DELETE'),
  settings: (signal?:AbortSignal) => get<Settings>('settings',signal),
  checkSettings: (model:string,apiKey:string) => request<{ok:boolean,message:string}>('settings/check','POST',{
    model:model.trim(),...(apiKey.trim()?{api_key:apiKey.trim()}:{})
  }),
  updateSettings: (data:Partial<Settings> & {api_key?:string}) => request<Settings>('settings','PUT',data),
  match:(query:string)=>request<Hit[]>('knowledge/match?'+new URLSearchParams({q:query})),
  reindex: () => request<Network>('knowledge/reindex','POST'),
  graph: () => request<Network>('knowledge'),
  entry: (id: string,historical=false) => request<Knowledge>('knowledge/' + encodeURIComponent(id)+(historical?'?historical=true':'')),
  search: (query:string, kind?:Kind) => request<Hit[]>('knowledge/search?' + new URLSearchParams({
    q:query, ...(kind ? {kind} : {})
  })),
}

export function errorText(e:unknown) {
  return e instanceof Error && e.message !== 'Failed to fetch' ? e.message :
    t('无法连接本地服务，请检查 AutoReRep 是否已启动。','Cannot reach the local service. Check that AutoReRep is running.','Vérifiez que le service local AutoReRep est lancé.')
}
