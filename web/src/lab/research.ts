import {t} from '../i18n'
import type {Run} from '../api'
import type {PatchResult} from './inquiry'
import type {Trial} from './model'

export type ResearchMode='autonomous'|'quick'|'guided'
export interface RunOptions {research_mode:ResearchMode,rounds:number,max_minutes?:number|null,gpu?:boolean,profile?:string}
export type Finding='supported'|'contradicted'|'unresolved'|'exploratory'|'limited'
export interface EvidenceStep {
 trial:string
 parents?:string[]
 effect:Finding
 mechanism:Finding
 reason:string
 question:string
}
export interface Research {
 can_continue?:boolean
 exploration_only?:boolean
 parent_id?:string|null
 children?:{id:string,question:string}[]
 effect?:Finding
 mechanism?:Finding
 next_question?:string
 history?:EvidenceStep[]
}
export interface TaskStudy {
 localization?:{claim:string,alternative:string,prediction:string,code:string,sites:string[],result?:PatchResult,error?:string,status:string}
 diagnosis:string
 prediction:string
 procedure:string
 observed:string
 controls:string
 sources:{id:string,title:string,role:string,method?:string}[]
 prediction_test?:{state:Finding,low:number,high:number,delta:number,n:number,summary:string}
}
export function modeName(value:ResearchMode){
 return {
   autonomous:t('自主科研','Autonomous','Autonome'),
   guided:t('人机协作','Guided','Guidée'),
   quick:t('快速验证','Quick test','Test rapide')
 }[value]
}
export function evidenceLabel(status?:Finding){
 return status?({
   supported:t('获支持','Supported','Étayée'),
   contradicted:t('被反驳','Contradicted','Contredite'),
   unresolved:t('未决','Unresolved','Indéterminée'),
   exploratory:t('探索中','Exploratory','Exploratoire'),
   limited:t('受限','Limited','Limitée')
 }[status]||status):t('尚无判定','Pending','En attente')
}
// Keep observations scoped to the trial that produced them. A later result
// cannot certify an earlier explanation, even for a selected intervention.
export function trialEvidence(run:Pick<Run,'research'>,trial?:string) {
 return run.research?.history?.findLast(item=>item.trial===trial)
}
export function localizationOf(run:Pick<Run,'lab'>,trial?:Trial) {
 if(!trial)return
 const source=trial.from?run.lab?.trials.find(t=>t.id===trial.from):trial
 return trial.task_study?.localization??source?.task_study?.localization??run.lab?.localization?.[source?.id||trial.id]
}
// A single paper may supply several independent mathematical methods.
export function sourceGroups(sources:TaskStudy['sources']=[]) {
 const units=new Map<string,{id:string,title:string,items:TaskStudy['sources']}>()
 for(const source of sources){
  if(!units.has(source.id))units.set(source.id,{id:source.id,title:source.title,items:[]})
  units.get(source.id)!.items.push(source)
 }
 return Array.from(units.values())
}
export function modelName(value:string){
 return value==='gpt-6.3-astra'?'OpenAI · Astra 6.3':value
}
export function provider(value:string){
 return value.trim().startsWith('deepseek-')?'DeepSeek':'OpenAI'
}
