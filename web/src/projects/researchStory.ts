import {t,ui,type Language} from '../i18n'
import {request} from '../api'
import type {Study} from './model'

type Text=Record<Language,string>
export type StorySection='observation'|'hypothesis'|'design'|'lesson'
export type SourceCheck={
 id:string,basis:'command'|'program'|'recomputed'|'receipt'|'record'|'unavailable',
 conflict:boolean,baseline?:number,candidate?:number,metric?:string,n?:number
}
export type StoryReview={
 sources:SourceCheck[],checks:Record<string,Check[]>,revisions:(StorySection|'title')[][]
}
export type Check=
 |{code:'unnormalized_log'}
 |{code:'residual_regression',groups:number[],slopes:number[]}
 |{code:'grid_minima',groups:number[],weights:number[],last_column:boolean}
 |{code:'unmatched_values',values:number[]}
 |{code:'aggregation',observed:number,official:number,metric:string,unit:string}
 |{code:'label_index',line:number,left:string,right:string,indices:string}
 |{code:'shrinkage',count:number,coefficient:string|number}
 |{code:'sample_weighting',divisor:string}
 |{code:'tail_slice',start:number,stop:number,block_start:number,block_stop:number,meaning:string}
 |{code:'reassigned',variable:string,initial_line:number,update_line:number}
 |{code:'foreground_excess',fit_row_zero_based:number,truth_fraction:number,baseline_fraction:number,candidate_fraction:number}
 |{code:'paired',positive:number,negative:number,count:number,guard:boolean|null,interval:number[]|null}
export type Story=Record<StorySection,Text&{refs:string[]}>&{
 title:Text,at:string,model:string,usage:{tokens:number,requests:number},review?:StoryReview
}
export type Publication={status:'ready'|'missing'|'unavailable'|'writing',story?:Story}
export function supportsStory(study:Study){
 return study.status==='completed'&&!study.retired&&!!study.study_results?.trials.length&&
   !!study.hypotheses?.length&&!!study.grounding?.observations?.length
}
export function publication(id:string,signal:AbortSignal,action?:'publish'|'rewrite'|'recheck',focus=''){
 const url='runs/'+encodeURIComponent(id)+'/research-story'+(action==='rewrite'?'?rewrite=true':action==='recheck'?'?recheck=true':'')
 return request<Publication>(url,action?'POST':'GET',action?{focus}:undefined,signal)
}
export function articleLanguages():Language[]{
 return ui.secondary?[ui.primary,ui.secondary]:[ui.primary]
}
export function sectionLabel(key:StorySection){
 return {
  observation:t('关键现象','Observation','Observation'),
  hypothesis:t('研究假设','Hypothesis','Hypothèse'),
  design:t('设计动机','Rationale','Méthode'),
  lesson:t('研究启发','Takeaway','Enseignement')
 }[key]
}
