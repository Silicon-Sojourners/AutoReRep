import {t} from '../i18n'
import type {FitInquiry} from './benchmark'

interface AnalyticPanel{
 regime:'full'|'folds'
 seed:number
 kind:'constant'|'affine'|'quadratic'|'max_affine'|'unknown'
 checked:number
 failures:number
 turn_before_unit:number
}
export interface MathCheck{
 id:string
 status:'passed'|'rejected'|'control'|'unverified'
 direction:'increase'|'decrease'|'control'|'custom'
 potential:string
 step_rule:'constant'|'adaptive'|'none'
 gate_scope:'fit'|'query'|'both'|'none'
 checked:number
 mismatches:number
 active:number
 reversed:number
 analytic?:AnalyticPanel[]
 errors:string[]
 warnings:string[]
 facts:string[]
 parent?:string
}
export interface MathLead{
 id:string
 source:string
 site?:string
 cosines?:number[]
 response_ratios?:number[]
 dose:number
 full:number[]
 folds:number[]
 status:'pending'|'tested'|'refuted'
 trial?:string
 reason:string
}
type Equation=string|string[]
export interface OperatorLaw{
 direction:MathCheck['direction']
 step_rule?:MathCheck['step_rule']
 gate_scope?:MathCheck['gate_scope']
 potential?:Equation
 step?:Equation|number
 when?:Equation
 field?:Equation
}
function equations(law:OperatorLaw){
 const groups=(['potential','step','when','field'] as const).flatMap(key=>{
  const value=law[key]
  if(value==null)return []
  const lines=(Array.isArray(value)?value:[String(value)]).flatMap(line=>line.split(/\r?\n/))
  return lines.length?[{key,lines}]:[]
 })
 const steps=groups.find(g=>g.key==='step')?.lines
 const step=steps?.length===1&&steps[0].length<=48?steps[0]:undefined
 return {groups:groups.filter(g=>g.key!=='step'||!step),step}
}
export interface MathReview{
 version:1
 checks:MathCheck[]
 corrections?:Record<string,{id:string,mismatches:number,checked:number,verdict:string,reading?:string}>
 leads:MathLead[]
 repairs:{id:string,title:string,errors:string[]}[]
}

export function checkLabel(status:MathCheck['status']){
 return {
  passed:t('局部核对通过','Local check passed','Contrôle local réussi'),
  rejected:t('核对未通过','Check failed','Échec du contrôle'),
  control:t('对照','Control','Témoin'),
  unverified:t('尚未核实','Unverified','Non vérifié')
 }[status]
}
function rayCoverage(panels?:AnalyticPanel[]){
 if(!panels?.length)return
 // Only recognized laws with active rows contribute. A missing identity is not a zero-residual test.
 const tested=panels.filter(p=>['constant','affine','quadratic','max_affine'].includes(p.kind)&&p.checked>0)
 const sum=(key:'checked'|'failures'|'turn_before_unit')=>tested.reduce((n,p)=>n+p[key],0)
 return {
  checked:sum('checked'),failures:sum('failures'),peaks:sum('turn_before_unit'),
  kinds:[...new Set(tested.map(p=>p.kind))]
 }
}
export function mathReview(q?:FitInquiry,id?:string){
 const review=q?.math_review
 if(!review||review.version!==1)return
 const trials=new Map(q.trials?.map(row=>[row.id,row]))
 const checks=(review.checks??[]).filter(r=>!id||r.id===id).map(row=>{
  const correction=review.corrections?.[row.id]
  const trial=trials.get(row.id),law=trial?.operator?.prediction?.law
  const projections=(row.warnings??[]).flatMap(text=>{
   const m=text.match(/^(?:full|folds)\/\d+ actual along reference = ([+\d.e-]+) times the declared step \(least squares\)\./i)
   return m&&Number.isFinite(Number(m[1]))?[Number(m[1])]:[]
  })
  return {...row,linked:!!trial,site:trial?.site,coverage:rayCoverage(row.analytic),
   direction:law?.direction??row.direction,step_rule:law?.step_rule??row.step_rule,gate_scope:law?.gate_scope??row.gate_scope,
   equations:law?equations(law):undefined,
   projection:projections.length?[...new Set([Math.min(...projections),Math.max(...projections)])].join(' – '):undefined,
   correction:correction?.id===row.id?correction:undefined}
 })
 // A lead is a counterfactual on its source. Only the named follow-up has measured results.
 // Never strip historical prefixes like "prior/" when resolving local node IDs.
 const leads=(review.leads??[]).flatMap(lead=>{
  const origin=trials.get(lead.source)
  const result=lead.status!=='pending'&&lead.trial&&lead.trial!==lead.source?trials.get(lead.trial):undefined
  if(id&&id!==origin?.id&&id!==result?.id)return []
  const minCosine=lead.cosines?.length&&lead.cosines.every(Number.isFinite)?Math.min(...lead.cosines):undefined
  const ratios=lead.response_ratios
  const responseRange=ratios?.length&&ratios.every(Number.isFinite)?[Math.min(...ratios),Math.max(...ratios)]:undefined
  return [{...lead,origin,result,minCosine,responseRange}]
 })
 const repairs=id?[]:review.repairs??[]
 if(checks.length||leads.length||repairs.length)return {checks,leads,repairs}
}
export type MathReviewView=NonNullable<ReturnType<typeof mathReview>>
