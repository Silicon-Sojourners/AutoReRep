import {locale,t,type Language} from '../i18n'
import type {Study} from './model'
import {decisionFor,type HubDecision} from './hub'

export interface TrialReading {
  scope?:'in_sample'|'cross_fit'|'target'
  partitions?:number
  n?:number
  n_groups?:number
  baseline:number
  candidate:number
  interval:[number,number]|null
  wins:number
  losses:number
  details?:{
    primary?:string
    scenes?:Record<string,{baseline:number,candidate:number,valid_points:number,view_gains?:number[],leave_one_view_out?:number[]}>
    changed?:number,classes?:number,categories?:number,images?:number,pairs?:number
    accuracy?:number[],balanced_accuracy?:number[],peak_mae?:number[],median_mm?:number[],mean_translation_mm?:number[]
    cross_entropy?:number[],precision_at_1?:number[],guard_ok?:boolean
    foreground_iou?:number[],foreground_preserved?:boolean,corrected_pixels?:number,spoiled_pixels?:number,block60?:number[]
    baseline?:Record<string,number>,candidate?:Record<string,number>
    uncertainty?:string,win_unit?:string,count_unit?:string
  }
}

export interface MethodDesign {
  hypothesis:string
  units:string[]
  derivation?:string
  rival?:string
  falsifier?:string
}
export interface StudyTrial extends MethodDesign {
  parents?:string[]
  expected?:'better'|'worse'|'unchanged'
  role?:'specialist'|'confirmation'|'control'|'exploration'
  bundle?:{
    eligible:boolean,specialist?:string,baseline?:string,confirmation?:string,
    controls?:string[],reason?:string,id?:string,hypothesis?:string,limitation?:string,units?:string[]
  }
  id:string
  title:string
  formula:string
  forecast:string
  code:string
  modules?:Record<string,string>
  result:TrialReading
  analysis?:string
  next_step?:string
}

export interface ImplementationCheck {
  at:string
  signature:string
  entry:string
  assessment:string
  original_review:string
  original_summary:Partial<Record<Language,string>>
  verdict:'aligned'|'discrepancy'|'uncertain'
  note:Partial<Record<Language,string>>
}
export interface StudyResults {
  status?:string
  implementation_review?:ImplementationCheck
  reused_benchmark?:boolean
  design?:MethodDesign
  metric:string
  higher:boolean
  unit:string
  model:string
  train_count:number
  test_count:number
  trials:StudyTrial[]
  selected?:string
  rationale?:string
  forecast?:string
  final?:TrialReading
  review?:string
  sample_count?:number
}

export function testLabel() {
  return t('冻结后测试','Post-freeze test','Test après gel')
}
export function designNote(){
  return t('同组对照共享设计依据，不代表每个候选都实现了全部方法。',
    'Candidates and controls share design references. Individual programs may implement only some methods.',
    'Les candidats et les témoins partagent des références. Chaque programme peut ne mettre en œuvre que certaines méthodes.')
}
export function reuseNote(){
  return t('本轮先锁定候选再测试。此基准已在历史研究中使用，不能视为全新外部复验。',
    'The candidate is locked before testing. Earlier studies used this benchmark, so the comparison cannot establish external replication.',
    'Le candidat est fixé avant le test. Ce jeu a déjà servi dans d’autres études, ce qui exclut une nouvelle réplication externe.')
}

export function phaseLabel(stage?:string) {
  const labels:Record<string,string>={
    'Grounding':t('研究基础','Grounding','Fondements'),
    'Exploration':t('探索与假设','Exploration','Exploration'),
    'Method Router':t('方法选择','Method selection','Choix de méthode'),
    'Experiment':t('实验设计与执行','Experiments','Expériences'),
    'Evidence Hub':t('证据决策','Evidence decision','Décision scientifique')
  }
  return stage?labels[stage]??stage:''
}

export function trialTitle(trial:Pick<StudyTrial,'id'|'title'>) {
  const match=trial.title.match(/^\s*(D\d+)\s*[:.：·-]\s*(.+)$/s)
  return match?.[1]===trial.id?match[2]:trial.title
}

// Match a later audit only to its original fit measurement. A target result
// or a comparison with another control cannot supply intervals or fold gains.
export function fitAudit(trial:StudyTrial,decision?:HubDecision){
  const r=trial.result,a=decision?.audit
  if(!a||a.validity==='X'||decision?.trial!==trial.id||decision.hypothesis!==trial.hypothesis||
    r.scope==='target'||a.scope!==r.scope||a.baseline!==r.baseline||a.candidate!==r.candidate||
    (r.n!=null&&a.n!==r.n)||(r.n_groups!=null&&a.n_groups!==r.n_groups))return
  return a
}
export function fitReading(trial:StudyTrial,decision?:HubDecision):TrialReading{
  const r=trial.result,interval=fitAudit(trial,decision)?.interval
  if(r.interval||!interval||interval.length!==2||!interval.every(Number.isFinite)||interval[0]>interval[1])return r
  return {...r,interval}
}

// Registered runs return values in the original measurement unit. Unlike older
// classification records, percentages are already 0–100. Intervals are gains.
export function effect(result:TrialReading,higher:boolean){
  if(!Number.isFinite(result.candidate)||!Number.isFinite(result.baseline))return NaN
  return (higher?1:-1)*(result.candidate-result.baseline)
}
// Never round a small nonzero effect or endpoint to zero.
export function measurement(value:number) {
  return !Number.isFinite(value)?'—':value!==0&&Math.abs(value)<.001?String(Number(value.toPrecision(3))):String(Number(value.toFixed(4)))
}
export function signedMeasurement(value:number){
  return (value>0?'+':'')+measurement(value)
}
export function measured(value:number,unit:string){
  return Number.isFinite(value)?measurement(value)+(unit==='%'?'%':unit?' '+unit:''):'—'
}
export function gainUnit(unit:string) {
  return unit==='%'?t('个百分点','pp','points'):unit
}
export function outcomeLabels(reading:TrialReading){
  if(reading.details?.count_unit==='scene')return [t('改善场景','Improved scenes','Scènes améliorées'),t('退化场景','Worsened scenes','Scènes dégradées')]
  return reading.details?.win_unit==='classes'?
    [t('改善类别','Improved classes','Classes améliorées'),t('退化类别','Worsened classes','Classes dégradées')]:
    [t('改善','Improved','Améliorés'),t('退化','Worsened','Dégradés')]
}
export function readingScope(reading:TrialReading,n:number){
  const groups=reading.n_groups
  const training=reading.scope==='cross_fit'?[t('交叉拟合','Cross-fitting','Ajustement croisé'),reading.partitions?'× '+reading.partitions:''].join(' ').trim():
    reading.scope==='in_sample'?t('拟合内','In-sample','Sur entraînement'):''
  return [training,reading.details?.primary,'n = '+(reading.n??n).toLocaleString(locale()),
   groups!=null&&groups!==(reading.n??n)?groups.toLocaleString(locale())+' '+t('组','groups','groupes'):''].filter(Boolean).join(' · ')
}
export function change(value:number,unit:string){
  return Number.isFinite(value)?signedMeasurement(value)+(unit?' '+gainUnit(unit):''):'—'
}
export function bounds(row:TrialReading,unit:string){
  const limits=row.interval
  return limits&&limits.length===2&&limits.every(Number.isFinite)&&limits[0]<=limits[1]?
    '['+signedMeasurement(limits[0])+', '+signedMeasurement(limits[1])+'] '+gainUnit(unit):t('区间未估计','Interval not estimated','Intervalle non estimé')
}

export function resultNode(study:Study){
  const id=study.evaluations.findLast(e=>e.stage==='target')?.id
  return study.evidence?.find(e=>e.id===id&&(e.kind==='intervention'||e.kind==='performance'))?.id
}
export function trialFor(study:Study,selection?:string){
  const records=study.study_results
  const linked=decisionFor(study,selection)?.trial
  const direction=study.evidence?.find(e=>e.id===(linked||selection))?.direction_id??linked
  return records?.trials.find(d=>d.id===(direction||selection))??
    records?.trials.find(d=>d.id===records.selected)??records?.trials.at(-1)
}
