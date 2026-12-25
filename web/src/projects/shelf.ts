import {isLive,states} from '../format'
import {t,locale} from '../i18n'
import {decimal,measure,signed} from '../lab/model'
import {verifiedDemo} from '../lab/views'
import {outcome,searchStudies,sidebarTitle,type StudyItem} from './catalog'
import {lowerIsBetter,statusText} from './model'
import {measured,signedMeasurement,testLabel} from './studyResults'

export interface ProjectResult {
  status:'supported'|'positive'|'negative'|'flat'|'unknown'
  basis:'replication'|'test'|'holdout'|'probe'|'none'
  metric?:string
  unit?:string
  delta?:number
  low?:number
  high?:number
  n_seeds?:number
  positive_seeds?:number
  baseline?:number
  candidate?:number
}

export type ShelfTab='positive'|'live'|'pinned'|'all'|'archived'
export type ShelfOrder='recent'|'oldest'|'name'|'dataset'
export interface ShelfLocation {
  tab:ShelfTab
  selected:string
  query:string
  source:string
  state:string
  basis:string
  result:string
  order:ShelfOrder
  top:number
}

const unknown:ProjectResult={status:'unknown',basis:'none'}
const finite=(n:unknown):n is number=>typeof n==='number'&&Number.isFinite(n)

// Never turn a favorable point estimate or fit-only result into a formal verdict.
// Older servers supply paired scores only. A missing replication cannot be
// replaced by the development result, even for display.
export function shelfResult(row:StudyItem):ProjectResult{
  if(row.retired||row.status!=='completed')return unknown
  const recorded=(row.item||row.legacy).project_result
  if(recorded)return recorded
  if(row.benchmark){
    const b=row.benchmark,pair=b.outcome
    if(!pair||!outcome(row))return unknown
    const {baseline,candidate}=pair
    const delta=pair.development?pair.replication_mean:
      lowerIsBetter(b.metric)?baseline-candidate:candidate-baseline
    if(!finite(delta))return unknown
    return {basis:pair.development?'replication':'test',status:delta>0?'positive':delta<0?'negative':'flat',
      metric:b.metric,delta,...(pair.development?{}:{baseline,candidate})}
  }
  if(row.performance?.target==='supported'||(row.item&&verifiedDemo(row.item)))return {status:'supported',basis:'holdout'}
  if(row.performance?.target==='untested'&&['promising','supported'].includes(row.performance.status))
    return {status:'positive',basis:'probe'}
  return unknown
}

export function basisLabel(basis:ProjectResult['basis']){
  return {
    replication:t('验证种子均值','Replication mean','Moyenne des réplications'),
    test:t('独立测试','Independent test','Test indépendant'),
    holdout:t('独立留出','Holdout','Réserve indépendante'),
    probe:t('仅诊断','Diagnostic only','Diagnostic seul'),
    none:t('未评测','Untested','Non testé')
  }[basis]
}

export type Signal=ProjectResult['status']|'probe'
export function signalText(status:Signal){
  return {
    supported:t('独立支持','Supported','Étayé'),
    positive:t('正向信号','Positive signal','Signal positif'),
    probe:t('诊断信号','Diagnostic signal','Signal diagnostique'),
    flat:t('持平','No change','Inchangé'),
    negative:t('回落','Decline','Baisse'),
    unknown:t('暂无判定','Unresolved','Indéterminé')
  }[status]
}

export function scoreText(r:ProjectResult){
  const percent=r.unit==null&&['accuracy','macro_f1','balanced_accuracy','miou','top1'].includes(r.metric??'')
  const unit=percent||r.unit==='%'?'pp':r.unit??(r.metric==='psnr'?'dB':'')
  const gain=(n:number)=>percent?signed(Math.abs(n)<.000001?n*100:Number((n*100).toFixed(4))):r.unit!=null?signedMeasurement(n):signed(n)
  const value=(n:number)=>percent?Number((100*n).toFixed(2))+'%':r.unit!=null?measured(n,r.unit):decimal(n)
  const interval=finite(r.low)&&finite(r.high)&&r.low<=r.high?'['+gain(r.low)+', '+gain(r.high)+']':''
  const seeds=r.basis==='replication'&&Number.isInteger(r.n_seeds)&&r.n_seeds!>0&&
    Number.isInteger(r.positive_seeds)&&r.positive_seeds!>=0&&r.positive_seeds!<=r.n_seeds!?
    r.positive_seeds+' / '+r.n_seeds:''
  const pair=finite(r.baseline)&&finite(r.candidate)?{a:value(r.baseline),b:value(r.candidate)}:undefined
  return {metric:r.metric?measure(r.metric):'',gain:finite(r.delta)?gain(r.delta):'',unit,interval,seeds,pair}
}

export function projectRow(item:StudyItem){
  const result=shelfResult(item)
  const positive=result.status==='positive'||result.status==='supported'
  const signal:Signal=positive&&result.basis==='probe'?'probe':result.status
  const {heading,condition}=sidebarTitle(item.title)
  const subtitle=condition||(!heading.includes(item.dataset)?item.dataset:'')
  const label=item.retired?statusText('retired'):item.status!=='completed'?states[item.status]:signalText(signal)
  return {item,id:item.id,heading,subtitle,result,signal,score:scoreText(result),
    label,basis:item.item?.registered&&['test','holdout'].includes(result.basis)?testLabel():basisLabel(result.basis),positive,live:!item.retired&&isLive(item.status)}
}

export type ProjectRow=ReturnType<typeof projectRow>

export function shelfTabs(rows:ProjectRow[],pins:Set<string>){
  const active=rows.filter(row=>!row.item.archived)
  return {
    positive:active.filter(row=>row.positive),
    live:active.filter(row=>row.live),
    pinned:active.filter(row=>pins.has(row.id)),
    all:active,
    archived:rows.filter(row=>row.item.archived)
  }
}
export function defaultTab(tabs:ReturnType<typeof shelfTabs>):ShelfTab{
  return tabs.positive.length?'positive':tabs.live.length?'live':!tabs.all.length&&tabs.archived.length?'archived':'all'
}

export function visibleProjects(rows:ProjectRow[],pins:Set<string>,options:ShelfLocation){
  const {source,tab,query,state,basis,result,order}=options
  const matches=new Set(searchStudies(rows.map(r=>r.item),query,state,tab==='archived',source))
  const collator=new Intl.Collator(locale(),{numeric:true,sensitivity:'base'})
  return rows.filter(r=>matches.has(r.item)&&(basis==='all'||basis===r.result.basis)
    &&(result==='all'||result===r.signal)).sort((a,b)=>{
    const pinned=Number(pins.has(b.id))-Number(pins.has(a.id))
    if(pinned)return pinned
    if(order==='name')return collator.compare(a.item.title,b.item.title)
    if(order==='dataset')return collator.compare(a.item.dataset,b.item.dataset)||collator.compare(a.item.title,b.item.title)
    return (Date.parse(b.item.updated_at)-Date.parse(a.item.updated_at))*(order==='oldest'?-1:1)
  })
}
