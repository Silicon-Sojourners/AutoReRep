import { t,locale } from './i18n'
import type { Audit, RunStatus, Run, Summary, Metric } from './api'

type RecentStudy=Pick<Summary,'title'|'question'|'lab_kind'|'research'|'profile'>
export function taskCaption(study:RecentStudy){
 const task=(study.title||study.question).split(' · ')[0]
 const scope=study.profile==='coco2017-val-320'?'COCO 320':
   study.profile&&study.profile!=='default'?study.profile:t('标准','Standard','Standard')
 return [task,study.research?.parent_id?t('分支','Branch','Branche'):'',scope].filter(Boolean).join(' · ')
}
export function recentHint(study:RecentStudy){
 return study.lab_kind==='taskbench'?[taskCaption(study),study.question].filter(Boolean).join(' — '):study.title||study.question
}

export const phase = [
  { id:'grounding', get name(){return t('问题建模','Grounding','Cadrage')}, steps:['ground','explore'] },
  { id:'routing', get name(){return t('方法路由','Method routing','Sélection')}, steps:['prerequisite','route','plan'] },
  { id:'experiment', get name(){return t('实验执行','Experiment','Expérience')}, steps:['execute'] },
  { id:'auditor', get name(){return t('独立审计','Independent audit','Audit indépendant')}, steps:['audit','decide'] },
  { id:'intervention', get name(){return t('干预验证','Intervention test','Test d’intervention')}, steps:['intervene'] }
]
export const states = {
 get queued(){return t('排队中','Queued','En attente')},
 get running(){return t('运行中','Running','En cours')},
 get paused(){return t('已暂停','Paused','En pause')},
 get failed(){return t('运行失败','Failed','Échec')},
 get completed(){return t('已完成','Complete','Terminé')}
}
export const strategies = {get auto(){return t('自动选择','Automatic','Automatique')},get subspace(){return t('低秩投影','Low rank','Rang faible')},get channel(){return t('通道筛选','Channels','Canaux')}}
export const datasets = {
 digits:'Digits',kmnist:'KMNIST',get npz(){return t('自有数据','NPZ','NPZ')},wine:'Wine',
 breast_cancer:'WDBC',iris:'Iris',diabetes:'Diabetes',
 get digits_noise(){return t('Digits 去噪','Digits denoising','Digits débruitage')},
 get digits_geometry(){return t('Digits 几何','Digits geometry','Digits géométrie')}
}
export const hypStates = {get active(){return t('待检验','Pending','En attente')}, get supported(){return t('获得支持','Supported','Confirmée')}, get rejected(){return t('已否定','Rejected','Rejetée')}, get limited(){return t('范围受限','Limited scope','Portée limitée')}, get abstained(){return t('暂不判断','Unresolved','Indéterminée')}}
export const dirStates = {get pending(){return t('待验证','Pending','En attente')}, get validated(){return t('验证通过','Validated','Validée')}, get delimited(){return t('范围受限','Limited scope','Portée limitée')}, get rejected(){return t('未通过','Not validated','Non validée')}}
export const expKinds = {get prerequisite(){return t('前提诊断','Prerequisites','Prérequis')},get hypothesis(){return t('假设检验','Hypothesis test','Test d’hypothèse')},get intervention(){return t('干预验证','Intervention test','Test d’intervention')}}
export const levels = {get D(){return t('描述性','Descriptive','Descriptif')},get F(){return t('条件性功能','Conditional function','Fonction conditionnelle')},get A(){return t('干预验证','Intervention test','Test d’intervention')}}

export function isLive(status:RunStatus) {
  return status === 'running' || status === 'queued'
}
export function judgment(audit?:Audit|null) {
  if (!audit) return t('待审计','Awaiting audit','En attente d’audit')
  if (audit.validity === 'X') return t('无效','Invalid','Non valide')
  if (audit.validity === 'U') return t('证据不足','Insufficient evidence','Preuves insuffisantes')
  if (audit.direction == null) return t('完成诊断','Diagnosed','Diagnostic terminé')
  return audit.direction === 1 ? t('支持','Support','Soutien') : audit.direction === -1 ? t('反向','Opposite','Inverse') : t('尚无定论','Inconclusive','Indéterminé')
}
export function evidence(run:Run) {
  return run.experiments.filter(exp => exp.kind !== 'prerequisite' && exp.audit)
}
export function pct(v:number) { return Math.round(v*100)+'%' }
export function metricText(m:Metric) {
  return m.value.toLocaleString(locale(), { maximumFractionDigits: 4 }) + m.unit
}
export function timestamp(iso:string,includeDate=false) {
  const t=new Date(iso)
  if (isNaN(t.valueOf())) return ''
  return t.toLocaleString(locale(),{ ...(includeDate?{month:'2-digit',day:'2-digit'}:{}), hour:'2-digit', minute:'2-digit', ...(includeDate?{}:{second:'2-digit'}),hour12:false })
}
export function elapsed(s:Summary,now=Date.now()) {
  const n = Math.max(0, Math.floor(((isLive(s.status)?now:Date.parse(s.finished_at||s.updated_at))-Date.parse(s.created_at))/1000))
  if (!Number.isFinite(n)) return '—'
  const second=t(' 秒',' s',' s')
  if (!n) return '< 1'+second
  if (n<60) return n+second
  return (n>=3600?Math.floor(n/3600)+t(' 小时 ',' h ',' h '):'') + Math.floor(n%3600/60)+t(' 分 ',' min ',' min ')+ n%60+second
}
export function paths(run:Pick<Run,'hypotheses'|'directions'|'experiments'|'validated'>){
  return run.hypotheses.map(h=>{
    const direction=run.directions.find(d=>d.hypothesis_id===h.id)
    const own=run.experiments.filter(e=>e.hypothesis_id===h.id)
    const source=direction?.source??h.evidence
    const diagnostic=own.find(e=>e.kind==='hypothesis'&&(!source||source===e.id))
    const test=own.find(e=>e.kind==='intervention'&&e.id===(direction?.evidence||direction?.protocol))
    const validated=direction?.status==='validated' && run.validated.includes(direction.id)
    return {h,direction,diagnostic,test,validated}
  })
}

export function methodLabel(run:Pick<Run,'routes'>,exp:Run['experiments'][number]){
  const id=exp.protocol.methods?.specialist
  const route=run.routes.find(r=>r.hypothesis_id===exp.hypothesis_id)
  return route?.candidates.find(c=>c.id===id)?.title ?? id
}

export function series(metrics:Metric[],accuracy:boolean){
  const suffix=accuracy?'准确率':'交叉熵'
  const rows=metrics.filter(m=>m.name.endsWith(suffix)&&Number.isFinite(m.value))
  const maximum=accuracy?100:Math.max(...rows.map(m=>m.value),0)
  return rows.map(m=>({
    label:m.name.slice(0,-suffix.length),
    value:accuracy?m.value.toFixed(2)+'%':m.value.toFixed(4),
    width:maximum?100*m.value/maximum:0
  }))
}
export function objectiveTitle(key?:import('./api').Objective){
 if(key==='explore')return t('广泛探索','Explore','Explorer')
 if(key==='compress')return t('压缩优先','Minimize rank','Rang minimal')
 return t('聚焦验证','Focused test','Test ciblé')
}
