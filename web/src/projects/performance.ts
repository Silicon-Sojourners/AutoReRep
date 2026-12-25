import {t} from '../i18n'
import {decimal,signed} from '../lab/model'
import type {Evidence,Study} from './model'

export interface PanelPerformance {
 status:'supported'|'promising'|'negative'|'uncertain'
 metric:string
 effect:number
 low:number
 high:number
 minimum:number
}
export interface Performance {
 status:PanelPerformance['status']|'mixed'|'unavailable'
 panels:string[]
 target:'untested'|'supported'|'tested'
}
export interface DesignReview {
 status:'repair'|'precision'|'ready'
 issues:string[]
 action:string
}
// Older workspace APIs expose the persisted probe readings but omit the
// summary field. Inventory the host's labels without recalculating a verdict.
export function recordedPerformance(study:Study):Performance|undefined{
 if(study.performance)return study.performance
 const rows=study.evidence?.filter(e=>e.kind==='hypothesis'&&e.performance)
 if(!rows?.length)return
 const panels=rows.filter(e=>e.performance?.status==='supported').map(e=>e.id)
 const negative=rows.some(e=>e.performance?.status==='negative')
 return {
  panels,
  status:panels.length?(negative?'mixed':'supported'):negative?'negative':rows.some(e=>e.performance?.status==='promising')?'promising':'uncertain',
  target:study.validated?.length?'supported':study.project.holdout_used||study.evaluations?.some(e=>e.stage==='target')?'tested':'untested'
 }
}
export function signalLabel(status:Performance['status']){
 const words={
  supported:t('性能获支持','Performance supported','Gain étayé'),
  promising:t('正向趋势','Positive trend','Tendance positive'),
  mixed:t('结果分化','Mixed results','Résultats partagés'),
  negative:t('性能下降','Performance decline','Baisse de performance'),
  uncertain:t('增益待复测','Retest gain','Gain à réévaluer'),
  unavailable:t('待测量','Awaiting data','À mesurer')
 }
 return words[status]
}
export function targetLabel(target:Performance['target']){
 if(target==='supported')return t('干预已验证','Intervention validated','Intervention validée')
 if(target==='tested')return t('已测，未获支持','Tested without support','Testée sans confirmation')
 return t('尚未测试','Not tested','Non testée')
}
export function checkLabel(key:string){
 const names:Record<string,string>={
  specialist:t('主方法','Specialist','Spécialiste'),
  confirmation:t('独立复核','Confirmation','Confirmation'),
  baseline:t('竞争方法','Rival','Concurrente'),
  increment:t('额外增益','Increment','Gain supplémentaire')
 }
 const control=/^control_(\d+)_(upper|lower)$/.exec(key)
 return control?t('对照','Control','Témoin')+' '+control[1]+' · '+(control[2]==='upper'?t('上界','Upper','Borne sup.'):t('下界','Lower','Borne inf.')):names[key]||key
}
// Raw probe scores are signed for maximization. Restore losses only for arm
// values. The recorded difference and its interval already favor improvement.
export function panelReading(evidence:Evidence){
 const s=evidence.performance
 if(evidence.kind!=='hypothesis'||!s||![s.effect,s.low,s.high,s.minimum].every(Number.isFinite))return
 const metric=s.metric.replace(/^neg_/,'')
 const label=metric==='measured'?t('观测分数','Readout','Mesure'):metric==='log_loss'?'NLL':metric==='miou'?'mIoU':metric.toUpperCase()
 const loss=s.metric.startsWith('neg_')
 const percent=metric==='accuracy'||metric==='miou'
 const unit=percent?' '+t('个百分点','pp','points'):metric==='psnr'?' dB':metric==='log_loss'?' nats':''
 const factor=percent?100:1
 const display=(n:unknown)=>typeof n==='number'&&Number.isFinite(n)?decimal(n*factor*(loss?-1:1))+(percent?'%':''):''
 return {
  label:label+(loss?' ↓':' ↑'),status:signalLabel(s.status),unit,
  gainLabel:loss?t(label+' 降幅',label+' reduction','Baisse de '+label):t(label+' 增益',label+' gain','Gain de '+label),
  effect:signed(s.effect*factor),interval:'['+decimal(s.low*factor)+', '+decimal(s.high*factor)+']',
  minimum:decimal(s.minimum*factor),
  method:display(evidence.means?.specialist),rival:display(evidence.means?.baseline)
 }
}
