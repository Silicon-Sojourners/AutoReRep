import {t} from '../i18n'
import {decimal} from '../lab/model'
import {gain,score,stage,type Comparison,type Evaluation} from './model'

export function interval(metric:string,row:Comparison){
 const scale=metric==='accuracy'||metric==='miou'?100:1
 return '['+decimal(row.low*scale)+', '+decimal(row.high*scale)+']'
}
export function finiteComparison(r:Comparison){
 return [r.delta,r.low,r.high].every(Number.isFinite)&&r.low<=r.high
}
// Scope this label strictly to the original-model comparison. The four-arm
// verdict, mechanism checks and target validation remain host decisions.
export function interventionReading(e:Evaluation){
 const base=e.comparisons?.find(r=>r.against==='baseline')
 if(!base||!finiteComparison(base)||![e.scores?.baseline,e.scores?.candidate].every(Number.isFinite))return
 const verified=e.reviewed&&e.verdict!=='invalid'
 const positive=verified&&base.low>0&&base.delta>0
 const label=!verified?t('待复核','Review needed','À vérifier')
  :positive?t('优于原模型','Beats original','Surpasse l’original')
  :base.high<0?t('低于原模型','Below original','Sous l’original')
  :base.delta>0?t('正向趋势','Positive trend','Tendance positive')
  :t('区间含零','Includes zero','Inclut zéro')
 const metric=e.metric==='accuracy'?'Top-1':e.metric==='miou'?'mIoU':e.metric.toUpperCase()
 const effect=gain(e.metric,base.delta)
 return {
  status:stage(e)+' · '+label,positive,metric,effect,
  short:['accuracy','miou'].includes(e.metric)?effect.split(' ')[0]+' pp':effect,
  interval:interval(e.metric,base),
  baseline:score(e.metric,e.scores.baseline),candidate:score(e.metric,e.scores.candidate)
 }
}
