import {locale,primaryText as say,t} from '../i18n'
import {measure} from '../lab/model'
import {decisionFor,validationLabel} from './hub'
import type {Study} from './model'
import {change,effect,fitAudit,measured,type StudyResults,type TrialReading} from './studyResults'

// Explain an existing decision. Never rank candidates by their observed gains.
// When the last operation was a matched control, show the trial it tested.
function focusFor(s:Study,r:StudyResults){
 if(r.selected)return r.trials.find(d=>d.id===r.selected)
 if(r.final)return
 const last=r.trials.at(-1),prior=r.trials.at(-2)
 if(last?.role==='control'&&prior&&prior.hypothesis===last.hypothesis&&
    decisionFor(s,prior.id)?.choice==='control')return prior
 return last
}

function constraint(reading:TrialReading,unit:string){
 const d=reading.details
 const guard=d?.guard_ok??d?.foreground_preserved
 if(typeof guard!=='boolean')return
 const metrics=[
   ['cross_entropy',d?.cross_entropy,''],
   ['peak_mae',d?.peak_mae,unit],
   ['foreground_iou',d?.foreground_iou,'%']
 ] as const
 const pairs=metrics.filter(([,values])=>values?.length===2&&values.every(Number.isFinite))
 const label=guard?say('未退化','No degradation','Sans dégradation'):say('出现退化','Degraded','Dégradation')
 if(pairs.length!==1)return label
 const [key,values,u]=pairs[0]
 return measure(key)+'  '+measured(values![0],u)+' → '+measured(values![1],u)+say('，',' · ',' · ')+label
}

// A classification score can be translated back into a count only when the
// recorded paired outcomes agree with the gain on exactly this test set.
function netCorrect(r:StudyResults,delta:number){
 const m=r.final
 if(!m||!['top1','accuracy'].includes(r.metric)||r.unit!=='%'||m.details?.win_unit==='classes'||m.details?.count_unit==='scene')return
 const n=m.n??r.test_count
 if(![n,m.wins,m.losses].every(v=>Number.isSafeInteger(v)&&v>=0)||!n||m.wins+m.losses>n)return
 const net=m.wins-m.losses
 if(Math.abs(delta*n/100-net)<1e-6)return net
}

function takeaway(r:StudyResults,folds:number[],delta:number,id:string){
 const label=measure(r.metric)
 const count=folds.length,positive=folds.filter(f=>f>0).length,negative=folds.filter(f=>f<0).length
 if(!Number.isFinite(delta))return say('本次研究的测量范围','Scope of the measurements','Portée des mesures')
 if(r.final&&delta<0&&positive===count&&count>1)return say(
   id+' 在各折均有改善，测试集表现却下降了',id+' improved in every fold but lost ground on the test set',id+' progresse sur tous les plis mais recule sur le test')
 const net=netCorrect(r,delta)
 if(net&&net>0&&id)return say(
   id+' 在测试集上比基线多判对了 '+net+' 个样本',
   id+' classified '+net+' more test samples correctly than the baseline',
   id+' a classé correctement '+net+' exemples de test de plus que la référence')
 if(r.final&&delta>0&&positive===count&&count>1)return say(
   id+' 的 '+label+' 在 '+count+' 折交叉拟合和测试集上均有改善',
   id+' improved '+label+' in all '+count+' folds and on the test set',
   id+' améliore '+label+' sur les '+count+' plis et sur le test')
 if(!r.final&&count>1&&delta>0){
   if(negative>0)return say(
    id+' 的 '+label+' 整体改善，但 '+count+' 折中有 '+negative+' 折退步',
    id+' improved '+label+' overall, with losses in '+negative+' of '+count+' folds',
    id+' améliore '+label+' au total, mais recule sur '+negative+' des '+count+' plis')
   const base=r.trials.find(d=>d.id===id)?.result.baseline
   if(positive===count&&!r.higher&&['mae','rmse','mse','log_loss'].includes(r.metric)&&base&&base>0&&delta<=base){
    const reduction=(delta/base).toLocaleString(locale(),{style:'percent',maximumSignificantDigits:3})
    return say(
     count+' 折交叉拟合中，'+id+' 将'+label+'降低了 '+reduction,
     id+' reduced '+label+' by '+reduction+' in '+count+'-fold cross-fitting',
     id+' réduit '+label+' de '+reduction+' en ajustement croisé à '+count+' plis')
   }
   if(positive===count)return say(
    id+' 的 '+label+' 在 '+count+' 折交叉拟合中均有改善',
    id+' improved '+label+' in all '+count+' training folds',
    id+' améliore '+label+' sur les '+count+' plis d’entraînement')
 }
 const scope=r.final?say('测试集','Test','Test'):say('训练侧','Training','Entraînement')
 const trend=delta>0?say('有所改善','improved','en progrès'):delta<0?say('出现退化','worsened','en recul'):say('与基线持平','unchanged','inchangé')
 return [scope,id,label,trend].filter(Boolean).join(' ')
}

function boundary(s:Study,r:StudyResults,reading:TrialReading){
 if(!r.final)return r.selected?say('候选已锁定，尚无测试集结果。','The candidate was frozen but has no test result.','Candidat figé, sans résultat de test.'):
  say('未锁定候选。观测仅来自训练集，泛化效果仍待检验。','No candidate was frozen. Training measurements alone cannot establish generalization.','Aucun choix définitif. La généralisation reste à vérifier.')
 const interval=reading.interval
 if(interval&&interval.length===2&&interval.every(Number.isFinite)&&interval[0]<=0&&interval[1]>=0)
  return say('配对区间包含零，尚不能确定改善方向。','The paired interval includes zero. The direction remains uncertain.','L’intervalle apparié inclut zéro. Le sens reste incertain.')
 if(s.hub?.status==='validated')return validationLabel(s)
 if(r.trials.find(d=>d.id===r.selected)?.role==='control')return say('入选的是对照方案。分数变化不能直接验证原假设。','The selected trial is a control. Its score alone cannot validate the original hypothesis.','Le candidat retenu est un témoin. Son score seul ne valide pas l’hypothèse initiale.')
 return say('这次测试比较了两种方案的表现，尚不能确定差异来自哪种机制。','The test compares performance. It does not isolate the mechanism behind the difference.','La comparaison mesure la performance sans isoler le mécanisme en cause.')
}

export function executiveBrief(s:Study){
 const r=s.study_results
 if(!r||s.retired||s.status!=='completed'||(!r.final&&!r.trials.length))return
 const focus=focusFor(s,r)
 const reading=r.final??focus?.result
 if(!reading)return
 const decision=decisionFor(s,focus?.id)
 const audit=focus&&fitAudit(focus,decision)
 const raw=audit?.fold_gains,expected=focus?.result.partitions
 const folds=focus?.result.scope==='cross_fit'&&decision?.validity!=='X'&&raw&&raw.every(Number.isFinite)&&
   (expected==null||raw.length===expected)?raw:[]
 const delta=effect(reading,r.higher)
 const id=focus?.id??''
 const target=r.final?decisionFor(s,s.evaluations?.findLast(e=>e.stage==='target')?.id):undefined
 const guard=constraint(reading,r.unit)
 const tradeoffs=r.final?[]:r.trials.filter(d=>d.id!==id&&effect(d.result,r.higher)>0&&
    (d.result.details?.guard_ok??d.result.details?.foreground_preserved)===false)
 const observed=reading.details
 let insight=''
 if(tradeoffs.length){
   const group=tradeoffs.length>3?say(tradeoffs.length+' 个其他方案',tradeoffs.length+' other trials',tradeoffs.length+' autres essais'):tradeoffs.map(d=>d.id).join(say('、',', ',', '))
   const larger=delta>0&&tradeoffs.every(({result:m})=>m.scope===reading.scope&&m.baseline===reading.baseline&&
     m.n===reading.n&&m.n_groups===reading.n_groups&&effect(m,r.higher)>delta)
   insight=larger?
     say(group+' 的主指标改善更大，但保护指标退化了。',group+' showed larger gains but worsened the protected metric.',group+' : gains supérieurs, mais dégradation de la mesure protégée.'):
     say(group+' 改善了主指标，但保护指标出现退化。',group+' improved the primary metric at the expense of the protected metric.',group+' : gain sur la mesure principale, mais dégradation de la mesure protégée.')
 }else if(observed?.corrected_pixels!=null&&observed.spoiled_pixels!=null){
   const a=observed.corrected_pixels,b=observed.spoiled_pixels
   insight=say('纠正了 '+a+' 个像素，同时新增了 '+b+' 个错分像素。',a+' pixels corrected, with '+b+' new pixel errors.',a+' pixels corrigés, '+b+' nouvelles erreurs.')
 }else if(r.final&&observed?.changed!=null){
   const n=observed.changed
   const {wins,losses}=reading
   insight=netCorrect(r,delta)!=null&&n>=wins+losses?
     say(n+' 项预测发生变化，'+wins+' 项由错转对，'+losses+' 项由对转错。',
      n+' predictions changed, with '+wins+' corrections and '+losses+' new errors.',
      n+' prédictions modifiées, dont '+wins+' corrections et '+losses+' nouvelles erreurs.'):
     say(n+' 项预测与基线不同。',n+' predictions differed from baseline.',n+' prédictions diffèrent de la référence.')
 }else if(focus&&Number.isFinite(delta)&&!r.final){
   const gain=change(delta,r.unit)
   insight=say('相对基线的改善量为 '+gain+'。','Gain against baseline: '+gain+'.','Gain par rapport à la référence : '+gain+'.')
 }
 return {
  focus,folds,target:r.final?delta:undefined,unit:r.unit,guard,insight,
  headline:takeaway(r,folds,delta,id),
  scope:boundary(s,r,reading),decision:target??(!r.final?decision:undefined),
  insightLabel:tradeoffs.length||observed?.corrected_pixels!=null?t('关键取舍','Trade-off','Compromis'):observed?.changed!=null?t('预测变化','Predictions','Prédictions'):t('结果解读','Interpretation','Interprétation')
 }
}
