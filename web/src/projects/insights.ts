import {t} from '../i18n'
import {fitChange,replications,scoredResult,type Benchmark,type DiagnosticTrial,type GainForecast} from './benchmark'

export type InsightKind='counterexample'|'revision'|'control'|'movement'|'cost'|'implementation'
interface Finding{kind:InsightKind,id:string,from?:string,title:string,observation:string}

// Keep an exact zero distinct from small, signed estimates on the percentage-point scale.
export function change(v:number|null){
 if(v==null||!Number.isFinite(v))return '—'
 return fitChange(v)
}
export function direction(point:number,actual:number){
 if(point===0&&actual===0)return t('预测与实测均为零','Both gains zero','Deux gains nuls')
 if(point===0)return t('未预测到变化','Change missed','Variation non prévue')
 if(actual===0)return t('实测净变化为零','No net change','Variation nette nulle')
 return Math.sign(point)===Math.sign(actual)
  ?t('方向命中','Direction matched','Sens prévu confirmé')
  :t('方向反转','Direction reversed','Sens inversé')
}

function contradiction(trial:DiagnosticTrial):Finding|undefined{
 const rule=trial.consistency?.rules?.find(r=>r.verdict==='contradicted'&&r.violations>0)
 if(!rule)return
 const {bound,n,violations}=rule
 const base={id:trial.id,kind:'counterexample' as const,title:t('反例','Counterexample','Contre-exemple')}
 if(rule.rule==='original_rank(new_winner) <= bound'&&typeof bound==='number')
  return {...base,observation:t(
   `${n} 次改判中有 ${violations} 次选中了原排名前 ${bound} 之外的类别。`,
   `In ${violations} of ${n} switches, the new winner ranked outside the original top ${bound}.`,
   `Dans ${violations} des ${n} changements, la classe retenue était hors du top ${bound} initial.`
  )}
 if(rule.rule==='nonzero_steps in [lo,hi]'&&Array.isArray(bound)){
  const band=bound.join('–')
  return {...base,observation:t(
   `记录到 ${n} 个非零位移请求，超出预计范围 ${band}。`,
   `The operator requested ${n} nonzero shifts, outside the expected range of ${band}.`,
   `L’opérateur a demandé ${n} déplacements non nuls, hors de la plage prévue de ${band}.`
  )}
 }
}

function revision(trial:DiagnosticTrial):Finding|undefined{
 const comparison=trial.operator?.effect.comparisons?.[trial.parent]
 if(!trial.parent||!comparison)return
 const {new_fixes:f,lost_fixes:l,recovered_harms:r,new_harms:h}=comparison
 if(![f,l,r,h].every(Number.isFinite))return
 return {id:trial.id,from:trial.parent,kind:'revision',title:t('修订','Revision','Révision'),observation:f+l+r+h===0
  ?t('纠正和误伤的样本均未改变。','The same cases were fixed or harmed.','Les mêmes cas ont été corrigés ou dégradés.')
  :t(
   `新增 ${f} 例纠正，失去 ${l} 例原有纠正。挽回 ${r} 例误伤，新增 ${h} 例误伤。`,
   `${f} new corrections and ${l} lost. ${r} previous mistakes undone and ${h} new ones introduced.`,
   `${f} nouvelles corrections et ${l} perdues. ${r} erreurs annulées et ${h} introduites.`
  )}
}
function contrast(trial:DiagnosticTrial):Finding|undefined{
 const op=trial.operator?.effect
 if(!op)return
 const {id}=trial,actual=op.actual.delta,control=op.null.delta
 if(actual==null||control==null)return
 const {nonzero_displacements:m,switches}=trial.consistency?.observed??{}
 if(m&&switches===0)return {id,kind:'movement',title:t('位移请求','Requested shifts','Déplacements demandés'),observation:t(
  `有 ${m} 个非零位移请求，预测类别均未改变。`,
  `${m} nonzero shifts were requested. No predicted class changed.`,
  `${m} déplacements non nuls ont été demandés. Aucune classe prédite n’a changé.`
 )}
 return {id,kind:'control',title:t('乱序对照','Shuffled control','Contrôle mélangé'),observation:t(
  `干预 ${change(actual)} 个百分点，打乱通道后 ${change(control)} 个百分点。`,
  `Intervention ${change(actual)} pp, shuffled channels ${change(control)} pp.`,
  `Intervention ${change(actual)} points, canaux mélangés ${change(control)} points.`
 )}
}

function movement(id:string,forecast:GainForecast):Finding|undefined{
 const g=forecast.generalization
 if(!g||g.inward_delta==null||g.outward_delta==null)return
 const {raw}=forecast,inside=g.inward_delta,outside=g.outward_delta
 if(![raw,inside,outside].every(Number.isFinite)||!(raw*inside<0||raw*outside<0))return
 const a=change(raw),b=change(inside),c=change(outside)
 return {kind:'movement',id,title:t('局部反转','Local reversal','Inversion locale'),observation:t(
  `原始增益 ${a}，靠近邻点后 ${b}，远离后 ${c} 个百分点。`,
  `Original gain ${a} pp, ${b} pp toward the nearest neighbor, ${c} pp away.`,
  `Gain initial ${a} points, ${b} vers le voisin le plus proche et ${c} en s’en éloignant.`
 )}
}
// Prioritize falsified assertions and documented revisions without inventing links between branches.
function implementation(trial:DiagnosticTrial):Finding|undefined{
 const code=trial.consistency?.implementation
 if(!code)return
 const id=trial.id,kind='implementation'
 const failed=code.checks.find(c=>c.verdict==='contradicted'&&c.violations>0)
 if(failed)return {id,kind,title:t('执行偏差','Execution mismatch','Écart d’exécution'),observation:t(
  `实测 ${failed.n} 行中，${failed.violations} 行与声明不符。`,
  `${failed.violations} of ${failed.n} measured rows violate the assertion.`,
  `${failed.violations} lignes sur ${failed.n} contredisent l’assertion.`
 )}
 const replay=code.retest?.checks.find(c=>c.verdict==='observed'&&c.before>0&&c.after===0)
 if(replay)return {id,kind,from:code.retest!.parent,title:t('原规则复测','Rechecked rule','Règle revérifiée'),observation:t(
  `原断言有 ${replay.before} 行偏差，复测中未再观察到。`,
  `The previous ${replay.before} mismatches were not observed on retest.`,
  `Les ${replay.before} écarts précédents ne sont plus observés.`
 )}
 const finding=code.findings[0]
 if(finding)return {id,kind,title:t('实现疑点','Code inspection','Inspection du code'),observation:findingsLabel(finding.kind)+' · '+finding.step}
}
export function findingsLabel(kind:string){
 if(kind==='selector_identity')return t('选择表达式恒等于某一分支','Selector reduces to a single branch','Sélecteur réduit à une branche')
 if(kind==='self_difference')return t('两项相减可能恒为零','Difference may always be zero','Différence potentiellement toujours nulle')
 if(kind==='unconnected')return t('计算步骤未连接到输出','Step has no path to the output','Étape non reliée à la sortie')
 return kind.replaceAll('_',' ')
}
function highlights(trials:DiagnosticTrial[],trial:DiagnosticTrial,forecast:GainForecast){
 const ranked=[trial,...trials.filter(item=>item.id!==trial.id).reverse()]
 const identifiers=new Set(trials.map(item=>item.id))
 const counter=ranked.map(contradiction).find(Boolean)
 const pair=ranked.filter(item=>identifiers.has(item.parent)).map(revision).find(Boolean)
 const candidates=[ranked.map(implementation).find(Boolean),counter,pair,movement(trial.id,forecast),contrast(trial)]
 const rows=candidates.filter((row):row is Finding=>!!row).slice(0,2)
 if(!rows.length){
  const {improved:f,harmed:h}=trial.stats
  if([f,h].every(Number.isFinite))rows.push({kind:'cost',id:trial.id,title:t('纠错代价','Trade-off','Compromis'),observation:t(
   `纠正 ${f} 个原错，同时使 ${h} 个原本正确的样本出错。`,
   `${f} errors fixed at a cost of ${h} previously correct predictions.`,
   `${f} erreurs corrigées au prix de ${h} prédictions initialement correctes.`
  )})
 }
 return rows
}

export function reviewedForecast(b?:Benchmark){
 const snapshot=b?.prospective,r=scoredResult(b),review=b?.forecast_review
 if(!r||!snapshot||!review||r.metric!=='accuracy')return
 const p=snapshot.forecasts?.[snapshot.choice]
 if(!p||![p.point,review.estimated,review.actual,review.error].every(Number.isFinite))return
 if(Math.abs(review.estimated-p.point)>1e-8||Math.abs(review.actual-r.delta)>1e-8||Math.abs(review.error-review.actual+review.estimated)>1e-8)return
 return review
}

export function researchInsights(b?:Benchmark){
 const trials=b?.inquiry?.trials
 if(!b||b.metric!=='accuracy'||!trials?.length||b.status==='failed')return
 const choice=b.prospective?.choice??b.inquiry?.selection?.id
 const trial=choice?trials.find(item=>item.id===choice):trials.at(-1)
 if(!trial)return
 const forecast:GainForecast|undefined=b.prospective?b.prospective.forecasts?.[trial.id]:b.inquiry?.forecasts?.[trial.id]??trial.forecast
 if(!forecast||!Number.isFinite(forecast.point))return
 const result=scoredResult(b),review=reviewedForecast(b)
 if(b.status==='scored'&&!review)return
 return {trial,forecast,result,review,seeds:replications(b),seed:b.seed,status:b.status,train:b.train_count,validation:b.validation_count,test:b.test_count,
  title:review?direction(forecast.point,review.actual):t('训练侧预测','Training-only forecast','Prévision sur entraînement'),
  highlights:highlights(trials,trial,forecast)}
}
export type Insights=NonNullable<ReturnType<typeof researchInsights>>
