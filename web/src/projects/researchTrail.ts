import {get} from '../api'
import {locale,t} from '../i18n'

type Level='D'|'F'|'A'
export interface Access {
 mode:'registered'|'benchmark'|'panels'|'fit'
 requested?:Level|null
 ceiling:Level
 functional_left:number
 intervention_left:number
 target:'sealed'|'unavailable'|'reserved'
 gaps:string[]
}
interface Choice {
 action:string
 hypothesis?:string
 active?:string
 reason?:string
 choice?:string
 comparison?:string
}
type Paired={reference:number,candidate:number,gain:number}
type DevelopmentEstimate={
 environments?:number
 mean_gain?:number
 held_environment_mae?:number
 zero_mae?:number
 exploratory_gain?:number|null
 working_gain?:number|null
}
type Outlook={
 path:string, metric:string,reference:string,environment:string
 aggregation?:'pooled'|'provided'
 hypothesis?:string|null
 estimate:DevelopmentEstimate&Partial<Paired>&{
  rows?:number,groups?:number|null,singleton_groups?:number
  equal_group?:Paired,reverse?:Paired,ties?:{reference:boolean,candidate:boolean},changed_predictions?:number
  classes?:number,represented?:number
 }
}
type Projection={
 state:string,aligned_gain?:number,primary?:DevelopmentEstimate,alternate?:DevelopmentEstimate
 pooled?:{gain:{accuracy:number,macro_f1:number}}
 alternate_pooled?:{gain:{accuracy:number,macro_f1:number}}
}
type Readout='custom'|'accuracy'|'absolute_error'|'squared_error'|'cosine_distance'
export interface FitContrast {
 id:string
 hypothesis:string
 rival:string
 question:string
 left:string
 right:string
 margin:number
 unit:string
 primary_prediction:string
 rival_prediction:string
 second_context?:string
 second_primary_prediction?:string|null
 second_rival_prediction?:string|null
 readout?:Readout
 indirect?:string
 interface?:string
 group_folds?:number|null
 consequence:string
 justification:string
 status:string
 error?:string
 advisory?:{observation:string,expression:string,counterexample:string,remedy:string}|{unavailable:string}
 repair_of?:string
 correction?:string
 partial?:{difference:number,rows:number}
 result?:{
  readout?:Readout
  scope?:'fit'|'fit_implication'
  numerical_match?:string|null
  difference:number
  deletion_range:[number,number]
  groups:number
  observed:string
  consistent_with:string|null
  interpretation:string
  transfer?:{context:string,status:string,difference?:number,deletion_range?:number[],mirrored_arms?:boolean}
  different_rows?:number
  discrimination?:{status:string}
  development_projection?:Projection
  fingerprint?:{observed:string[],predictions:Record<string,string[]>,status:string,numerical_lead:string|null,separating_contexts:number[]}
  groups_higher?:number
  groups_lower?:number
  eligible?:number
  evaluated?:number
  joint_zeros?:number
 }
 decision?:Choice
}
type RankReading={rows:number,comparable_pairs:number,reversed:number,ties_created:number,spearman:number|null}
type Panel={current:RankReading,arms:{error?:string,reference?:RankReading,same_order?:boolean,equivalent_scores?:boolean}[]}
export interface ResearchStep {
 kernel:1|2
 status?:string
 stage?:string
 step:number
 steps:number
 capabilities?:Access
 next_question?:string
 benefit_forecast?:{metric:string,gain:number|null,reference:string,basis:string,risk:string,hypothesis?:string|null}
 outlooks?:Outlook[]
 operator_rivals?:{id:string,status:string,assumption?:string,disagreement?:string,error?:string,
   development?:Panel,fit_group_splits?:Panel[],arms?:string[]}
 literature?:{
  sources:{index:number,source:string,method:string,title:string,operation:string,assumption:string,challenge:string}[]
 }
 stress_tests?:{
  id:string,path:string,replay_of?:string,minimum?:number,violations?:number,tested?:number,
  hypothesis?:string,geometry_unavailable?:string
  operator_calls?:string[]
  restriction?:{observed:RankReading,restricted:RankReading,sensitivity:RankReading}
  status:'counterexample'|'no_violation_observed'|'unmeasured'|'uncalibrated_witness'|'uncalibrated_reading',
  repair_of?:string
  query_check?:{changed:string[],status:string,prediction_change_observed:boolean|null}
  natural_ranking?:{anchor:string,current:RankReading,comparator?:string,same_responsive_count?:RankReading}
  calibration?:{state:string,good_violations?:number,broken_violations?:number,reference_rows?:number,defect_rows?:number,literal_controls?:string[]}
  proxy_audit?:{n:number,risk:string[],rank_vs_radius:number|null,rank_vs_extreme:number|null,reference_agreement:number|null,global_response:number,stratum_response:number[],blind_strata:number[],responsive?:number,available?:number,
   completion?:{omitted:number,mean_fill_mse:number,linear_fill_mse:number}|null}
  premise?:string,scope?:string,failure?:string,error?:string
  score_geometry?:{classes:number,failed_dominant_inputs:number[],conditional_exclusions:number[]}
 }[]
 comparisons:FitContrast[]
 insights:{id:string,question:string,idea:string,limitation:string,next_test:string,sources:string[],counterexample?:string,measurement?:{metric?:string,baseline?:number,candidate?:number,guard_ok?:boolean,n_groups?:number}}[]
 changes:Choice[]
 nodes?:{kind:string,id:string,claim?:string,stage?:string,reviewed?:boolean,choice?:string,rationale?:string}[]
}

export async function researchStep(id:string,step:number,signal:AbortSignal){
 const view=await get<ResearchStep>('runs/'+encodeURIComponent(id)+'/research?step='+step,signal)
 if(view.kernel!==2||view.step!==step)throw Error(t('未返回选定步骤。','The selected step was not returned.','L’étape demandée n’a pas été renvoyée.'))
 return view
}

export const formatReadout=(n:number)=>n.toLocaleString(locale(),{maximumSignificantDigits:6})
export const gainText=(n?:number|null)=>n==null?'—':(n>0?'+':'')+formatReadout(n)
export function metricLabel(metric:string){
 const labels:Record<string,string>={
  accuracy:t('准确率','Accuracy','Exactitude'),macro_f1:'Macro F1',mae:'MAE',rmse:'RMSE',aurc:'AURC',auroc:'AUROC',
  custom:t('自定义统计量','Custom statistic','Statistique personnalisée'),
  cosine_distance:t('余弦距离（越小越好）','Cosine distance (lower is better)','Distance cosinus (à minimiser)'),
  absolute_error:t('绝对误差','Absolute error','Erreur absolue'),squared_error:t('平方误差','Squared error','Erreur quadratique')
 }
 return labels[metric.toLowerCase().replace('-','_')]??metric
}
export const limitLabel=(level:Level)=>({
 D:t('描述性','Descriptive','Descriptif'),
 F:t('功能检验','Functional test','Test fonctionnel'),
 A:t('干预验证','Intervention test','Test d’intervention'),
})[level]
// An unavailable target may belong to another study. Only a target receipt
// present at the selected step establishes that this project evaluated it.
export function closure(view:ResearchStep){
 const receipt=view.nodes?.findLast(n=>n.kind==='evaluation'&&n.stage==='target')
 const decision=view.nodes?.findLast(n=>n.kind==='decision')
 const completed=view.status==='completed'||view.stage==='complete'
 const rationale=decision?.choice==='close'?decision.rationale:undefined
 return {receipt,completed,rationale}
}

export function targetLabel(view:ResearchStep){
 const {receipt,completed}=closure(view)
 if(receipt)return t('已评测 · 不再复测','Scored · no retest','Évalué · sans nouvel essai')
 const status=view.capabilities?.target
 if(status==='sealed')return t('已锁定 · 不可再用','Locked · unavailable','Verrouillé · indisponible')
 if(status==='reserved')return completed?t('本轮未使用','Unused in this run','Non utilisé cette fois'):t('保留待测','Reserved','Réservé')
 return t('不可用','Unavailable','Indisponible')
}

export function fitLabel(key:string){
 const labels:Record<string,string>={
  higher:t('左侧更高','Left higher','Gauche supérieure'),
  lower:t('左侧更低','Left lower','Gauche inférieure'),
  equivalent:t('容差内等效','Within tolerance','Dans la tolérance'),
  identical:t('输出相同','Identical outputs','Sorties identiques'),
  constant:t('读数恒定','Constant readout','Mesure constante'),
  unstable:t('对分组敏感','Group sensitive','Sensible aux groupes'),
  planned:t('已登记','Registered','Enregistré'),
  running:t('测量中','Measuring','Mesure en cours'),
  measured:t('已测量','Measured','Mesuré'),
  error:t('测量失败','Measurement failed','Échec de mesure')
 }
 return labels[key]??key
}

export const indirectProbe=(q:Pick<FitContrast,'indirect'|'result'>)=>Boolean(q.indirect?.trim())||q.result?.scope==='fit_implication'
export function fitInterpretation(result:NonNullable<FitContrast['result']>,indirect?:string){
 if(indirectProbe({result,indirect}))return t('原识别缺口仍未解决，不能据此外推。','The original identification gap remains open. Do not extrapolate.','La lacune initiale d’identification persiste. Aucune extrapolation possible.')
 const sig=result.fingerprint
 if(sig){
  if(sig.status==='matched'&&sig.numerical_lead)
   return sig.numerical_lead+' · '+t('两种条件均符合预登记预测，尚不能推断目标收益。','Both readings match the registered pattern. Target gain remains unknown.','Les deux mesures concordent avec les prédictions. Le gain cible reste inconnu.')
  if(sig.status==='neither')return t('两组预测均未命中，需修订解释。','Neither pattern matched. Revisit both explanations.','Aucune prédiction ne concorde. Réexaminer les hypothèses.')
  return t('两种条件的读数不足以区分解释。','Both contexts together remain inconclusive.','Les mesures ne départagent pas les explications.')
 }
 if(result.transfer&&result.transfer.status!=='agreement_on_fit')return t('两个条件不足以共同选出解释，暂不外推。','The two contexts do not jointly select an explanation. Transfer is unresolved.','Les deux contextes ne permettent pas de retenir une explication commune.')
 if(!result.readout)return t('历史记录未区分读数来源，仅展示数值。','The readout source was not recorded. Values only.','La source de la mesure est inconnue. Valeurs seules.')
 if(result.readout==='custom'){
  const match=result.numerical_match?t('数值方向吻合','Numerical match','Concordance numérique')+' '+result.numerical_match+' · ':''
  return match+t('自定义读数仍需核对量纲和代码，不能据此判定假设。','Check the custom readout’s units and code before interpreting the prediction.','Vérifier les unités et le code de la mesure personnalisée avant d’interpréter la prédiction.')
 }
 const match=result.consistent_with?t('符合预测','Consistent with','Conforme à')+' '+result.consistent_with:t('未能选出解释','No explanation selected','Aucune explication retenue')
 return match+' · '+t('仅反映拟合敏感性，不能确认机制。','Fit sensitivity only. The mechanism remains open.','Sensibilité à l’entraînement uniquement. Mécanisme à vérifier.')
}

export function auditLabel(key:string){
 const labels:Record<string,string>={
  mechanism_only:t('区分机制，方向有条件','Mechanism only','Mécanisme uniquement'),
  proxy_only:t('仅代理读数','Proxy only','Indicateur indirect'),
  held_groups:t('开发集内留组','Held development groups','Groupes de développement réservés'),
  fit_only:t('未核实分组隔离','Split unverified','Séparation non vérifiée'),
  inactive:t('未区分两臂','Arms indistinguishable','Bras indiscernables'),
  fragile:t('受分组影响','Group sensitive','Sensible aux groupes'),
  neither:t('均未命中','Neither matched','Aucune concordance'),
  conditional:t('条件依赖','Context dependent','Dépend du contexte'),
  coverage:t('核查样本覆盖','Check coverage','Vérifier la couverture'),
  controls_passed:t('正反对照符合预期','Both controls behaved as expected','Les deux témoins réagissent comme prévu'),
  invalid_instrument:t('校准失败，暂不能解释','Calibration failed. Do not interpret.','Échec de calibration. Ne pas interpréter.'),
  uncalibrated:t('缺少校准对照','Missing controls','Témoins manquants'),
  uncalibrated_witness:t('未校准的异常','Uncalibrated discrepancy','Écart non calibré'),
  uncalibrated_reading:t('未校准的读数','Uncalibrated reading','Mesure non calibrée'),
  incomplete_controls:t('校准覆盖不一致','Unequal control coverage','Couverture inégale'),
  all_features_required:t('全部特征都有响应','Every feature matters','Réponse à toutes les variables'),
  dependency_observed:t('检测到批次或顺序依赖','Batch or order dependence detected','Dépendance au lot ou à l’ordre'),
  no_change_observed:t('本次未发现变化','No change observed','Aucun changement observé'),
  unmeasured:t('未测得','Unmeasured','Non mesuré'),
  agreement_on_fit:t('两个开发条件方向一致','Agreement in development','Accord sur les données de développement'),
  inconclusive:t('分组敏感或无法区分','Sensitive or inconclusive','Sensible ou indéterminé'),
  context_dependent:t('效果依赖条件','Context dependent','Effet dépendant du contexte'),
  reversal:t('变换条件后方向反转','Direction reversed','Inversion du sens'),
  neither_predicted:t('两个预测均不符','Neither prediction matched','Aucune prédiction concordante'),
  identical_contexts:t('两次输出完全相同','Identical outputs','Sorties identiques'),
  batch_dependence:t('受批次影响','Batch dependent','Dépend du lot'),
  blind_strata:t('部分区域无响应','Unresponsive strata','Strates sans réponse'),
  direction_reversal:t('方向反转','Direction reversal','Inversion de sens'),
  constant_ranking:t('无法排序','No ranking','Classement impossible')
 }
 return labels[key]??key
}

export function openQuestion(view:ResearchStep){
 const {completed,receipt}=closure(view)
 if(receipt)return receipt.reviewed
  ?t('已审阅目标集结果。对照实验的结论仍受原协议限制。','Target results reviewed. Comparisons remain subject to the original protocol.','Résultats du jeu cible examinés. Les comparaisons restent soumises au protocole initial.')
  :t('目标集评测已记录。请区分性能变化与机制验证。','Target evaluation recorded. Performance and mechanism validation are separate.','Évaluation enregistrée. Distinguer performance et validation du mécanisme.')
 if(completed)return t('本轮研究已结束。下方保留当时的预测、测量与选择。','This run has ended. The record below preserves the predictions, measurements and decisions.','Étude terminée. Le dossier conserve les prédictions, les mesures et les décisions.')
 const text=view.next_question??''
 // Earlier journals copied an interpretation into the next question before
 // recording the source of the two arms. Keep only the prospective response.
 const prior=view.comparisons.find(q=>(!q.result?.readout||q.result.readout==='custom')&&q.result?.interpretation&&text.startsWith(q.result.interpretation))
 return prior?prior.consequence:hostText(text)
}

// Localize host statements only. Preserve all investigator-authored observations.
export function hostText(text:string){
 switch(text){
  case 'No independent functional panels. Performance and fit observations remain descriptive.':
   return t('缺少独立功能检验分组。性能与拟合观测仅供描述。',text,'Aucun groupe indépendant pour le test fonctionnel. Les performances et observations restent descriptives.')
  case 'No writable site established.':
   return t('尚未确定可写入的模型位置。',text,'Aucun site modifiable identifié.')
  case 'No unused independent functional panel.':
   return t('没有剩余的独立功能检验分组。',text,'Aucun groupe indépendant restant pour le test fonctionnel.')
  case 'Original target unavailable for further selection or testing.':
   return t('原目标集无法用于后续选择或检验。',text,'Le jeu cible initial est indisponible pour toute nouvelle sélection ou évaluation.')
  case 'Locate the observed site and the independent sample unit.':
   return t('确定观测位置和独立样本单位。',text,'Identifier le site observé et l’unité d’échantillonnage indépendante.')
  case 'Which explanations predict different outcomes at the observed site?':
   return t('哪些解释会在该位置给出不同预测？',text,'Quelles explications prédisent des résultats différents à cet endroit ?')
  case "Which observation or matched control could change this branch's conclusion?":
   return t('什么观测或匹配对照能改变当前分支的判断？',text,'Quelle observation ou quel témoin apparié pourrait modifier cette conclusion ?')
  case 'Report the frozen outcome and remaining alternatives. Do not optimize on the target.':
   return t('汇报已锁定的结果与其他可能解释。目标集不再用于优化。',text,'Présenter les résultats figés et les autres explications. Ne plus optimiser sur le jeu cible.')
  case 'Repair the measurement or change the comparison. A failed probe is not a refutation.':
   return t('修复测量或更换对照。探测失败不能反驳假设。',text,'Corriger la mesure ou changer la comparaison. Un échec ne réfute pas l’hypothèse.')
  case 'Fit comparison only. Recheck the method and controls locally.':
   return t('仅为拟合对照。迁移前须重测方法前提和对照。',text,'Comparaison sur ajustement uniquement. Revérifier la méthode et les témoins localement.')
  case 'Fit sensitivity only. No independent mechanism claim.':
   return t('仅反映拟合集敏感性，机制仍需独立检验。',text,'Sensibilité limitée à l’entraînement. Le mécanisme reste à vérifier indépendamment.')
  default:return text
 }
}
