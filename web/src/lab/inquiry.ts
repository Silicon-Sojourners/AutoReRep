import type {Run} from '../api'
import {t} from '../i18n'
import {decimal,signed,type Plan,type Takeover,type Trial} from './model'

type Reading=number|null
export interface ObservedLayer {
 name:string,shape:number[],effective_rank:Reading,rank_ceiling:Reading,top_share:Reading,
 gradient_rms:Reading,scale_derivative:Reading,zero_share:Reading
}
export interface FitSignals {
 scope:string,rows:number,target:'input'|'project',loss:Reading,gradient_norm:Reading,layers:ObservedLayer[]
 errors:{metric:'log_loss'|'mse',mean:Reading,median:Reading,p90:Reading,tail_share:Reading,
  error_rate?:Reading,confidence_gap?:Reading,bias?:Reading,target_mean?:Reading,input_mse?:Reading,output_input_rms?:Reading}
 dynamics:{epochs:number,steps:number,first:Reading,last:Reading,best:Reading,best_epoch:Reading,tail_slope:Reading}
}
export interface UnitContribution {
 unit_id:string,unit_title:string,method_id:string,method_title:string,role:string
}
export type ProbeArm='candidate'|'control'|'a_only'|'b_only'
export type ArmReadout={
 loss:number,benefit:number,relative_shift:Reading,output_rms:Reading,first_order_benefit:Reading,half_benefits:Reading[]
}
export type InquiryStep={
 no_probe?:boolean,initial_diagnosis?:string
 diagnosis:string,alternative:string,evidence:string[],falsifier:string,contributions:UnitContribution[]
 synthesis:string,control:string,prediction:string,site:string,expected:ProbeArm|'baseline'
 measurements?:{site:string,rows:number,baseline_loss:number,arms:Partial<Record<ProbeArm,ArmReadout>>,
   target?:'project'|'input',baseline_halves?:number[],separation?:Partial<Record<ProbeArm,number>>,replay_steps?:number,peak_mb?:number}|null
 verdict:'consistent'|'contradicted'|'mixed'|'unavailable'
 revision:string,action:'retain'|'revise'|'abandon',error?:string,probe_code?:string
}
export interface Hypothesis {
 id:string,claim:string,alternative:string,prediction:string,falsifier:string,site:string,parents:string[],evidence?:number[],
 status:'open'|'investigating'|'limited'|'supported'|'unresolved'|'exploratory'|'contradicted'
}
export interface Lesson {lesson:string,scope:string,source:string,trial:string}
export interface WorkspaceEntry {
 phase?:string,hypothesis?:string,tool:'math'|'observe'|'retrieve'|'probe'|'dynamics'|'patch',question:string,site?:string,code?:string,
 result?:Record<string,unknown>,error?:string
}
interface PatchDirection {
 loss:number,benefit:number,control_loss:number,control_benefit:number,advantage:number,shift_rms:number
}
export interface PatchResult {
 rows:number,changed_rows?:number,baseline_loss:number,contrast_loss:number,
 tests:{sites:string[],forward:PatchDirection,reverse:PatchDirection}[]
}
export function patchResult(w:WorkspaceEntry){
 const value=w.result
 if(w.tool!=='patch'||w.error||!value||!Array.isArray(value.tests)||!value.tests.length)return
 if(value.tests.some(test=>!test?.forward||!test?.reverse||!Array.isArray(test.sites)))return
 return value as unknown as PatchResult
}
export type TrainingMetric='gradient_cosine'|'gradient_relative'|'loss'|'gradient_norm'|'update_norm'|'update_cosine'|'update_relative'|'lr'
// Match by actual step. A missing reference never means an observed zero.
export function forkDelta(metric:TrainingMetric,value?:Reading,base?:Reading){
 if(value==null||base==null||!Number.isFinite(value)||!Number.isFinite(base))return null
 return metric==='loss'?base-value:value-base
}
export type Step={step:number}&Partial<Record<TrainingMetric,Reading>>
export type Fork={inference_benefit?:Reading,interaction_benefit?:Reading,learned_benefit?:Reading,without_operator_loss?:Reading,loss:Reading,benefit:Reading,update_norm:Reading,update_cosine:Reading,update_relative:Reading,
 activation_rms:Reading,output_rms:Reading,trajectory:Step[]}
export interface Dynamics {
 scope:string,site:string,rows:number,steps:number,warmup?:number,mode?:Plan['mode'],optimizer?:string,peak_mb?:number,
 arms:Partial<Record<ProbeArm|'baseline',Fork>>
}
export type Inquiry=InquiryStep&{
 observations?:string[],active_hypothesis?:string,history?:InquiryStep[],hypotheses?:Hypothesis[],workspace?:WorkspaceEntry[],memories?:Lesson[],dynamics?:Dynamics
 signal_profile?:{rows:number,centered_cross_moment:number,centered_signal_vs_error:number,meaning?:string}
}
export function citations(q:Inquiry,h:Hypothesis){
 return (h.evidence??[]).map((i,j)=>({
   index:i,value:q.observations?.[i]??(h.id===q.active_hypothesis?q.evidence?.[j]:undefined)
 }))
}
export function statusOf(s:Hypothesis['status']) {
 return {open:t('待检验','Open','Ouverte'),investigating:t('探究中','Investigating','En cours'),
 exploratory:t('初步符合','Preliminary match','Accord initial'),contradicted:t('预测被反驳','Contradicted','Contredite'),
 limited:t('干预受限','Intervention limited','Intervention limitée'),supported:t('干预诊断支持','Intervention supported in diagnosis','Intervention étayée au diagnostic'),
 unresolved:t('未决','Unresolved','Indécise')}[s]||s
}
export function hasWorkspace(tr?:Trial){
 const q=tr?.inquiry
 return !!(q?.hypotheses?.length||q?.workspace?.length||q?.memories?.length||tr?.lesson)
}
export function sourceOf(run:Pick<Run,'lab'>,trial?:Trial){
 return trial?.from?run.lab?.trials.find(t=>t.id===trial.from):trial
}
export function hasInquiry(run:Pick<Run,'lab'>) {
 return !!run.lab?.trials.some(tr=>tr.inquiry)
}
export function armLabel(key:ProbeArm|'baseline',q?:InquiryStep){
 if(key==='baseline')return t('原模型','Original','Modèle initial')
 if(key==='candidate'&&q&&!q.contributions?.length)return t('探查候选','Candidate','Candidat')
 if(key==='candidate'&&q?.contributions?.length===1)return t('主方法','Main method','Méthode principale')
 return {candidate:t('组合','Combined','Combinaison'),control:t('对照','Control','Témoin'),
  a_only:t('仅 A','A only','A seul'),b_only:t('仅 B','B only','B seul')}[key]||key
}
export function predictionLabel(q:InquiryStep) {
 if(q.no_probe)return t('未沿用探针','No probe retained','Sans reprise du sondage')
 if(!armReadings(q).length)return t('无实测结果','No measurements','Sans mesures')
 return {
  consistent:t('符合预测','As predicted','Conforme'),
  contradicted:t('与预测相悖','Contradicted','Contredite'),
  mixed:t('结果不一致','Mixed','Mitigé'),
  unavailable:t('无法判定','Not assessed','Indéterminé')
 }[q.verdict]||t('尚未测量','Not measured','Non mesuré')
}
export function actionLabel(q:InquiryStep){
 return {retain:t('保留','Keep','Conserver'),revise:t('修订','Revise','Réviser'),abandon:t('放弃','Drop','Écarter')}[q.action]
}
export function armReadings(q:InquiryStep) {
 const keys:ProbeArm[]=['candidate','control','a_only','b_only']
 return keys.flatMap(key=>{
   const arm=q.measurements?.arms?.[key]
   return arm&&Number.isFinite(arm.loss)&&Number.isFinite(arm.benefit)?
    [{...arm,key,name:armLabel(key,q),predicted:key===q.expected}]:[]
 })
}
export function inquiryFor(run:Pick<Run,'lab'>,trial:Trial) {
 const q=sourceOf(run,trial)?.inquiry
 const key=trial.plan.candidate_arm||'candidate'
 const candidate=q?.measurements?.arms?.[key]
 return {
   observation:q?.evidence?.join('\n\n')||'',cause:q?.diagnosis||t('未记录','Unavailable','Non renseigné'),
   rival:q?.alternative||trial.plan.alternative,synthesis:q?.synthesis||trial.plan.invention||trial.plan.math,
   control:q?.control||trial.plan.control,forecast:q?.prediction||trial.plan.prediction,
   measured:q?predictionLabel(q):t('无探查结果','No probe result','Aucun résultat'),
   readout:candidate&&Number.isFinite(candidate.benefit)?armLabel(key,q)+' Δ '+signed(candidate.benefit):'',
   summary:q?.revision||q?.error||''
 }
}
export function linksFor(run:Pick<Run,'lab'>,trial:Trial):UnitContribution[]{
 if(trial.task_study?.sources?.length)return trial.task_study.sources.map(s=>({
  unit_id:s.id,unit_title:s.title,method_id:s.method||'',method_title:s.method||'',role:s.role}))
 const sources=sourceOf(run,trial)?.inquiry?.contributions
 return sources?.length?sources:primarySource(trial.plan)
}
function primarySource(p:Plan):UnitContribution[]{
 return p.unit_id?[{unit_id:p.unit_id,unit_title:p.unit_title,method_id:p.method_id,method_title:p.method_title,role:p.source}]:[]
}
export function formalLinks(run:Pick<Run,'lab'>,trial:Trial){
 // Merely citing two units in the exploratory probe does not transfer those
 // operators into the registered design. Only the locked arm mapping does.
 const plan=trial.plan
 if(trial.task_study?.sources?.length)return linksFor(run,trial)
 if(plan.observation_only)return []
 if(!plan.from_probe)return plan.contributions?.length?plan.contributions:primarySource(plan)
 const items=linksFor(run,trial)
 return plan.candidate_arm==='a_only'?items.slice(0,1):plan.candidate_arm==='b_only'?items.slice(1,2):items
}
export function transferOf(q:InquiryStep,plan:Plan) {
 const from=q.measurements?.site||q.site
 const to=plan.site
 const key=plan.from_probe
 if(plan.observation_only)return {title:t('仅观察','Observation only','Observation seule'),
   statement:t('本轮仅记录模型现象，未注册干预。','No intervention registered.','Aucune intervention enregistrée.'),sites:''}
 if(q.no_probe&&!key)return {title:t('独立设计','Custom design','Conception libre'),
   statement:t('独立设计算式。拟合区探索与正式实验分别记录。','Custom formula. Fit exploration and the registered study are separate.','Formule libre. Exploration et essai enregistré sont consignés séparément.'),sites:to||''}
 const main=armLabel(plan.candidate_arm||'candidate',q)
 const title=key?t('沿用','Retained','Reprise')+' '+main:t('另拟草案','New draft','Nouveau projet')
 const statement=key?t('正式方法','Registered method','Méthode retenue')+' · '+main+'　'+t('唯一正式机制对照','Formal control','Témoin formel')+' · '+armLabel(key,q)
   :t('另拟草案，探查未验证正式算式。','New draft. The probe did not test the formal equation.','Nouveau projet. Le sondage n’a pas testé la formule finale.')
 const sites=from&&to&&from!==to?t('探查位置','Probe site','Sondage')+' '+from+' → '+t('正式位置','Formal site','Plan')+' '+to:
   from&&to?t('同一位置','Same site','Même couche')+' '+from:''
 return {title,statement,sites}
}
export function fitSignals(model?:Takeover) {
 const s=model?.fit_signals
 return s&&'layers' in s&&Array.isArray(s.layers)?s:undefined
}
export function signalFacts(model?:Takeover) {
 const s=fitSignals(model)
 if(!s)return []
 const ratios=s.layers.map(rankRatio).filter(v=>v!=null)
 return [
   {label:t('梯度范数','Grad. norm','Norme du grad.'),value:decimal(s.gradient_norm)},
   {label:t('最低秩比','Min. rank ratio','Rang relatif min.'),value:percent(ratios.length?Math.min(...ratios):null)},
   {label:t('尾部占比','Tail share','Part extrême'),value:percent(s.errors.tail_share)},
   {label:t('末轮损失','Final loss','Perte finale'),value:decimal(s.dynamics.last)}
 ].filter(f=>f.value!=='—')
}
export function percent(n?:number|null) {
 return n!=null&&Number.isFinite(n)?Number((100*n).toFixed(2))+'%':'—'
}
export function rankRatio(row:ObservedLayer) {
 if(!row.rank_ceiling||row.effective_rank==null||!Number.isFinite(row.effective_rank))return null
 return row.effective_rank/row.rank_ceiling
}
export function orderedSignals(layers:ObservedLayer[],by:'execution'|'rank'|'gradient'){
 const items=layers.map((r,index)=>({...r,ratio:rankRatio(r),index}))
 if(by==='rank')items.sort((a,b)=>(a.ratio??Infinity)-(b.ratio??Infinity))
 if(by==='gradient')items.sort((a,b)=>(b.gradient_rms??-1)-(a.gradient_rms??-1))
 return items
}
