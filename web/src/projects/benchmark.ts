import {t} from '../i18n'
import {decimal,measure,signed} from '../lab/model'
import {lowerIsBetter} from './model'
import type {MathReview,OperatorLaw} from './mathReview'

export interface BenchmarkSummary{
 outcome?:{baseline:number,candidate:number,seed?:number,development?:boolean,replication_mean?:number}
 status:'exploring'|'frozen'|'scored'|'failed'
 name:string
 metric:string
 test_count:number
}
export interface BenchmarkResult{
 n:number
 metric:string
 baseline:Record<string,number>
 candidate:Record<string,number>
 delta:number
 low:number
 high:number
 improved:number
 harmed:number
 p_value:number|null
 groups?:number
 device?:string
 per_class:{name:string,n:number,baseline_correct:number,candidate_correct:number}[]
 seconds:number
 peak_mb:number
}
interface ErrorProfile{
 correct:number,mistakes:number,fixed:number,harmed:number
 repair_rate:number|null,damage_rate:number|null,break_even_error:number|null
}
export interface RepairCohort {
 n:number,common_errors:number,stable_correct:number,shared_fixes:number,shared_harms:number,
 fix_rate:number|null,harm_rate:number|null,delta:number|null
}
export interface SeedReview{
 repair_cohorts?:Record<'opposed'|'other'|'all',RepairCohort>
 same_program:boolean
 rows:{seed:number,role:'development'|'replication',baseline:number,candidate:number,delta:number,low:number,high:number,improved:number,harmed:number,loss_delta:number|null,macro_f1_delta:number|null}[]
 replication:{n:number,mean:number,positive:number,minimum:number,low:number,high:number,all_supported:boolean,shared_fixes?:number,shared_harms?:number,conflicts?:number,intersection_p?:number|null}
}
export interface TrainingSeeds{
 rows:{seed:number,delta:number,improved:number,harmed:number,loss_delta:number|null,reverse:number|null,null:number|null}[]
 worst:number,mean:number,positive:number,shared_fixes:number,shared_harms:number
 conflicting?:number,beats_controls?:number
}
interface TrainingBaseline{
 seed:number,baseline:number,loss_before:number,margin_before:number
}
interface TrainingEffect{
 seed:number,delta:number,improved:number,harmed:number
}
interface ErrorPartition{
 both_wrong:number,full_only:number,fold_only:number,both_correct:number
}
export interface FullTraining{
 n:number,mean:number,shared_errors:number,shared_fixes:number,shared_harms:number
 checked:number,mismatch:number
 rows:(TrainingBaseline&TrainingEffect&{
  candidate:number,loss_after:number,loss_delta:number,margin_after:number,margin_delta:number
 })[]
}
export interface SupportContrast{
 rows:(TrainingEffect&{
  baseline:number,candidate:number,support_gap:number,checkpoint_gap:number
  baseline_errors?:ErrorPartition
 })[]
 mean:number,support_gap:number,checkpoint_gap:number
}
export interface TrainingProbe{
 id:string,site:string,title:string,hypothesis:string,full_training:FullTraining
}
export interface Benchmark extends BenchmarkSummary{
 seed_review?:SeedReview
 inquiry?:FitInquiry
 prospective?:{choice:string,trials:string[],forecasts:Record<string,GainForecast>,panel_forecasts?:Record<string,PanelForecast>}
 dependencies?:Record<string,{inputs:Record<string,string[]>,outside_return:string[]}|null>
 forecast_review?:{estimated:number,actual:number,error:number,inside:boolean}
 transfer?:{selected:string,training_delta:number,reweighted_delta:number,mix_effect:number,residual:number,actual_delta:number,reversed:boolean,tv:number,
  error_shift?:{fit:ErrorProfile,test:ErrorProfile,reweighted:number|null,remaining:number|null}}
 train_count:number
 validation_count:number
 seed:number
 classes?:string[]
 policy:string
 limitations:string[]
 design?:{hypothesis:string,cards:string[],derivation:string,rival:string,falsifier:string}
 candidate?:{title:string,description:string,entry:string,limitations?:string}
 result?:BenchmarkResult
 review?:string
}
export interface ErrorGeometry{
 n:number,groups:number,seeds:number[],representation:'fixed'|'fold'|'descriptive'
 common_errors:number,stable_correct:number,unstable:number,same_rival:number,runner_up_all:number,top_tie_any:number
 pairs:{
  truth:number,rival:number,errors:number,groups:number,folds:number,protected:number,
  aligned_folds?:number,opposed_folds?:number,comparable_folds?:number,median_cosine?:number|null
 }[]
 transport:({
  both_fix:number,opposed:number
 }&Record<'global'|'local',{resolved_all:number,shared_fixes:number,stable_at_risk:number,assessed_errors?:number,assessed_correct?:number}>)|null
}
export interface RepresentationProfile{
 full_training?:{n:number,rows:TrainingBaseline[],shared_errors:number,error_overlap?:{shared:ErrorPartition&{same_rival:number,unstable:number}}}
 accuracy:number,rank:number,between_ratio:number|null,neighbor_accuracy:number|null
 permutation_mean?:number|null,neighbor_separation?:number|null
 permutation_p:number|null,warnings:string[],site:string,n:number,effective_rank?:number
 layer_id?:number,width?:number,command_id?:number
 variance_shares_top8?:number[]
 confidence_bins?:{low:number,high:number,n:number,error:number|null}[]
 error_geometry?:ErrorGeometry
 error_structure?:Record<'conflict'|'agreement'|'distant'|'nearer',{errors:number,n:number,median_margin?:number|null}>
 boundaries?:{pairs:{
  pair:number[],errors:number,correct_axis_on_errors:number,wrong_axis_on_correct:number,
  correct_at_risk:number,axis_cosines:number[],ties:number,median_wrong_log_gap:number|null
 }[]}
}
export interface FitInquiry{
 math_review?:MathReview
 full_training?:boolean
 training_probes?:TrainingProbe[]
 panel_forecasts?:Record<string,PanelForecast>
 forecasts?:Record<string,GainForecast>
 retrieval_history?:Inspiration[]
 profile?:RepresentationProfile
 profiles?:RepresentationProfile[]
 frontier?:string[]
 trials:DiagnosticTrial[]
 selection?:{id:string,reason:string,tradeoff:string}
}
export interface GainForecast{
 point:number,low:number,high:number,raw:number,tried:number,groups:number,folds:number
 leave_one_fold_low:number,leave_one_fold_high:number,leave_one_group_low:number,leave_one_group_high:number
 mix_low:number,mix_high:number,confidence:'fragile'|'limited'|'consistent'
 generalization?:Generalization
}
export interface Generalization{
 previous_point:number,transported:number,reliability:number
 tail_n:number,tail_delta:number|null,core_delta:number|null,outward_delta:number|null,inward_delta:number|null
 stable_fixes:number,stable_harms:number,fixes:number,harms:number,correct:number,errors:number
 vulnerable_n:number,vulnerable_errors:number,vulnerable_delta:number|null,control_delta:number|null
 agreement_delta?:number|null,unstable_n?:number,scenarios?:number[]
}
export interface Inspiration{
 hypothesis:string
 coverage:{units:number,matched_units:number,methods:number,positive_methods:number,links:number,positive_links:number}
 inspirations:{key:string,method:string,source:string,terms:string[],role:string,status:string,premise:string}[]
 failure_cases_only:{boundary_only:string,method:string,contrast:string}[]
}
interface FormalRecord{
 steps:{id:string,scope:string,symbol:string,expression:string,uses:string[],lines:number[]}[]
 bindings:Record<string,string>,conditions:string[],proposed_contributions:string[],changed:string[],removed:string[],update:string
}
export interface ImplementationCheck{
 rule:'activity_rule'|'active_scale'
 assertion:[string,string,number]|[number,number]
 n:number,violations:number,verdict:'contradicted'|'observed'|'unobserved'
 examples?:{row:number,value:number,active:boolean}[]
 missing?:number,extra?:number,undefined?:number
}
export interface Implementation{
 findings:{kind:string,step:string,expression:string,detail:string,cards:string[]}[]
 checks:ImplementationCheck[]
 retest:null|{parent:string,checks:{rule:string,before:number,after:number|null,verdict:ImplementationCheck['verdict']|'changed_or_dropped',original_replay?:ImplementationCheck}[],prior_patterns:string[],remaining_patterns:string[]}
 advice?:string
}
interface Consistency{
 implementation?:Implementation
 observed:{nonzero_displacements:number,switches:number,baseline_rank_of_new_winner:Record<string,number>,rank_ties:number}
 rules:{rule:string,bound:number|number[],n:number,violations:number,verdict:'unobserved'|'observed'|'contradicted'}[]
}
export interface PredictionImpact{
 n:number
 changed_labels:number
 mean_tv:number
 max_probability_change:number
 near_identity:boolean
}
export interface DiagnosticRecord{
 conditional_masks?:{line:number,comparison:string,reference:string,expected:number,active:number,extra:number,missing:number}[]
 id:string
 source:string
 impact:PredictionImpact
}
interface OperatorArm{
 changed:number,improved:number,harmed:number,delta:number|null
}
export interface OperatorTrial{
 site:string,equation:string,assumptions:string,expectation:string,unit_links:Record<string,string>
 specificity:number
 prediction:{min_fixes:number,max_harms:number,min_specificity:number,shift_band?:[number,number],law?:OperatorLaw}
 checks:{fixes:boolean,harms:boolean,specificity:boolean}
 effect:{
  n:number,resolved:number,epsilon:number,direction_n:number,matched_changes:number
  displacement_ratio:number|null,score_ratio:number|null,cosine:number|null,relative_error:number|null
  predicted_score_ratio:number|null,first_crossing:number|null,harm_gap:number|null,harm_push:number|null
  predicted:OperatorArm,observed:OperatorArm,actual:OperatorArm,reverse:OperatorArm,null:OperatorArm
  dose_path?:(OperatorArm&{dose:number,ties:number})[]
  predicted_by_class?:{label:number,n:number,improved:number,harmed:number}[]
  comparisons?:Record<string,{
   same_code?:boolean,changed_decisions?:number,changed_probabilities?:number,max_probability_difference?:number
   retained_fixes:number,lost_fixes:number,new_fixes:number,
   retained_harms:number,recovered_harms:number,new_harms:number
  }>
  examples:{from:number,to:number,truth:number,predicted:number,gap:number|null,predicted_push:number|null,push:number|null}[]
  warnings:string[]
 }
}
export interface PanelForecast {
 point:number,raw:number,reliability:number,worst_seed:number,worst_fold:number
}
export interface DirectionCheck {
 mismatch:number,reversed:number,checked:number,reverse_wins:number,seeds:number
 shared_errors:number,shared_fixes:number,shared_harms:number,half_mean:number,reverse_mean:number
 observed?:number, active_disagreements?:number, independent_fit?:boolean, identical_expression?:boolean
 rows?:{seed:number,curve:Record<string,{fixes:number,harms:number,delta:number}>}[]
}
export interface DiagnosticTrial{
 training_probe?:string
 full_training?:FullTraining
 support_contrast?:SupportContrast
 direction_check?:DirectionCheck
 seed_evidence?:TrainingSeeds
 id:string,parent:string,hypothesis:string,title:string,diagnosis:string,prediction:string,rival:string
 metric:string,direction:'increase'|'decrease',threshold:number,observed:number|null,supported:boolean,site:string,layer_id?:number
 interpretation?:string,revision?:string,cards:string[]
 operator?:OperatorTrial
 formal?:FormalRecord
 consistency?:Consistency
 forecast?:GainForecast
 stats:{
  impact?:PredictionImpact
  baseline:number,candidate:number,delta:number,low:number,high:number,stress_low:number,stress_high:number
  loss_delta:number,improved:number,harmed:number,class_delta:number[],fold_delta:number[],warnings:string[],neighborhood_gap?:number|null
  classes?:number[],fold_ids?:number[],groups?:number,n?:number,stress_reversal?:boolean
  class_support?:number[],break_even_tv?:number|null,break_even_prior?:number[]|null
 }
}
// Full-support, leave-group-out and cross-fitted effects must refer to the same seeds.
export function trainingComparison(trial:DiagnosticTrial|TrainingProbe){
 const full=trial.full_training
 if(!full?.rows.length)return
 const seeds=new Set(full.rows.map(row=>row.seed))
 const sameSeeds=(rows:TrainingEffect[])=>rows.length===seeds.size&&
  new Set(rows.map(row=>row.seed)).size===seeds.size&&rows.every(row=>seeds.has(row.seed))
 const probe=!('stats' in trial)
 const cross=probe?undefined:trial.seed_evidence
 const folded=cross&&sameSeeds(cross.rows)?cross:!probe&&!cross&&full.rows.length===1?{
  mean:trial.stats.delta,rows:[{seed:full.rows[0].seed,...trial.stats}]
 }:undefined
 const contrast=folded&&!probe&&trial.support_contrast&&sameSeeds(trial.support_contrast.rows)?trial.support_contrast:undefined
 const avg=(key:'baseline'|'candidate')=>full.rows.reduce((sum,r)=>sum+r[key],0)/full.rows.length
 return {id:trial.id,title:trial.title,probe,full,contrast,folded,baseline:avg('baseline'),candidate:avg('candidate')}
}
export function directionRows(benchmark?:Benchmark, trial?:DiagnosticTrial){
 const inquiry=benchmark?.inquiry,snapshot=benchmark?.prospective
 const trials=trial?[trial]:inquiry?.trials??[]
 const forecasts=snapshot?snapshot.panel_forecasts:inquiry?.panel_forecasts
 return trials.flatMap(row=>{
  const check=row.direction_check, forecast=forecasts?.[row.id]
  return check||forecast?[{id:row.id,check,forecast,full:row.seed_evidence?.mean}]:[]
 })
}
// A development-fold estimate must not be paired with another candidate's test.
export function panelResult(benchmark?:Benchmark){
 const frozen=benchmark?.prospective,review=replications(benchmark)
 if(!frozen||!review||benchmark?.metric!=='accuracy'||!frozen.trials.includes(frozen.choice))return
 const estimate=frozen.panel_forecasts?.[frozen.choice]
 if(!estimate||!Number.isFinite(estimate.point))return
 const actual=review.replication.mean
 return {choice:frozen.choice,point:estimate.point,actual,error:Math.abs(actual-estimate.point),zero:Math.abs(actual)}
}
export function operatorLabel(op:OperatorTrial){
 const count=[op.checks.fixes,op.checks.harms,op.checks.specificity].filter(v=>v===true).length
 return count+'/3 '+t('折外预测达标','out-of-fold targets met','objectifs hors pli atteints')
}
export function predictionLabel(trial:DiagnosticTrial){
 if(trial.observed==null)return t('无法计算','Undefined','Non calculable')
 return trial.supported?t('达到单项阈值','Threshold met','Seuil atteint'):t('未达单项阈值','Threshold missed','Seuil non atteint')
}
export function diagnosticWarning(text:string){
 const exclusions=text.match(/^Local comparison excludes (\d+) zero-probability and (\d+) tied top-score rows\. Full counts use argmax\.$/)
 if(exclusions)return t(
  `局部外推排除了 ${exclusions[1]} 条含零概率和 ${exclusions[2]} 条最高分并列的样本。全量统计仍按最大概率类别计数。`,
  text,
  `La comparaison locale exclut ${exclusions[1]} lignes avec une probabilité nulle et ${exclusions[2]} avec un maximum ex æquo. Le bilan global utilise argmax.`
 )
 const messages:Record<string,[string,string]>={
  'Tied local dose forecasts use argmax on the same paired rows.':['分步外推遇到最高分并列时，按最大值索引计数。','En cas d’égalité, la prévision par pas utilise argmax.'],
  'No resolvable pair of nonzero directions.':['没有可比较的非零方向。','Aucune paire de directions non nulles comparable.'],
  'Undefined relative hidden displacements excluded.':['已排除无法计算的表征相对位移。','Les déplacements relatifs indéfinis sont exclus.'],
  'Candidate and reverse control have identical probabilities.':['候选和反向对照的概率完全相同。','Les probabilités du candidat et du contrôle inverse sont identiques.'],
  'Candidate and scrambled control have identical probabilities.':['候选和打乱对照的概率完全相同。','Les probabilités du candidat et du contrôle mélangé sont identiques.'],
  'The accuracy difference changes sign within the class prior bounds.':['改变类别占比可能使增益转为负值或使损失转为增益。','Le signe du gain peut changer selon les proportions de classes.'],
  'Accuracy decreased for at least one observed class.':['至少一类样本的准确率下降。','La précision diminue pour au moins une classe.'],
  'The accuracy difference changes sign across outer folds.':['部分折有提升，另一些折出现退化。','Le gain change de signe selon le pli.'],
  'Candidate log loss increased.':['候选方案的对数损失上升。','La perte logarithmique a augmenté.'],
  'Nearly unchanged predictions. Inspect the executed source before interpreting a null result as a test of the proposed operator.':['预测几乎未变。请核实实际代码是否实施了所述操作，再解读零增益。','Prédictions presque inchangées. Vérifiez que le code exécuté applique bien l’opération proposée avant d’interpréter un gain nul.'],
  'Few groups. The percentile interval may have poor coverage.':['组数较少，区间覆盖率可能不足。','Peu de groupes, couverture incertaine.'],
  'Only one observed class. Class prior stress cannot test a shift.':['只观察到一个类别，无法测试类别占比变化。','Une seule classe observée, variation des proportions non évaluable.'],
  'Fold and full-profile predictions differ. Paired gains use the fold reference.':['分折和整批的预测有差异，配对增益按同折原模型计算。','Les prédictions diffèrent. Le gain apparié utilise la référence de chaque pli.'],
 }
 const local=messages[text]
 return local?t(local[0],text,local[1]):text
}
export function trialMetric(key:string){
 const labels:Record<string,string>={
  delta:t('准确率增益','Accuracy gain','Gain d’exactitude'),
  stress_low:t('压力测试下界','Stress lower bound','Borne basse sous contrainte'),
  loss_delta:t('损失差值','Loss difference','Écart de perte'),
  worst_class:t('最差类别增益','Worst class gain','Gain minimal par classe'),
  worst_fold:t('最差折增益','Worst fold gain','Gain minimal par pli'),
  neighborhood_gap:t('近邻一致性增益差','Neighborhood gain gap','Écart de gain entre voisinages')
 }
 return labels[key]||key
}
export function trialValue(metric:string,value:number|null){
 if(value==null||!Number.isFinite(value))return '—'
 return metric==='loss_delta'?signed(value):fitGain(value)
}
export function fitInterval(low:number,high:number){
 return Number.isFinite(low)&&Number.isFinite(high)?'['+fitChange(low)+', '+fitChange(high)+']':'—'
}
export function trialProfile(inquiry:FitInquiry,trial?:DiagnosticTrial){
 if(!trial)return inquiry.profile
 const matches=(p:RepresentationProfile)=>trial.layer_id!=null?p.layer_id===trial.layer_id:p.site===trial.site
 return inquiry.profiles?.find(matches)??(inquiry.profile&&matches(inquiry.profile)?inquiry.profile:undefined)
}
export function fitAccuracy(value:number|null){
 return value!=null&&Number.isFinite(value)?pointsValue(value)+'%':'—'
}
export function fitChange(value:number){
 return Number.isFinite(value)?signed(pointsValue(value)):'—'
}
export function fitGain(value:number){
 return fitChange(value)+' '+t('个百分点','pp','points')
}
export function benchmarkLabel(status:BenchmarkSummary['status']){
 return {
  exploring:t('探索中 · 未测试','Exploring · untested','Exploration · non testé'),
  frozen:t('候选已冻结','Candidate frozen','Candidat figé'),
  scored:t('已完成评分','Scored','Scores calculés'),
  failed:t('测试失败','Test failed','Échec du test')
 }[status]
}
export function scoredResult(b?:Benchmark){
 const r=b?.result
 if(b?.status!=='scored'||!r||r.metric!==b.metric||r.n!==b.test_count||!Number.isInteger(r.n)||r.n<1)return
 if([r.baseline?.[r.metric],r.candidate?.[r.metric],r.delta].every(Number.isFinite))return r
}
// Do not promote a development score or a partially reported series to replication evidence.
export function replications(b?:Benchmark){
 const s=b?.seed_review,r=s?.replication
 if(!scoredResult(b)||!s?.same_program||!r||!r.n||!Array.isArray(s.rows))return
 const independent=s.rows.filter(v=>v.role==='replication')
 const development=s.rows.filter(v=>v.role==='development')
 if(!development.some(row=>row.seed===b?.seed)||independent.length!==r.n)return
 if(new Set(s.rows.map(v=>v.seed)).size!==s.rows.length||s.rows.length!==r.n+development.length)return
 if(![r.mean,r.minimum,r.low,r.high].every(Number.isFinite)||independent.some(v=>!Number.isFinite(v.delta)))return
 if(independent.filter(v=>v.delta>0).length!==r.positive)return
 if(r.all_supported!==(r.low>0&&independent.every(v=>Number.isFinite(v.low)&&v.low>0)))return
 return s
}
export function candidateComparison(b?:Benchmark){
 const q=b?.inquiry,s=b?.prospective
 if(!q||b?.metric!=='accuracy')return
 // Do not compare forecasts made at different stages of a search.
 const forecasts=s?s.forecasts:q.forecasts,choice=s?.choice??q.selection?.id
 const ids=s?s.trials:q.trials.map(t=>t.id)
 if(!forecasts||!choice||!ids.includes(choice)||ids.length!==Object.keys(forecasts).length)return
 const rows=ids.map(id=>({id,p:forecasts[id],risk:forecasts[id]?.generalization}))
 if(!rows.some(x=>x.risk)||rows.some(({p})=>!Number.isFinite(p?.point)||p.tried!==ids.length))return
 const best=Math.max(...rows.map(x=>x.p.point))
 const highest=rows.filter(x=>x.p.point===best).map(x=>x.id)
 return {choice,rows,best,highest,gap:best-forecasts[choice].point,reason:q.selection?.id===choice?q.selection:undefined}
}
// Keep small effects and interval endpoints visible on the percentage-point scale.
const pointsValue=(v:number)=>Math.abs(v)<.001
 ?Number(Math.abs(v)<.000001?(100*v).toPrecision(2):(100*v).toFixed(4))
 :Number((100*v).toFixed(2))
export function comparisonRows(r:BenchmarkResult){
 const points=t('个百分点','pp','points')
 const secondary=['balanced_accuracy','macro_f1','log_loss','brier','mae','mse','rmse','peak_mae','ssim','foreground_iou']
 return [...new Set([r.metric,...secondary])].flatMap(metric=>{
  const a=r.baseline[metric],b=r.candidate[metric]
  if(!Number.isFinite(a)||!Number.isFinite(b))return []
  const percent=metric==='accuracy'||metric==='balanced_accuracy'||metric==='macro_f1'
  const unit=metric==='psnr'?' dB':''
  const format=(value:number)=>percent?pointsValue(value)+'%':decimal(value)+unit
  const lower=lowerIsBetter(metric)
  const delta=metric===r.metric?r.delta:lower?a-b:b-a
  return [{metric,label:measure(metric)+(lower?' ↓':' ↑'),baseline:format(a),candidate:format(b),
   delta:percent?signed(pointsValue(delta))+' '+points:signed(delta)+unit}]
 })
}
export function pairedInterval(r:BenchmarkResult){
 if(!Number.isFinite(r.low)||!Number.isFinite(r.high))return ''
 const scale=r.metric==='accuracy'?100:1
 const suffix=scale===100?' '+t('个百分点','pp','points'):r.metric==='psnr'?' dB':''
 const display=(v:number)=>signed(scale===100?pointsValue(v):v)
 return '['+display(r.low)+', '+display(r.high)+']'+suffix
}
