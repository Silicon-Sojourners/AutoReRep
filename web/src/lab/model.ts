import type {Audit,Knowledge,Run,Summary} from '../api'
import {t} from '../i18n'
import {labels as goals} from '../intake/client'
import type {Training} from './sandbox'
import type {FitSignals,Inquiry,Lesson,ProbeArm,UnitContribution} from './inquiry'
import type {TaskStudy} from './research'

export type OpenDataset='wine'|'breast_cancer'|'iris'|'digits'|'diabetes'|'digits_noise'|'digits_geometry'|'npz'
export interface LabConfig {
 available:boolean
 connected:boolean
 detail:string
 units:number
 datasets:Record<string,{title:string,task:string,description:string}>
}
export interface ProjectFacts {
 files:number,models:number,operators:string[],training:string[],checkpoint:string|null
}
export interface TorchProject extends ProjectFacts {
 omitted:number
 modules:{
  module:string,classes:{name:string,bases:string[],methods:string[]}[],functions:string[],
  imports:string[],constants:string[],instances:string[],calls:string[]
 }[]
}
export interface NativeTrace {
 calls:string[],loaders:string[],steps:number,backward:number,batches:number,learning_rates:number[],epochs:number
 fit_rows?:number|null,validation_rows?:number,best_epoch?:number,amp?:boolean,scheduler_steps?:number,scheduler?:string
 fit_input_rows?:number,validation_input_rows?:number,fit_coverage?:'complete'|'partial'|'unverified',forward_rows?:number
 interventions?:number,loss_calls?:number,workers?:number
 invoked?:string[],checkpoint_restores?:number,loss_target?:'input'|'project target'
}
export function nativeCoverage(trace:NativeTrace){
 const n=trace.fit_input_rows??trace.fit_rows??'—', v=trace.validation_input_rows??trace.validation_rows??'—'
 const observed=trace.fit_input_rows!=null&&trace.fit_rows!=null&&['complete','partial'].includes(trace.fit_coverage??'')
 const coverage=observed
  ? t('训练前向累计去重','Unique rows in training passes','Lignes distinctes en entraînement')+' '+trace.fit_rows+' / '+n
  : t('训练覆盖未核实','Training coverage unverified','Couverture non vérifiée')
 return [t('传入训练','Training input','Entrée entraînement')+' '+n,t('传入验证','Validation input','Entrée validation')+' '+v,coverage].join(' · ')
}
export interface LayerSignal {
 between_row_variation:number,zero_fraction:number,within_class_share?:number,last_axis_diff_to_energy?:number,penultimate_diff_to_energy?:number
}
export interface Projection {
 points:number[][],variance:number[],labels?:number[],layer:string
}
export interface Takeover {
 fit_signals?:FitSignals|{unavailable:string}
 native?:boolean,reconstruct_input?:boolean,native_trace?:NativeTrace,projection?:Projection,train_curve?:number[]
 model:string,entry:string,recipe:string,reason:string,source:string,optimizer:string,lr:number,
 batch_size:number,parameters:number,checkpoint:boolean,attempts:number,
 objective?:string,shuffle?:boolean,trainable?:number,probe_rows?:number,loss?:number,gradient_norm?:number,
 scheduler?:string|null,module?:string,review?:string
 layers:{name:string,type:string,shape:number[],parameters:number,mean?:number,std?:number,weights?:Record<string,number[]>,signal?:LayerSignal}[]
}
type ModuleNode={key:string,title:string,children:ModuleNode[],row?:number,selectable:boolean}
export function moduleTree(layers:Takeover['layers']){
 const roots:ModuleNode[]=[],index=new Map<string,ModuleNode>()
 layers.forEach((layer,row)=>{
  let key='',children=roots
  for(const title of layer.name.split('.')){
   key=key?key+'.'+title:title
   let node=index.get(key)
   if(!node){
    node={key,title,children:[],selectable:false}
    index.set(key,node)
    children.push(node)
   }
   if(key===layer.name){node.row=row;node.selectable=true}
   children=node.children
  }
 })
 return roots
}
export interface Plan {
 witness?:string
 sign?:'higher'|'lower'
 synthetic_check?:{shape:number[],example:number[],counterexample:number[],example_value?:number,counterexample_value?:number,issue?:string}
 from_probe?:ProbeArm
 candidate_arm?:ProbeArm
 observation_only?:boolean
 contributions?:UnitContribution[]
 site?:string,mode?:'activation'|'objective'|'gradient',principle?:string,invention?:string,source_use?:'analogy'|'operator',calibration_rows?:number,counterexample?:string,condition_on_input?:boolean,counterexample_expected?:number
 title:string,unit_id:string,method_id:string,unit_title:string,method_title:string,
 source:string,claim:string,alternative:string,prediction:string,math:string,
 adaptation:string,prerequisite:string,baseline:string,control:string,metric:string,
 reason:string,limit:string,margin:number,paper_id?:string,record_status?:string,
 relation?:string,anchor?:string,probe?:string,operator?:'>='|'<=',threshold?:number
}
export type ScoreKey='candidate'|'baseline'|'control'|'reference'
export type Top1=Record<'candidate'|'baseline'|'control',number>
export type Comparator=Exclude<ScoreKey,'candidate'>
export interface Observations {task:string,metric:string,arms:Record<ScoreKey,number[]>}
export type ArmMetrics=Partial<Record<ScoreKey,Record<string,number>>>
export interface LabAudit extends Pick<Audit,'validity'|'direction'|'level'|'summary'|'eligible'|'checks'> {
 goal_progress?:{metric:string,against:Comparator,estimate:number|null,target:number,unit:string,met:boolean|null,detail:string}|null
 by_arm?:ArmMetrics
 metrics?:ArmMetrics
 higher_is_better?:boolean
 guards?:{metric:string,max_drop:number,passed:boolean,delta:number,low:number,high:number}[]
 n_groups?:number
 top1?:Top1
 scores?:Record<ScoreKey,number>
 comparisons?:{against:Comparator,delta:number,low:number,high:number,raw_low?:number,raw_high?:number}[]
 family_size?:number
 bootstrap?:number
 reference?:string
 n?:number
 metric?:string
}
export interface Attempt {
 issue?:string,explanation?:string
 code:string,error?:string,review?:string,version:number,status?:string
 from_code?:Record<'candidate'|'baseline'|'control'|'scaling'|'probe',string>
}
export interface Trial {
 parents?:string[]
 task_study?:TaskStudy
 inquiry?:Inquiry
 lesson?:Lesson
 id:string
 state:string
 plan:Plan
 attempts:Attempt[]
 audit:LabAudit|null
 analysis:string
 files:string[]
 diagnostics:Record<string,number|TaskDiagnostics|undefined>&{probe?:number,prerequisite?:number,seconds?:number,gpu_peak_mb?:number,training?:TaskDiagnostics}
 pilot?:string
 alternative?:string
 next_question?:string
 from?:string
}
export type TaskDiagnostics=Partial<Record<'candidate'|'control',{parameters:number,loss_gradnorm:[number,number][]}>>
export interface Notebook {
 localization?:Record<string,TaskStudy['localization']>
 task_id?:string
 profile?:string
 metric?:string
 observations?:{layers:Record<string,number[]>,fit_loss_gradnorm:[number,number][],pilot:ArmMetrics,reference:string}
  kind?:string
 discovery?:{
   idea?:{diagnosis:string,alternative:string}
   fit?:{fit_split?:number[],facts?:string[]}
   selection?:{
    choice:'scale'|'proposed',weights:number[],
    holdback:Record<'original'|'scale'|'proposed'|'control',number>
    extra_se:number,failed_examples:number
   }
 }
 takeover?:Takeover
 training?:Record<string,Training>
 trials:Trial[]
 target:Trial|null
 selected:string|null
 analysis:string
 limits:string
 tools:{name:string,summary:string,round:number}[]
 initial_scale?:{hidden_mean_square:number,hidden_std:number,output_mean_square:number,output_std:number,output_within_row_variance:number,hidden_zero_fraction:number}
 runtime:string
 review_note?:string
}
export interface LabCard {
 sources?:string[],shape?:number[],epochs?:number
 materials?:string[],trainable?:boolean,representation?:string,device?:string,
 task:string,n_features:number,n_classes:number,splits:Record<string,number>,
 panels?:number,panel_sizes?:number[],duplicate_rows?:number,n_samples:number,metrics:string[],description:string
}
export function transferable(entry:Pick<Knowledge,'kind'|'relations'>){
 return entry.kind==='unit'&&entry.relations.some(edge=>edge.kind==='method'
   &&['applies','defines','diagnoses'].includes(edge.type)&&!!edge.evidence?.trim())
}
export function chooseTrial(run:Pick<Run,'lab'|'status'>,chosen?:string) {
 const lab=run.lab
 if(!lab)return undefined
 const index=[...lab.trials,...(lab.target?[lab.target]:[])]
 return index.find(e=>e.id===chosen)
   ??(run.status==='completed'?lab.target??index.find(e=>e.id===lab.selected):undefined)
   ??index.at(-1)
}
export function goalLabel(run:Pick<Summary,'brief'|'goal'|'dataset'>) {
 const kind=run.brief?.kind
 if(kind==='analyze'||kind==='intervene'||kind==='optimize')return goals[kind]
 return run.goal==='diagnosis'||run.dataset==='digits_geometry'
   ? t('仅诊断','Diagnosis','Diagnostic'):t('诊断与干预验证','Intervention','Intervention')
}
export function scoreName(role:string){
 const labels:Record<ScoreKey,string>={
  candidate:t('候选方法','Candidate','Candidat'),baseline:t('实验基线','Baseline','Base'),
  control:t('对照方法','Control','Témoin'),reference:t('内置参照','Reference','Référence')
 }
 return labels[role as ScoreKey]||role
}
export function measure(metric?:string) {
 const labels:Record<string,string>={
  top1:'Top-1',top5:'Top-5',map:'mAP',map_50:'AP₅₀',ap50:'AP₅₀',mAP:'mAP',ap_small:'APs',miou:'mIoU',
  coco_ap:'COCO AP',voc_ap:'VOC AP',retrieval_map:t('检索 mAP','Retrieval mAP','mAP de recherche'),
  point_error:t('点误差','Point error','Erreur de point'),pose_rms:t('位姿 RMS','Pose RMS','RMS de pose'),
  cross_entropy:t('交叉熵','Cross-entropy','Entropie croisée'),precision_at_1:'P@1',
  accuracy:t('准确率','Accuracy','Exactitude'),balanced_accuracy:t('平衡准确率','Balanced accuracy','Exactitude équilibrée'),
  macro_f1:'Macro F1',psnr:'PSNR',ssim:'SSIM',lpips:'LPIPS',roc_auc:'ROC AUC',rmse:'RMSE',
  recall_at_1:'Recall@1',recall_at_5:'Recall@5',r1:'Recall@1',r5:'Recall@5',r10:'Recall@10',
  ap:'AP',ap75:'AP₇₅',ar100:'AR@100',recall1:'R@1',recall5:'R@5',image_to_text_r1:'I→T R@1',text_to_image_r1:'T→I R@1',
  foreground_iou:t('前景 IoU','Foreground IoU','IoU de premier plan'),
  pixel_accuracy:t('像素准确率','Pixel accuracy','Exactitude pixel'),
  peak_mae:t('峰值 MAE','Peak MAE','MAE de pointe'),
  log_loss:t('对数损失','Log loss','Perte logarithmique'),brier:t('布里尔分数','Brier score','Score de Brier'),
  error_rate:t('错误率','Error rate','Taux d’erreur'),mse:t('均方误差','MSE','EQM'),
  mae:t('平均绝对误差','MAE','EAM'),neighbor_loss:t('邻域损失','Neighbor loss','Perte de voisinage'),
  distance_stress:t('距离失真','Distance stress','Distorsion des distances')
 }
 return metric?labels[metric]??metric:'—'
}
export function decimal(value:number|undefined|null) {
 if(value==null||!Number.isFinite(value))return '—'
 return value===0?'0':Math.abs(value)<.0001||Math.abs(value)>99999?value.toExponential(3):String(Number(value.toPrecision(5)))
}
export function signed(value:number){return (value>0?'+':'')+decimal(value)}
export function intervention(mode?:Plan['mode']){
 return mode?{
  activation:t('激活干预','Activation','Activation'),
  objective:t('目标函数','Objective','Objectif'),
  gradient:t('梯度干预','Gradient','Gradient')
 }[mode]:t('待设计','Pending design','À définir')
}
export function pairedLosses(raw:Observations,against:Comparator,sort:boolean) {
 const candidate=raw.arms.candidate,other=raw.arms[against]
 if(!candidate?.length||other?.length!==candidate.length)return
 const points=candidate.map((loss,index)=>({index,loss,other:other[index],delta:other[index]-loss}))
 if(points.some(p=>!Number.isFinite(p.delta)))return
 if(sort)points.sort((a,b)=>a.delta-b.delta)
 const better=points.filter(p=>p.delta>0).length
 const worse=points.filter(p=>p.delta<0).length
 const max=points.reduce((v,p)=>Math.max(v,Math.abs(p.delta)),0)
 return {points,better,worse,equal:points.length-better-worse,max}
}
export function intervalScale(rows:NonNullable<LabAudit['comparisons']>) {
 const span=Math.max(0,...rows.flatMap(r=>[Math.abs(r.low),Math.abs(r.high),Math.abs(r.delta)]))||1
 return (n:number)=>50+n/span*46+'%'
}
export function verdict(a?:LabAudit|null){
 if(!a)return t('待复算','Pending','En attente')
 if(a.validity==='X')return t('无效','Invalid','Invalide')
 if(a.validity==='U')return t('未决','Unresolved','Indéterminé')
 if(a.level==='D')return a.direction===1?t('结构支持','Structure supported','Structure étayée'):a.direction===-1?t('结构受限','Structure limited','Structure limitée'):t('描述性','Descriptive','Descriptif')
 if(a.direction===1)return t('支持','Supported','Soutien')
 if(a.direction===-1)return t('主张受限','Claim limited','Hypothèse limitée')
 return t('无定向结论','Inconclusive','Non concluant')
}
export function tone(a?:LabAudit|null) {
 if(!a)return 'pending'
 if(a.validity==='X')return 'negative'
 if(a.validity==='U')return 'uncertain'
 if(a.level==='D')return 'description'
 return a.direction===1?'positive':a.direction===-1?'negative':'uncertain'
}
export function grade(a:LabAudit) {
 if(a.validity==='X')return t('X · 结果无效','X · Invalid','X · Invalide')
 if(a.validity==='U')return t('U · 证据未决','U · Unresolved','U · Indéterminé')
 if(a.level==='A')return t('A · 独立留出验证','A · Holdout test','A · Validation indépendante')
 if(a.level==='F')return t('F · 功能诊断','F · Functional test','F · Test fonctionnel')
 if(a.level==='D')return t('D · 结构描述','D · Structural description','D · Description structurelle')
 return a.validity
}
