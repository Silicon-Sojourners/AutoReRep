import {get,request,type Run,type Summary} from '../api'
import {t,ui} from '../i18n'
import type {LabConfig,OpenDataset,ProjectFacts} from '../lab/model'
import type {ResearchMode} from '../lab/research'
import {confirmation,type ProtocolEdit,type SourceProtocol} from '../projects/protocol'

export interface Resources {
  location:'local'|'ssh'
  host:string
  cpus:number
  memory_mb:number
  gpu:boolean
  gpu_memory_mb:number
  timeout:number
  epochs?:number
  torch:boolean
}
export interface Capacity {
  cpus:number
  memory_mb:number
  gpus:{name:string,memory_mb:number}[]
  torch:boolean
  numeric?:boolean
  available:boolean
  detail:string
}
export type Material='data'|'model'|'code'|'paper'|'manifest'|'population'
export type Uploads=Partial<Record<Material,File>>
export type Input={dataset:OpenDataset,seed?:number,files:Uploads}
export interface Direction {
  id:string
  kind:'optimize'|'intervene'|'analyze'
  title:string
  objective:string
  scope:string
  success:string
}
export interface Draft {
  source_protocol?:SourceProtocol
  autonomous_lab?:boolean
  metric?:StudyMetric
  id:string
  dataset:OpenDataset
  seed?:number|null
  task:string
  summary:string
  materials:{kind:Material,name:string,summary:string}[]
  directions:Direction[]
  messages:{role:'user'|'assistant',content:string}[]
  model_compatible?:boolean
  facts?:{features:number,classes:number,shape:number[][],code_shape?:number[][],project?:ProjectFacts}
  run_id:string|null
}
export type Saved={id:string,title:string,updated_at:string}
export interface Execution {
  research_mode:ResearchMode
  title:string
  rounds:number
  max_minutes:number|null
  resources:Resources
  cloud_confirmed:boolean
  use_model:boolean
  use_code:boolean
  use_project:boolean
  native_entry:string
  training_target?: "input"|"paired"
}
export type StudyMetric='accuracy'|'mae'|'mse'|'psnr'|'miou'
export function registeredMetric(d:Draft):StudyMetric|undefined{
  const protocol=d.source_protocol
  const value=protocol?.constraints?.metric?.toLowerCase()
  if(protocol?.status==='confirmed'&&value&&['accuracy','mae','mse','psnr','miou'].includes(value))return value as StudyMetric
}
export function unresolvedSettings(d:Draft,goal:Direction,metric?:StudyMetric){
  if(d.dataset!=='npz'||goal.kind==='analyze')return []
  const p=d.source_protocol
  const settings=p?.status==='confirmed'?p.constraints:undefined
  const reference=p?.inputs?.split_origin==='provided'&&p.inputs.reference_interface&&
    !!p.inputs.rows?.target&&!p.inputs.rows.pilot
  const primary=registeredMetric(d)
  return [
    p?.status!=='confirmed'?t('实验协议','Protocol','Protocole'):'',
    p?.inputs?.split_origin!=='provided'?t('原始划分','Source split','Partition initiale'):'',
    reference&&settings?.test_batch_size==null?t('测试批大小','Test batch size','Taille des lots de test'):'',
    (settings?.seed??d.seed)==null?t('随机种子','Seed','Graine'):'',
    settings?.seed!=null&&d.seed!=null&&d.seed!==settings.seed?t('种子冲突','Conflicting seeds','Graines en conflit'):'',
    settings?.metric&&(!primary||metric&&metric!==primary)?t('原评测指标','Original metric','Indicateur initial'):
      !primary?t('主指标','Primary metric','Indicateur principal'):''
  ].filter(Boolean)
}
export function explorationOnly(d:Draft){
  return d.dataset==='npz'&&d.source_protocol?.inputs?.split_origin==='generated'&&d.materials.some(m=>m.kind==='code')
}
export function autonomousRequest(d:Draft,id:string,p:Execution,metric?:StudyMetric){
  const goal=d.directions.find(item=>item.id===id)
  if(!goal||d.run_id)throw Error(t('请重新选择目标。','Select an objective.','Choisissez un objectif.'))
  if(goal.kind==='analyze')metric=undefined
  else metric=registeredMetric(d)??metric
  return {direction:id,title:p.title.trim()||goal.title.slice(0,160),autonomous_lab:true,locale:ui.primary,
   ...(explorationOnly(d)?{exploration_only:true}:{}),
   rounds:p.rounds,max_minutes:p.max_minutes,resources:normalize({...p.resources,location:'local',torch:true,epochs:undefined}),
   ...(metric?{metric}:{})}
}

export function setup(summary?:Summary):Input {
  if(summary?.lab_kind==='autonomous')return {dataset:'npz',files:{}}
  return {dataset:summary&&summary.dataset!=='kmnist'?summary.dataset:'npz',seed:summary?.seed,files:{}}
}
export function execution(summary?:Summary):Execution {
  return {title:'',research_mode:summary?.research_mode??'autonomous',rounds:summary?.rounds??6,max_minutes:summary?.max_minutes??null,cloud_confirmed:false,
    use_model:false,use_code:false,use_project:false,native_entry:'',resources:{location:'local',host:'',cpus:2,memory_mb:4096,gpu:false,
      gpu_memory_mb:2048,torch:false,timeout:120}}
}
export function materialsReady(input:Input,config:LabConfig|undefined,autonomous:boolean){
  const {dataset,seed,files}=input
  if(!config?.datasets[dataset]||seed!=null&&!inRange(seed,0,4294967292))return false
  return dataset!=='npz'||!!files.data&&(!autonomous||!files.population||!!files.manifest)
}
export function materialRequest(input:Input,autonomous=true){
  const form=new FormData()
  form.set('dataset',input.dataset)
  if(input.seed!=null)form.set('seed',String(input.seed))
  form.set('autonomous_lab',String(autonomous))
  for(const k of ['data','model','code','paper','manifest','population'] as const){
    const file=input.files[k]
    if(k==='paper'&&!autonomous)continue
    if((k==='manifest'||k==='population')&&(!autonomous||input.dataset!=='npz'))continue
    if(file && (k!=='data'||input.dataset==='npz'))form.set(k,file)
  }
  return form
}
// Both autonomous launchers share the local project runner. The numerical
// and SSH runner below has its own limits and a different resource contract.
export function localBounds(cap?:Capacity){
  return {
    cpus:Math.min(32,cap?.cpus||32),
    memory:Math.min(65536,cap?.memory_mb||65536),
    gpu:cap?.gpus?.[0]
  }
}
export function limits(cap:Capacity|undefined,r:Resources){
  const local=r.location==='local'
  return {
    cpus:local&&cap?.cpus?Math.min(64,cap.cpus):64,
    memory:local&&cap?.memory_mb?Math.min(262144,cap.memory_mb):262144,
    minMemory:r.torch?1536:512,
    gpu:local?(cap?.gpus?.[0]?.memory_mb??0):262144,
  }
}
export function inRange(value:unknown,min:number,max:number):value is number{
  return typeof value==='number'&&Number.isInteger(value)&&value>=min&&value<=max
}
export function resourceIssue(r:Resources,cap?:Capacity,example=false) {
  const max=limits(cap,r)
  if(r.location==='local'&&cap?.available&&!r.torch&&cap.numeric===false)
    return t('本机缺少数值实验镜像。请先准备镜像，或使用远程服务器。','The numerical image is missing. Install it or select a remote server.','L’image de calcul numérique est absente. Installez-la ou sélectionnez un serveur distant.')
  if(r.location==='ssh'&&!/^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$/.test(r.host.trim()))
    return t('请填写本机 SSH 配置中的主机别名。','Enter a host alias from your local SSH config.','Saisissez un alias de votre configuration SSH locale.')
  if(r.torch&&(!example||r.epochs!=null)&&!inRange(r.epochs,1,500))
    return t('请核对原工程并填写训练轮次。','Check the source and enter the training epochs.','Vérifiez et saisissez le nombre d’époques d’origine.')
  if(!inRange(r.cpus,1,max.cpus)||!inRange(r.memory_mb,max.minMemory,max.memory)||!inRange(r.timeout,15,1800)||
    (r.gpu&&(!r.torch||!inRange(r.gpu_memory_mb,512,max.gpu))))
    return t('请检查资源上限和单次运行时限。','Check the compute and time limits.','Vérifiez les ressources et la durée maximale.')
  return ''
}
export function normalize({epochs,...r}:Resources):Resources{
  return {...r,host:r.location==='ssh'?r.host.trim():'',gpu:r.torch&&r.gpu,
    ...(r.torch&&epochs!=null?{epochs}:{}),gpu_memory_mb:r.torch&&r.gpu?r.gpu_memory_mb:2048}
}
export function compatible(d:Draft,analysis:boolean){
  if(!d.model_compatible||!d.materials.some(m=>m.kind==='model'))return false
  if(!d.facts)return true
  const {features,classes,shape}=d.facts
  if(analysis)return shape[0]?.[1]>=2
  return shape.at(-1)?.[1]===(classes||(d.task==='restoration'?features:1))
}
export function dimensions(shape?:number[][]){
  return shape?.length?[shape[0][0],...shape.map(row=>row[1])].join(' → '):''
}
export function initialization(d:Draft,goal:Direction,p:Execution){
  const analysis=goal.kind==='analyze'
  const use_project=!!(p.use_project&&!analysis&&p.resources.torch&&p.resources.location==='local'&&d.facts?.project)
  const use_code=!!(!use_project&&!analysis&&p.resources.torch&&d.facts?.code_shape?.length&&p.use_code)
  const use_model=!use_project&&!use_code&&(analysis||p.resources.torch)&&p.use_model&&compatible(d,analysis)
  return {use_code,use_model,use_project}
}
export function missingModel(d:Draft,goal:Direction,p:Execution){
  if(d.dataset!=='npz'||goal.kind==='analyze'||!p.resources.torch)return ''
  const init=initialization(d,goal,p)
  if(init.use_project||init.use_model||init.use_code)return ''
  return t('请指定训练用的原工程、权重或代码结构。','Choose a project, checkpoint or architecture from the uploaded code.','Choisissez un projet, des poids ou une architecture du code fourni.')
}
export function researchSpace(d:Draft,goal:Direction,p:Execution){
  const {use_model,use_code,use_project}=initialization(d,goal,p)
  const facts=d.facts
  if(use_project)return {label:t('原生训练','Native training','Entraînement natif'),shape:'PyTorch',
    detail:[p.native_entry.trim()||t('由 Agent 定位入口','Agent selects the entry point','Entrée choisie par l’agent'),facts?.project?.checkpoint].filter(Boolean).join(' · ')}
  const analysis=goal.kind==='analyze'
  if(analysis||!p.resources.torch){
    const width=use_model?facts?.shape[0]?.[1]:facts?.features
    const name=use_model?(facts?.shape.length===1?t('首层线性输出','Linear output','Sortie linéaire'):t('首层 ReLU 激活','First ReLU activations','Activations ReLU de la première couche')):
      t('输入特征','Input features','Variables d’entrée')
    return {label:analysis?t('观察空间','Observation space','Espace observé'):t('实验输入','Experiment input','Entrée'),
      shape:width?width+' D':'',detail:name}
  }
  const missing=missingModel(d,goal,p)
  if(missing)return {label:t('训练网络','Training network','Réseau entraîné'),shape:'',detail:missing}
  const output=facts&&(facts.classes||(d.task==='restoration'?facts.features:1))
  const network=use_code?facts?.code_shape:use_model?facts?.shape:
    facts&&output?[[facts.features,64],[64,output]]:undefined
  const source=use_model?t('导入权重','Imported weights','Poids importés'):use_code?t('代码结构 · 新初值','Parsed layers · fresh weights','Structure extraite · nouveaux poids'):
    t('示例结构 · 新初值','Example · fresh weights','Exemple · nouveaux poids')
  const layer=network?.length===1?t('线性层','Linear','Linéaire'):'ReLU'
  return {label:t('训练网络','Training network','Réseau entraîné'),shape:dimensions(network),detail:layer+' · '+source}
}
export function observationIssue(d:Draft,p:Execution){
  if(!d.facts||d.facts.features>=2||(p.use_model&&compatible(d,true)))return ''
  return t('原始输入只有一维。请选择兼容的隐藏层，或提供至少二维的数据。','Choose a compatible hidden layer or provide at least two input features.','Sélectionnez une couche cachée compatible ou fournissez au moins deux variables.')
}
export function launchRequest(d:Draft,direction:string,p:Execution) {
  const selected=d.directions.find(v=>v.id===direction)
  if(!selected||d.run_id)throw Error(t('请重新选择目标。','Choose the goal again.','Choisissez à nouveau l’objectif.'))
  const init=initialization(d,selected,p)
  if(p.use_project&&!init.use_project)throw Error(t('请在本机启用工程训练。','Enable local project training.','Activez l’entraînement local du projet.'))
  const missing=missingModel(d,selected,p)
  if(missing)throw Error(missing)
  if(init.use_project&&d.task==='restoration'&&!p.training_target)throw Error(t('请核对训练目标。','Check the original training target.','Vérifiez la cible initiale.'))
  if(init.use_project&&p.native_entry.trim().length>600)throw Error(t('请缩短入口提示。','Shorten the entry hint.','Raccourcissez l’indication d’entrée.'))
  const resources=normalize(p.resources)
  return {direction,title:p.title.trim()||selected.title.slice(0,160),rounds:p.rounds,research_mode:p.research_mode,
    max_minutes:p.max_minutes,resources,cloud_confirmed:resources.location==='ssh'&&p.cloud_confirmed,
    ...init,...(init.use_project?{use_native:true,native_entry:p.native_entry.trim(),
    ...(d.task==='restoration'&&p.training_target?{training_target:p.training_target}:{})}:{})}
}
const at=(id:string)=>'intake/'+encodeURIComponent(id)
export const intake={
  create:(input:Input,autonomous=true)=>request<Draft>('intake','POST',materialRequest(input,autonomous)),
  drafts:()=>request<Saved[]>('intake'),
  restore:(id:string)=>request<Draft>(at(id)),
  confirm:(id:string,source:SourceProtocol,edit:ProtocolEdit)=>request<Draft>(at(id)+'/protocol','POST',confirmation(source,edit)),
  discuss:(id:string,message:string)=>request<Draft>(at(id)+'/chat','POST',{message,locale:ui.primary}),
  launch:(draft:Draft,direction:string,params:Execution)=>request<Run>(at(draft.id)+'/launch','POST',launchRequest(draft,direction,params)),
  autonomous:(draft:Draft,direction:string,params:Execution,metric?:StudyMetric)=>request<Run>(at(draft.id)+'/launch','POST',autonomousRequest(draft,direction,params,metric)),
  capacity:(signal?:AbortSignal)=>get<Capacity>('resources',signal),
  check:(r:Resources)=>request<{available:boolean,detail:string}>('resources/check','POST',normalize(r))
}

export const labels={
  get paper(){return t('论文','Paper','Article')},
  get population(){return t('原始全量清单','Source population','Population d’origine')},
  get manifest(){return t('样本清单','Sample manifest','Manifeste')},
  get data(){return t('数据','Data','Données')},
  get model(){return t('模型','Model','Modèle')},
  get code(){return t('代码','Code','Code')},
  get optimize(){return t('性能优化','Performance','Performance')},
  get intervene(){return t('模型干预','Intervention','Intervention')},
  get analyze(){return t('表征分析','Representation analysis','Analyse des représentations')}
}
export function size(mb:number){
  if(!mb)return '—'
  return mb>=1024&&mb%256===0?(mb/1024)+' GiB':mb+' MiB'
}
