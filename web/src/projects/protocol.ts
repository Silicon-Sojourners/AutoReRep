import {t} from '../i18n'

export const numericKeys=['epochs','batch_size','test_batch_size','seed','shots'] as const
export const decimalKeys=['learning_rate','weight_decay'] as const
export const algorithmKeys=['optimizer','scheduler'] as const
type NumericKey=typeof numericKeys[number]
type DecimalKey=typeof decimalKeys[number]
type Constraints=Partial<Record<NumericKey|DecimalKey,number>&Record<typeof algorithmKeys[number]|'metric',string>>
export type ConstraintKey=keyof Constraints
const settingKeys=[...numericKeys,'metric',...algorithmKeys,...decimalKeys] as const
export function integerSetting(key:ConstraintKey):key is NumericKey{
 return numericKeys.some(name=>name===key)
}
type Counts=Partial<Record<'fit'|'pilot'|'diagnosis'|'target',number>>
export function constraintNames(){
 return {
  epochs:t('训练轮次','Epochs','Époques'),
  batch_size:t('训练批大小','Train batch size','Taille des lots d’entraînement'),
  test_batch_size:t('测试批大小','Test batch size','Taille des lots de test'),
  seed:t('随机种子','Seed','Graine'),
  shots:t('每类样本数','Shots per class','Exemples par classe'),
  metric:t('主指标','Metric','Indicateur'),
  learning_rate:t('学习率','Learning rate','Taux d’apprentissage'),
  weight_decay:t('权重衰减','Weight decay','Décroissance des poids'),
  optimizer:t('优化器','Optimizer','Optimiseur'),
  scheduler:t('学习率调度器','Learning rate scheduler','Planificateur du taux')
 }
}

export interface ProtocolField{
 key:string
 label:string
 value:string
 status:'candidate'|'missing'|'conflict'
 evidence:{path:string,page?:number,line:number,quote:string,kind:string}[]
 citations?:number[]
 suggested?:string
 note?:string
 reason?:string
}
export interface SourceProtocol{
 revision:number
 status:'pending'|'confirmed'
 origin:'paper'|'repository'|'project'|'none'
 seed_panel?:{development:number[],replication:number[]}
 fields:ProtocolField[]
 warnings:string[]
 assisted:boolean
 constraints?:Constraints
 choices?:Partial<Record<ConstraintKey,(string|number)[]>>
 coverage?:{status:'full'|'paper_few_shot'|'unverified',train_rows:number,source_rows:number|null,kind:'transfer'|'source',note:string}|null
 inputs?:{reference_interface?:boolean,split_origin:'provided'|'generated'|'none',rows?:Counts,groups?:Counts,groups_inferred?:boolean,shape?:number[],dtype?:string,dataset?:string,metric?:string|null,seed?:number|null,weights?:{path:string,bytes:number}[],manifest?:{matched:boolean,rows:number}}
 comparison?:{status:'unverified'|'matched'|'mismatch',missing:string[],mismatches:{key:string,expected:string|number,actual:string|number}[],observed?:Record<string,string|number|boolean>}
}
export function reviewLabel(){
 return t('待核对','To review','À vérifier')
}
export type ProtocolSummary=Pick<SourceProtocol,'coverage'|'constraints'|'status'>&{inputs?:{rows?:Counts}}
export function trainingScope(protocol:ProtocolSummary){
 const info=protocol.coverage
 const supplied=info?.train_rows??protocol.inputs?.rows?.fit
 const shots=protocol.status==='confirmed'?protocol.constraints?.shots:undefined
 const count=supplied==null?'':t('训练样本','Train samples','Exemples d’entraînement')+' '+supplied+(info?.source_rows!=null?' / '+info.source_rows:'')
 const status=info?.status==='full'?t('原训练集已核齐','Full training split verified','Jeu d’entraînement complet vérifié'):
   info?.status==='paper_few_shot'?t('论文明定少样本','Paper-defined few-shot','Peu d’exemples selon l’article'):
   t('训练集覆盖范围待核对','Training coverage unverified','Couverture à vérifier')
 return [
   info?.kind==='transfer'?t('迁移评测','Transfer evaluation','Évaluation de transfert'):'',
   count,
   shots!=null&&shots>0?t('每类 '+shots+' 例',shots+' per class',shots+' par classe'):'',
   status
 ].filter(Boolean).join(' · ')
}
export interface ProtocolEdit{
 constraints:Omit<Constraints,DecimalKey>&Partial<Record<DecimalKey,number|string>>
 values:Record<string,string>
 reasons:Record<string,string>
}
export function protocolEdit(source:SourceProtocol):ProtocolEdit{
 const constraints={...source.constraints}
 if(source.status==='pending')delete constraints.shots
 return {
   constraints,
   values:Object.fromEntries(source.fields.map(f=>[f.key,source.status==='confirmed'||f.status==='candidate'&&f.evidence.length?f.value||'':''])),
   reasons:Object.fromEntries(source.fields.map(f=>[f.key,f.reason||'']))
 }
}
export function unresolvedChoices(protocol:SourceProtocol,edit:ProtocolEdit){
 return settingKeys.filter(key=>{
   const options=protocol.choices?.[key]
   const value=edit.constraints[key]
   if(key==='shots')return value!=null&&!(protocol.status==='confirmed'&&value===protocol.constraints?.shots)&&!options?.includes(value)
   if(key==='metric'&&protocol.inputs?.split_origin==='provided'&&!edit.constraints.metric?.trim())return true
   return options?.length&&(value==null||!options.includes(value))
 })
}
export function incompleteFields(protocol:SourceProtocol,edit:ProtocolEdit){
 return protocol.fields.filter(f=>!edit.values[f.key]?.trim()||
   (f.status==='conflict'||f.key==='samples'&&edit.constraints.shots!=null)&&!edit.reasons[f.key]?.trim())
}
export function confirmation(protocol:SourceProtocol,edit:ProtocolEdit){
 if(!protocol.fields.length||incompleteFields(protocol,edit).length)throw Error(t('请补全原协议。','Complete the protocol first.','Complétez le protocole.'))
 const conflict=unresolvedChoices(protocol,edit)[0]
 if(conflict==='metric'&&!edit.constraints.metric?.trim())throw Error(t('请补充原评测指标。','Enter the source metric.','Précisez l’indicateur initial.'))
 if(conflict)throw Error(constraintNames()[conflict]+' · '+t('请选择原始配置。','Select a value from the sources.','Choisissez une valeur des sources.'))
 if(edit.constraints.shots!=null&&(!edit.reasons.samples?.trim()||!protocol.fields.some(f=>f.key==='samples')))
   throw Error(t('请说明本任务与论文少样本设置的对应关系。','Explain how the paper’s few-shot setting applies to this task.','Justifiez le quota de l’article pour cette tâche.'))
 const entries=(map:Record<string,string>)=>Object.fromEntries(protocol.fields.flatMap(({key})=>map[key]?.trim()?[[key,map[key].trim()]]:[]))
 const constraints:Constraints={}
 for(const key of numericKeys){
   const value=edit.constraints[key]
   if(value==null)continue
   if(!Number.isInteger(value)||value<(key==='shots'||key.endsWith('batch_size')?1:0)||value>(key==='test_batch_size'?65536:4294967295))throw Error(constraintNames()[key]+' · '+t('数值超出范围','Invalid number','Nombre non valide'))
   constraints[key]=value
 }
 for(const key of decimalKeys){
   const raw=String(edit.constraints[key]??'').trim()
   if(!raw)continue
   const value=Number(raw)
   if(!/^\+?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(raw)||!Number.isFinite(value)||
     value===0&&/[1-9]/.test(raw.split(/e/i)[0]))
     throw Error(constraintNames()[key]+' · '+t('请填写非负实数。','Enter a non-negative number.','Entrez un nombre positif ou nul.'))
   constraints[key]=value
 }
 for(const key of [...algorithmKeys,'metric'] as const){
   const value=edit.constraints[key]?.trim()
   if(!value)continue
   if(value.length>80||key!=='metric'&&!/^[\x20-\x7e]+$/.test(value))
     throw Error(constraintNames()[key]+' · '+t('请填写原配置名称，最长 80 个英文字符。','Enter the original name in English, up to 80 characters.','Utilisez le nom anglais d’origine, limité à 80 caractères.'))
   constraints[key]=value
 }
 for(const key of settingKeys){
   const original=protocol.constraints?.[key]
   if(original!=null&&constraints[key]!==original&&!(protocol.status==='pending'&&key==='shots'))
     throw Error(constraintNames()[key]+' · '+t('请保留原值。','Keep the source value.','Conservez la valeur initiale.'))
 }
 return {revision:protocol.revision,values:entries(edit.values),reasons:entries(edit.reasons),constraints,confirmed:true}
}
export function splitLabel(origin:NonNullable<SourceProtocol['inputs']>['split_origin']){
 return origin==='provided'?t('随数据提供的划分','Supplied splits','Partitions fournies'):
  origin==='generated'?t('系统划分 · 仅探索','Generated splits · exploration only','Partitions générées · exploration uniquement'):
  t('未提供划分','No splits supplied','Partitions absentes')
}
export function splitRows(source:SourceProtocol){
 const data=source.inputs
 if(!data||data.split_origin==='none')return []
 const original=data.split_origin==='provided'&&!data.rows?.pilot
 const labels=original?{fit:t('训练','Train','Entraînement'),pilot:'',diagnosis:t('验证','Validation','Validation'),target:t('测试','Test','Test')}:
  {fit:t('训练','Train','Entraînement'),pilot:t('预试','Pilot','Pilote'),diagnosis:t('诊断','Diagnostic','Diagnostic'),target:t('留出','Holdout','Réserve')}
 return (['fit','pilot','diagnosis','target'] as const).flatMap(k=>labels[k]&&data.rows?.[k]!=null?[{label:labels[k],n:data.rows[k],groups:data.groups?.[k]}]:[])
}
export function comparisonStatus(source:SourceProtocol){
 switch(source.comparison?.status){
 case 'matched':return t('已核对的配置一致','Verified settings match','Réglages vérifiés concordants')
 case 'mismatch':return t('执行配置有差异','Execution differs','Écarts à l’exécution')
 default:return t('可比性待核实','Comparability unverified','Comparabilité à vérifier')
 }
}
export function settingName(source:SourceProtocol,key:string){
 const f=source.fields.find(f=>f.key===key)
 const names:Record<string,string>={
  ...constraintNames(),confirmation:t('人工确认','Confirmation','Confirmation'),original_split:t('原始划分','Original splits','Partitions initiales'),
  train:t('训练样本','Train samples','Exemples d’entraînement'),test:t('测试样本','Test samples','Exemples de test'),
  sample_identities:t('原始样本身份','Original sample identities','Identités des exemples initiaux'),
  manifest:t('提供样本清单','Manifest supplied','Manifeste fourni'),frozen:t('候选已冻结','Candidate frozen','Candidat figé'),full_test:t('已评测全部指定测试样本','All supplied test rows scored','Tous les exemples fournis évalués')
 }
 return f?fieldName(f):names[key]||key
}
export function sourceLabel(source:SourceProtocol){
 if(source.origin==='paper')return t('论文','Paper','Article')
 if(source.origin==='repository')return t('工程文件','Repository','Dépôt')
 if(source.origin==='project')return t('项目协议','Project protocol','Protocole du projet')
 return t('无可核实来源','No source found','Source introuvable')
}
export function protocolStatus(source:SourceProtocol){
 return source.status==='confirmed'?t('已登记','Registered','Enregistré'):t('待核对','To review','À vérifier')
}
export function fieldName(field:ProtocolField){
 const names:Record<string,string>={
  dataset:t('数据集','Dataset','Jeu de données'),
  sample_identities:t('原始样本身份','Original sample identities','Identités des exemples initiaux'),
  samples:t('样本与数量','Samples and counts','Exemples et effectifs'),
  split:t('数据划分','Data splits','Partitions'),
  preprocessing:t('预处理','Preprocessing','Prétraitement'),
  training:t('训练配置与预算','Training and budget','Entraînement et budget'),
  selection:t('模型选择','Model selection','Sélection du modèle'),
  evaluation:t('评价指标与方法','Evaluation','Évaluation'),
  baseline:t('原始基线','Original baseline','Modèle initial')
 }
 return names[field.key]||field.label
}
