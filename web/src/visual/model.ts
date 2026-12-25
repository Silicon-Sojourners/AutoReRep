import type {Run} from '../api'
import {t,locale} from '../i18n'

export type Point = [x:number,y:number,label:number,id:number]
export interface LayerSpace {
  depth?:number[]
  pc3?:number
  channels:number[]
  values:number[][]
}
export interface Layer {
  id:string
  title:string
  operation:string
  input_dim:number
  dim:number
  parameters:number
  variance:[number,number]
  space?:LayerSpace
  points:Point[]
  mean:number
  std:number
  zero_rate:number
  neighborhood?:{indices:number[][],k:number,count:number,agreement:number,chance:number,overlap:number|null,ties:number}
}
export interface Sample {
  id:number
  actual:number
  predicted:number
  probabilities:number[]
  after?:number[]
}
export interface VisualData {
  card:{
    dataset:string
    model:string
    site:string
    seed:number
    n_samples:number
    n_features:number
    n_classes:number
    splits:{train:number,diagnostic:number,target:number}
    input_dim:number
    parameters:number
    model_source:'imported'|'trained'|'embedded'
    code?:{files:string[],symbols:string[],layers:string[],matched:boolean,summary:string} | null
  }
  layers:Layer[]
  labels:string[]
  loss:number[]
  probabilities:{
    accuracy:number
    confidence:number
    entropy:number
    bins:{low:number,high:number,count:number,accuracy:number|null}[]
    samples:Sample[]
  }
  method:null|{
    experiment_id:string
    id:string
    title:string
    operation:string
    rank:number
    width:number
    energy:number
    accuracy:number
    changed:number
    impact?:{residual_mean:number,tv_mean:number,tv_p95:number,new_errors:number,repaired:number,residual:number[],tv:number[]}
    axes:number[][]
    before:Point[]
    after:Point[]
    after_space?:Pick<LayerSpace,'values'|'depth'>
  }
}

export interface VisualBrief {
  question?:string
  time?:string
  usage?:{requests:number,tokens:number}
  title:string
  focus:string
  observations:string[]
  caution:string
  views:string[]
  actions?:GuideAction[]
}

export const views = {
  get model(){return t('模型结构','Model','Modèle')},
  get representation(){return t('层表征','Layers','Couches')},
  get trace(){return t('样本追踪','Sample path','Suivi')},
  get probability(){return t('预测概率','Predictions','Prédictions')},
  get method(){return t('数学方法','Method','Méthode')}
}
export type View = keyof typeof views
export function isView(id:string):id is View {return Object.hasOwn(views,id)}

export const palette = [
  '#395fdc','#00a193','#f0a127','#b460c8','#d95062',
  '#25a4d3','#6ca746','#e47943','#7354d6','#415977'
]
export function color(index:number) {
  return palette[index] ?? 'hsl(' + ((index*137.508)%360).toFixed(1) + ' 61% 46%)'
}
export function percent(n:number,places=1) {
  return (n*100).toFixed(places)+'%'
}
export function number(n:number) {
  return n.toLocaleString(locale(),{maximumFractionDigits:3})
}
export function classify(values:number[]) {
  return values.indexOf(Math.max(...values))
}

export function experiments(run?:Run) {
  return run?.experiments.filter(x=>x.kind==='hypothesis' && x.result && x.audit && x.audit.validity!=='X') || []
}

export function orderSamples(items:Sample[],filter:'error'|'all'|'changed') {
  return items.filter(s=>filter==='all'||(filter==='error'
    ? s.predicted!==s.actual
    : s.after && classify(s.after)!==s.predicted))
}

export function barsFor(s:Sample) {
  return s.probabilities.map((value,index)=>({index,value,after:s.after?.[index]}))
    .sort((a,b)=>Math.max(b.value,b.after??0)-Math.max(a.value,a.after??0))
}

// Use the same limits on both axes, and the same screen scale for each matched cloud.
export function pointBounds(a:Point[],b:Point[] = []){
  let left=0,right=0,top=0,bottom=0
  for(const [x,y] of [...a,...b]){
    left=Math.min(left,x); right=Math.max(right,x)
    top=Math.max(top,y); bottom=Math.min(bottom,y)
  }
  return {cx:(left+right)/2,cy:(bottom+top)/2,w:right-left||1,h:top-bottom||1}
}

export function matrixFill(value:number,max:number) {
  const amount = max ? Math.abs(value)/max : 0
  const rgb = value < 0 ? '0,142,122' : '53,93,227'
  return 'rgba('+rgb+','+(amount**.65).toFixed(3)+')'
}

export type GuideAction={kind:'network'|'neighbors'|'uncertain'|'errors'|'layer'|'orbit'|'channels'|'impact'|'max_shift'|'projection'|'algorithm'|'flips',layer?:string}
export function actionTitle(action:GuideAction,data:VisualData){
 switch(action.kind){
  case 'orbit':
  case 'channels':
  case 'layer':{
   const selected=data.layers.find(l=>l.id===action.layer)
   if(!selected)return action.kind==='layer'?views.representation:undefined
   if(action.kind==='orbit')return selected.space?.depth?.length?'3D · '+layerName(selected):undefined
   if(action.kind==='channels')return selected.space?.values.length?t('通道','Channels','Canaux')+' · '+layerName(selected):undefined
   return selected.space?'2D · '+layerName(selected):layerName(selected)
  }
  case 'neighbors':return t('跨层追踪','Follow neighbors','Suivre les voisins')
  case 'uncertain':return t('最低置信度','Lowest confidence','Confiance minimale')
  case 'errors':return t('高置信错分','Confident error','Erreur à forte confiance')
  case 'impact':return t('全维误差','Full-space error','Erreur complète')
  case 'max_shift':return t('概率变化最大','Largest shift','Écart maximal')
  case 'flips':return t('查看换类样本','Changed prediction','Classe modifiée')
  case 'projection':return t('投影矩阵','Matrix','Matrice')
  case 'algorithm':return t('算法步骤','Algorithm','Algorithme')
  case 'network':return views.model
 }
}

export type MethodPanel='basis'|'change'|'impact'|'steps'
export function nextView(action:GuideAction,data:VisualData){
 const samples=data.probabilities.samples
 const conf=(s:Sample)=>Math.max(...s.probabilities)
 const largest=data.method?.impact?.tv
 const flipped=orderSamples(samples,'changed')
 const order=(s:Sample)=>largest?.[samples.indexOf(s)]||0
 const go=(view:View,id?:number,panel?:MethodPanel,layer?:string)=>({view,id,panel,layer})
 switch(action.kind){
  case 'network':return go('model')
  case 'neighbors':return go('trace')
  case 'orbit':
  case 'channels':
  case 'layer':return go('representation',undefined,undefined,action.layer)
  case 'errors':return go('probability',orderSamples(samples,'error').sort((a,b)=>conf(b)-conf(a))[0]?.id)
  case 'uncertain':return go('probability',[...samples].sort((a,b)=>conf(a)-conf(b))[0]?.id)
  case 'max_shift':return go('probability',largest?samples[largest.indexOf(Math.max(...largest))]?.id:undefined)
  case 'flips':return go('probability',flipped.sort((a,b)=>order(b)-order(a))[0]?.id)
  case 'impact':return go('method',undefined,'impact')
  case 'projection':return go('method',undefined,'basis')
  case 'algorithm':return go('method',undefined,'steps')
 }
}

export function impactType(s:Sample):'stable'|'worse'|'fixed'|'swapped'{
 if(!s.after||s.predicted===classify(s.after))return 'stable'
 if(s.predicted===s.actual)return 'worse'
 if(classify(s.after)===s.actual)return 'fixed'
 return 'swapped'
}
export function layerName(layer:Layer){
 switch(layer.id){
  case 'X':return t('输入特征','Input','Entrée')
  case 'Z':return t('输入表征','Features','Représentation')
  case 'hidden.linear':return t('线性映射','Linear','Linéaire')
  case 'hidden.relu':return t('隐藏表征','Hidden','Couche cachée')
  case 'logits':return t('读出分数','Logits','Logits')
  case 'probabilities':return t('类别概率','Probabilities','Probabilités')
  default:return layer.title
 }
}
