import {t} from '../i18n'
import {arm,hypothesisTests,stage,type Evaluation,type Evidence,type Study} from './model'
import {scoredResult} from './benchmark'

export interface SampleRow{
  index:number
  total:number
  metric:string
  shape:number[]
  input_shape:number[]
  input_dtype?:string
  thumbnails?:{index:number,shape:number[],pixels:number[]}[]
  names:string[]
  input:number[]
  truth:number[]
  arms:Record<string,number[]>
  control_count?:number
  arm_shape?:number[]
}

export const canInspect=(e:Evaluation)=>e.reviewed&&e.verdict!=='invalid'&&e.n>0&&
  ['baseline','candidate','control','reference'].every(key=>Number.isFinite(e.scores?.[key]))

export type SampleBatch=Pick<Evaluation,'id'|'metric'|'n'|'stage'>|{id:'B0',metric:string,n:number,stage:'fit'}|{id:'F1',metric:string,n:number,stage:'benchmark'}|{
  id:string,metric:string,n:number,stage:'probe',hypothesis:string
}
export function probeBatch(e:Evidence):SampleBatch|undefined{
 if(e.kind!=='hypothesis'||!e.performance||!e.task_scores||!e.scoring||!e.n||e.n<1)return
 return {id:e.id,metric:e.scoring,n:e.n,stage:'probe',hypothesis:e.hypothesis}
}
export function galleryBatches(s:Study):SampleBatch[]{
 if(s.retired)return []
 const probes=hypothesisTests(s).flatMap(e=>probeBatch(e)??[])
 const fit=s.project?.pretrained?.baseline
 const original:SampleBatch[]=fit?.samples&&fit.n>0?[{id:'B0',metric:fit.metric,n:fit.n,stage:'fit'}]:[]
 const result=scoredResult(s.benchmark)
 const final:SampleBatch[]=result?[{id:'F1',metric:result.metric,n:result.n,stage:'benchmark'}]:[]
 return [...original,...probes,...s.evaluations.filter(canInspect),...final]
}
export function batchName(e:SampleBatch){
 if(e.stage==='benchmark')return t('独立测试集','Independent test set','Jeu de test indépendant')
 if(e.stage==='fit')return t('原模型 · 仅拟合集','Original · fit only','Modèle initial · ajustement')
 return e.stage==='probe'?t('假设检验','Hypothesis test','Test d’hypothèse')+' · '+e.hypothesis:stage(e)
}
// Keep the original metric on the batch. Only reshape the display of verified rows.
export function displayedSample(row:SampleRow,pair=0):SampleRow{
 if(row.input_dtype==='uint8'&&(row.input_shape.length===2||row.input_shape.length===3&&[1,3].includes(row.input_shape[0]))){
  row={...row,input:row.input.map(v=>v/255)}
 }
 if(!row.arms.specialist)return row
 const arms={...row.arms}
 const count=row.control_count??1
 if(!Number.isInteger(pair)||pair<0||pair>=count)throw new Error(t('对照编号无效','Unknown control pair','Paire inconnue'))
 if(count>1){
  const width=size(row.arm_shape??row.shape)
  for(const key of ['control','control_reference']){
   if(arms[key]?.length!==count*width)throw new Error(t('对照形状不符','Control shape mismatch','Dimensions incompatibles'))
   arms[key]=arms[key].slice(pair*width,(pair+1)*width)
  }
 }
 if(row.metric==='neg_mae'&&row.shape.length===1){
  return {...row,arms,metric:'mae',shape:[...row.shape,1],input_shape:row.input_shape.length===1?[...row.input_shape,1]:row.input_shape}
 }
 const metric=({neg_log_loss:'accuracy',neg_mae:'mae',neg_mse:'mse'} as Record<string,string>)[row.metric]??row.metric
 return {...row,arms,metric}
}
export function psnr(values:number[],truth:number[]){
 if(!truth.length||values.length!==truth.length)return
 const mse=values.reduce((acc,x,i)=>acc+(x-truth[i])**2,0)/truth.length
 return -10*Math.log10(Math.max(1e-12,mse))
}
export function maskDifference(row:SampleRow){
 if(row.metric!=='miou')return
 const prediction=row.arms.specialist??row.arms.candidate??row.arms.baseline
 const n=row.truth.length
 if(!prediction||prediction.length!==n||!n)return
 let tp=0,fp=0,fn=0
 const values=Array<number>(n*3)
 const palette=[[.052,.106,.19],[.56,.47,.95],[.22,.56,.98],[.16,.81,.69]]
 for(let i=0;i<n;i++){
  const code=Number(row.truth[i]===1)*2+Number(prediction[i]>=.5)
  if(code===3)tp++
  if(code===1)fp++
  if(code===2)fn++
  for(let k=0;k<3;k++)values[k*n+i]=palette[code][k]
 }
 return {values,tp,fp,fn,dice:tp+fp+fn?2*tp/(2*tp+fp+fn):null}
}

export interface Column{key:string,label:string,color:string,values:number[]}
const palette:Record<string,string>={
 input:'#54769b',truth:'#172f4a',baseline:'#159486',candidate:'#315ee7',control:'#49749f',reference:'#9565b6'
}
export function columns(row:SampleRow):Column[]{
 if(row.arms.specialist){
  const roles:Record<string,[string,string]>={
   truth:[t('真值','Truth','Cible'),palette.truth],
   specialist:[t('主方法','Primary method','Méthode principale'),palette.candidate],
   baseline:[t('竞争方法','Rival','Méthode concurrente'),palette.baseline],
   confirmation:[t('确认方法','Confirmation','Confirmation'),palette.reference],
   control:[t('对照 A','Control A','Témoin A'),palette.control],
   control_reference:[t('对照 B','Control B','Témoin B'),'#659bbc']
  }
  return Object.entries(roles).filter(([k])=>k==='truth'||Object.hasOwn(row.arms,k))
    .map(([key,[label,color]])=>({key,label,color,values:key==='truth'?row.truth:row.arms[key]}))
 }
 return Object.keys(palette).filter(k=>k==='truth'||(k!=='input'&&Object.hasOwn(row.arms,k)))
   .map(key=>({key,label:key==='truth'?t('真值','Truth','Cible'):arm(key),
    values:key==='truth'?row.truth:row.arms[key],color:palette[key]}))
}
export function inputColumn(row:SampleRow):Column{
 return {key:'input',label:t('输入','Input','Entrée'),color:palette.input,values:row.input}
}

const size=(shape:number[])=>shape.reduce((a,b)=>a*b,1)
const normalized=(values:number[])=>values.every(v=>Number.isFinite(v)&&v>=0&&v<=1)
export function isImage(shape:number[],values:number[]){
 return (shape.length===2||shape.length===3&&[1,3].includes(shape[0]))&&
    shape.every(n=>Number.isInteger(n)&&n>0)&&size(shape)===values.length&&normalized(values)
}
export function viewKind(row:SampleRow){
 const {shape,truth,metric}=row
 const arms=Object.values(row.arms)
 if(!arms.length||!truth.length||!truth.every(Number.isFinite))return 'table'
 if(metric==='accuracy'&&!shape.length&&truth.length===1&&Number.isInteger(truth[0])&&truth[0]>=0&&truth[0]<arms[0].length&&
    arms.every(a=>a.length===arms[0].length&&normalized(a)&&Math.abs(a.reduce((s,v)=>s+v,0)-1)<=1e-6))return 'classes'
 if(!shape.every(n=>Number.isInteger(n)&&n>0)||truth.length!==size(shape)||!arms.every(v=>v.length===truth.length&&v.every(Number.isFinite)))return 'table'
 if(['mae','mse'].includes(metric)&&shape.length===2&&shape[0]>1)return 'series'
 if((metric==='psnr'||metric==='miou'&&(shape.length===2||shape[0]===1))&&isImage(shape,truth)&&arms.every(normalized))return 'images'
 return 'table'
}
export function label(row:SampleRow,i:number){
 return row.names?.[i]||'#'+i
}
export function winner(values:number[]){
 return values.reduce((best,v,i)=>v>values[best]?i:best,0)
}

// In a [steps, variables] tensor the rightmost index varies fastest.
export function line(column:Column,stride:number,variable:number){
 const values=Array.from({length:column.values.length/stride},(_,i)=>column.values[i*stride+variable])
 return {...column,values}
}
export function historyMatches(row:SampleRow){
 const [steps,features]=row.input_shape
 return row.input_shape.length===2&&steps>0&&features===row.shape[1]&&row.input.length===steps*features&&row.input.every(Number.isFinite)
}

export type PixelMode='image'|'probability'|'mask'
// Draw the stored values on a common absolute scale. Never contrast-stretch individual arms.
export function rgba(shape:number[],values:number[],mode:PixelMode){
 const pixels=shape.at(-2)!*shape.at(-1)!
 const rgb=shape.length===3&&shape[0]===3
 const buffer=new Uint8ClampedArray(pixels*4)
 for(let i=0;i<pixels;i++){
   const k=4*i
   if(mode==='image'){
     buffer[k]=255*values[i]
     buffer[k+1]=255*values[rgb?pixels+i:i]
     buffer[k+2]=255*values[rgb?2*pixels+i:i]
   }else{
     const p=mode==='mask'?Number(values[i]>=.5):values[i]
     buffer[k]=20+36*p
     buffer[k+1]=40+183*p
     buffer[k+2]=66+131*p
   }
   buffer[k+3]=255
 }
 return buffer
}
