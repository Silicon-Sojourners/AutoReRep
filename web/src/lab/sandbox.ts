import type {Resources} from '../intake/client'
import type {NativeTrace} from './model'

export interface Training {
 native?:Record<'candidate'|'baseline'|'control',NativeTrace>
 epochs_budget?:number,counterexample_value?:number
 component_parameters?:number,update_norm?:number
 device:string,parameters:number,epochs:number,loss_start:number,loss_end:number,losses?:number[]
 curves?:Record<'candidate'|'baseline'|'control',number[]>
 gradient_error?:number,min_gradient?:number,gpu_peak_mb?:number|null,objective?:string,schedule?:{optimizer:string,lr:number}
}
export interface Entry {path:string,size:number,modified:string}
export interface Workspace {
 root:string
 resources:Partial<Resources>
 detail:string
 files:Entry[]
 folders:string[]
 training?:Record<string,Training>
}

export const nameOf=(path:string)=>path.slice(path.lastIndexOf('/')+1)
export const parentOf=(path:string)=>path.includes('/')?path.slice(0,path.lastIndexOf('/')):''
export const sourceUrl=(runId:string,path:string)=>'/api/runs/'+encodeURIComponent(runId)+'/sandbox/files/'+path.split('/').map(encodeURIComponent).join('/')
export function listing(workspace:Workspace,path:string,query:string){
 const q=query.toLowerCase().trim()
 const match=(p:string)=>q?p.toLowerCase().includes(q):parentOf(p)===path
 return {
  folders:workspace.folders.filter(match),
  files:workspace.files.filter(f=>match(f.path)).sort((a,b)=>a.path.localeCompare(b.path,'en',{numeric:true}))
 }
}
export function directory(path:string){
 if(!path||!path.startsWith('projects/')||/^projects\/(E\d+|T1)(\/|$)/i.test(path))return 'projects'
 return path
}
export function folderName(name:string){
 return /^[\p{L}\p{N}_-][\p{L}\p{N}_ .-]{0,55}$/u.test(name)&&!/[ .]$/.test(name)
}
export function bytes(size:number){
 const k=size<1024?0:size<1048576?1:2
 return Number((size/1024**k).toFixed(k))+' '+['B','KiB','MiB'][k]
}
export function difference(series:number[],baseline:number[]){
 return series.length===baseline.length?series.map((v,i)=>v-baseline[i]):[]
}
// When native early stopping differs, do not impute unobserved epochs.
export function alignedCurves(c:NonNullable<Training['curves']>,delta:boolean){
 const keys=['candidate','baseline','control'] as const
 return keys.map(key=>{
   const series=c[key]
   if(!delta)return {key,values:series}
   const count=Math.min(series.length,c.baseline.length)
   return {key,values:difference(series.slice(0,count),c.baseline.slice(0,count))}
 })
}
export function lossPath(series?:number[],scale?:{hi:number,lo:number}){
 if(!series||series.length<2||!series.every(Number.isFinite))return ''
 const hi=scale?.hi??Math.max(...series),lo=scale?.lo??Math.min(...series)
 return series.map((x,i)=>(i?'L':'M')+(i*300/(series.length-1)).toFixed(2)+' '+(hi===lo?24:44-(x-lo)*40/(hi-lo)).toFixed(2)).join(' ')
}
