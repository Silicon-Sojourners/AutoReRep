import {reactive,watch} from 'vue'

export const tongues = {zh:'简体中文',en:'English',fr:'Français'} as const
export const palettes = {blue:'#315ee7',teal:'#007970',violet:'#6951c9',ink:'#284e71'} as const
export type Language = keyof typeof tongues
export type Palette = keyof typeof palettes
export interface Preferences {
  primary:Language
  secondary:Language|''
  palette:Palette
  density:'compact'|'normal'|'large'
  motion:boolean
}
const key='autorerep.appearance.v1'
export function defaults():Preferences{
 return {primary:'zh',secondary:'',palette:'blue',density:'normal',motion:true}
}
export function normalize(data:Partial<Preferences>|null):Preferences{
 const p=defaults()
 if(typeof data?.primary==='string'&&Object.hasOwn(tongues,data.primary))p.primary=data.primary
 if(typeof data?.secondary==='string'&&data.secondary!==p.primary&&Object.hasOwn(tongues,data.secondary))p.secondary=data.secondary
 if(typeof data?.palette==='string'&&Object.hasOwn(palettes,data.palette))p.palette=data.palette
 if(data?.density&&['compact','normal','large'].includes(data.density))p.density=data.density
 if(typeof data?.motion==='boolean')p.motion=data.motion
 return p
}
function saved(){
 try{return normalize(JSON.parse(localStorage.getItem(key)||'null'))}catch{return defaults()}
}
export const ui=reactive(saved())
// Explicit single-language shortcuts should never retain a previous secondary.
export function useSingleLanguage(lang:Language){
 ui.primary=lang
 ui.secondary=''
}
export function primaryText(zh:string,en:string,fr:string){
 return {zh,en,fr}[ui.primary]
}
export function changeLanguage(lang:Language){
 if(lang===ui.secondary)ui.secondary=ui.primary
 ui.primary=lang
}
export function t(zh:string,en:string,fr:string){
 const words={zh,en,fr}
 return ui.secondary&&words[ui.secondary]!==words[ui.primary]
   ? words[ui.primary]+' ('+words[ui.secondary]+')' : words[ui.primary]
}
export function locale(){
 return {zh:'zh-CN',en:'en-US',fr:'fr-FR'}[ui.primary]
}
if(typeof document!=='undefined'){
 watch(ui,p=>{
  const root=document.documentElement
  root.lang=locale()
  root.dataset.density=p.density
  root.dataset.dual=String(!!p.secondary)
  root.dataset.motion=String(p.motion)
  root.style.setProperty('--accent',palettes[p.palette])
  root.style.setProperty('--soft','color-mix(in srgb, var(--accent) 9%, white)')
  try{ localStorage.setItem(key,JSON.stringify(p)) }catch{/* Private storage can be unavailable. */}
 },{immediate:true})
 if(typeof window!=='undefined')window.addEventListener('storage',event=>{
  if(event.key!==key||event.storageArea!==localStorage)return
  try{Object.assign(ui,normalize(JSON.parse(event.newValue||'null')))}catch{/* Leave existing preferences intact. */}
 })
}
