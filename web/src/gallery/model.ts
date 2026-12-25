import {t,ui} from '../i18n'

/** The curator chooses data views. It never supplies executable components. */
export const kinds=['image','heatmap','boxes','cloud','gaussian','series','bars','text'] as const
export type Kind=typeof kinds[number]
export type Panel={id:string, title:string, kind:Kind, description?:string,domain?:[number,number]}
export type Box={x:number,y:number,w:number,h:number,label?:string}
export type Asset={
 url?:string
 values?:number[]|number[][]
 labels?:string[]
 points?:number[][]
 boxes?:Box[]
 caption?:string
}
export type Sample={
 id:string,truth?:string|number,baseline?:string|number,candidate?:string|number
 row?:number,truth_index?:number,baseline_index?:number,candidate_index?:number
 before?:number,after?:number,views:Record<string,Asset>
}
export type Gallery={
 trial?:string,trials?:string[],sample_metric?:string
 title?:string,summary?:string,source?:string,selection?:string,agent?:string,
 split?:'holdout'|'diagnostic'|'test'|'target'|'diagnosis',n?:number,
 components?:Panel[],samples:Sample[]
}
export function splitName(split:Gallery['split']){
 if(split==='holdout'||split==='target')return t('独立留出','Holdout','Validation indépendante')
 if(split==='test')return t('测试集','Test set','Jeu de test')
 if(split==='diagnostic'||split==='diagnosis')return t('诊断集','Diagnostic set','Jeu de diagnostic')
 return t('未标注分区','Split unspecified','Partition non renseignée')
}
export function mediaUrl(id:string,url?:string){
 if(!url)return
 if(/^data:image\/(?:png|webp|jpe?g);base64,[\w+/]+=*$/i.test(url))return url
 if(!url.startsWith('/api/runs/'+encodeURIComponent(id)+'/'))return
 const u=new URL(url,'http://localhost')
 if(u.origin==='http://localhost'&&u.pathname.startsWith('/api/runs/'+encodeURIComponent(id)+'/'))return url
}
export const validBox=(b:Box)=>[b.x,b.y,b.w,b.h].every(Number.isFinite)&&b.x>=0&&b.y>=0&&b.w>0&&b.h>0&&b.x+b.w<=1.00001&&b.y+b.h<=1.00001
export function lossChange(s:Sample){
 if(Number.isFinite(s.before)&&Number.isFinite(s.after))return s.after!-s.before!
}
export function classChange(s:Sample){
 const {truth_index:y,baseline_index:b,candidate_index:c}=s
 if(![y,b,c].every(Number.isInteger))return
 if(b!==y&&c===y)return t('纠正误判','Corrected','Corrigé')
 if(b===y&&c!==y)return t('新增误判','New error','Nouvelle erreur')
 if(c!==y)return t('仍然误判','Still incorrect','Erreur persistante')
 return t('均正确','Both correct','Deux prédictions correctes')
}
export type Choice='all'|'better'|'worse'|'flat'
export function outcome(s:Sample){
 const d=lossChange(s)
 return d===undefined?'unknown':d===0?'flat':d<0?'better':'worse'
}
export function visiblePanels(g:Gallery){
 return (g.components??[]).filter(p=>kinds.includes(p.kind)&&g.samples.some(s=>s.views?.[p.id]))
}
/** Translate curator field names for display. Leave math, numerical evidence and the saved text intact. */
export function curatorText(source:string){
 if(ui.primary!=='zh')return source
 return source.split(/(\$\$[^$]+\$\$|\$[^$\n]+\$)/g).map((s,i)=>i%2?s:s
  .replace(/\btrue_probability\b/g,'真值类别概率')
  .replace(/\blog[_ ]loss\b/gi,'对数损失')
  .replace(/\b(loss|residual|focus)\b(?=\s*(视图|组件|面板))/gi,(_,key:string)=>({loss:'逐例损失',residual:'预测残差',focus:'补充'})[key.toLowerCase()]!)
  .replace(/\bstatus\s*(?:[:：=]|为)\s*(supported|limited|undecided|review)\b/g,(_,key:string)=>'评分状态为'+({supported:'支持',limited:'受限',undecided:'未决',review:'需复核'})[key])
 ).join('')
}
export function traces(values?:Asset['values'],domain?:Panel['domain']){
 if(!values?.length)return
 const lines=Array.isArray(values[0])?values as number[][]:[values as number[]]
 if(!lines.every(l=>Array.isArray(l)&&l.length&&l.every(Number.isFinite)))return
 let lo=Infinity,hi=-Infinity
 for(const line of lines)for(const v of line){lo=Math.min(lo,v);hi=Math.max(hi,v)}
 if(domain&&domain.every(Number.isFinite)&&domain[0]<domain[1]&&domain[0]<=lo&&domain[1]>=hi){
  return {lines,lo:domain[0],hi:domain[1]}
 }
 return {lines,lo,hi}
}
export const colors=['#325de8','#079688','#dc7739','#965cc2','#ca5368','#298db7']

