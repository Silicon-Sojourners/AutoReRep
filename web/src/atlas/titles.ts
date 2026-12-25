import { t,ui } from '../i18n'
import type { Entry, Kind, Network } from '../api'
import type { Group } from '../network'

// Short cartographic labels are only used for the exact paper taxonomy. Other catalogs keep their own titles.
const labels:Record<string,[string,string,string,string]>={
 D01:['表征空间的几何、流形与拓扑','几何与拓扑','Geometry','Géométrie'],
 D02:['OT、Wasserstein/Gromov结构与跨空间对齐','最优传输','Optimal transport','Transport optimal'],
 D03:['表征学习、相似性与内部机制分析','表征学习','Representations','Représentations'],
 D04:['分类模型的决策几何与可靠性','分类与可靠性','Classification','Classification'],
 D05:['分布偏移、OOD、领域泛化与适配','分布偏移','Distribution shift','Décalage de loi'],
 D06:['TTA、TTT与在线测试时适配','测试时适配','Test-time adaptation','Adaptation au test'],
 D07:['扩散与分数模型的表征和几何','扩散模型','Diffusion models','Modèles de diffusion'],
 D08:['优化理论与学习动力学','优化理论','Optimization','Optimisation'],
 D09:['统计学习理论与泛化','学习与泛化','Learning theory','Généralisation'],
 D10:['高维统计与矩阵方法','高维统计','High dimensions','Statistique HD'],
 F01:['度量几何','度量几何','Metric geometry','Géométrie métrique'],
 F02:['泛函分析','泛函分析','Functional analysis','Analyse fonctionnelle'],
 F03:['线性代数与子空间几何','线性代数与子空间','Linear algebra','Algèbre linéaire'],
 F04:['谱/图/核方法','谱、图与核方法','Graphs & kernels','Graphes et noyaux'],
 F05:['微分与黎曼几何','微分与黎曼几何','Differential geometry','Géométrie différentielle'],
 F06:['纤维丛/联络/规范理论','纤维丛与规范理论','Fibre bundles','Fibrés'],
 F07:['拓扑与TDA','拓扑与 TDA','Topology & TDA','Topologie et TDA'],
 F08:['群作用/等变性/表示论','群作用与等变性','Group actions','Actions de groupes'],
 F09:['OT与Wasserstein几何','OT 与 Wasserstein','Optimal transport','Transport optimal'],
 F10:['信息论与信息几何','信息论与信息几何','Information theory','Théorie de l’information'],
 F11:['概率与浓缩','概率与浓缩','Probability','Probabilités'],
 F12:['统计推断/检验/不确定性','统计推断与检验','Statistical tests','Tests statistiques'],
 F13:['优化与变分','优化与变分','Optimization','Optimisation'],
 F14:['动力系统/SDE/PDE/扩散过程','动力系统与扩散','Dynamical systems','Systèmes dynamiques'],
 F15:['因果/不变性/分布鲁棒性','因果与不变性','Causality & invariance','Causalité et invariance'],
}
export const roles=():Record<string,string>=>({
 foundational_definition:t('基础定义','Definitions','Définitions'),
 core_method:t('核心方法','Core methods','Méthodes clés'),
 analysis_diagnostic:t('分析诊断','Diagnostics','Diagnostics'),
 benchmark_failure:t('基准与失败案例','Benchmarks & failures','Tests et échecs')
})
export const palette=['#3159cb','#0088aa','#038578','#6380cc','#6747b7','#257ba1','#8268cf','#426798','#3d978c','#5061ae']
export function color(key:string,index=0){
 const order=/^D\d+$/.test(key)?Number(key.slice(1))-1:index
 return palette[order%palette.length]||palette[0]
}
export const types=()=>({
 unit:t('研究单元','Units','Unités'),method:t('数学方法','Methods','Méthodes'),paper:t('论文','Papers','Articles')
} satisfies Record<Kind,string>)
export const kinds=():Record<string,string>=>({
 applies:t('应用','Application','Application'),defines:t('定义','Definition','Définition'),
 contrasts:t('对比','Contrast','Contraste'),diagnoses:t('诊断','Diagnosis','Diagnostic'),
 inspires:t('启发','Inspiration','Inspiration'),provenance:t('溯源','Source','Source')
})
export const facetNames=():Record<string,string>=>({
 problem:t('研究问题','Question','Question'),
 operation:t('关键操作','Operation','Opération'),
 experiment:t('实验设计','Design','Protocole'),
 evidence:t('证据','Evidence','Résultats'),
 limit:t('适用边界','Limits','Limites'),
 transfer:t('迁移条件','Transfer','Transfert'),
 prediction:t('可检验预测','Predictions','Prédictions'),
})
export function names(net:Network){
 const map=new Map([...net.domains??[],...net.families??[]].map(n=>[n.id,n.title]))
 const entries=new Map(net.nodes.map(n=>[n.id,n]))
 return (id:string,full=false)=>{
   const original=map.get(id),known=Object.hasOwn(labels,id)?labels[id]:undefined
   if(Object.hasOwn(roles(),id))return roles()[id]
   if(known&&(!original||known[0]===original))return t(full?known[0]:known[1],known[2],known[3])
   const entry=entries.get(id)
   if(entry)return entryTitle(entry)
   if(original==='示例')return t('示例','Example','Exemple')
   return original||id||t('未分类','Other','Autres')
 }
}
export function entryTitle(entry:Pick<Entry,'id'|'title'|'title_en'>){
 if(ui.primary==='zh')return entry.title
 if(entry.title_en)return entry.title_en
 if(entry.id==='U-subspace')return 'Low-rank projection and class information'
 if(entry.id==='U-channel')return 'Channel selection and label association'
 return entry.title
}
export function companionTag(entry:Pick<Entry,'executable'|'companion'>){
 if(entry.companion)return ui.primary==='zh'?entry.companion:t('补充诊断','Diagnostic','Diagnostic')
 return t('压缩预设','Compression','Compression')
}
export function matchReason(match?:Entry['match']){
 if(!match?.reason)return ''
 if(ui.primary==='zh')return match.reason
 const fields:Record<string,string>={...facetNames(),title:t('题名','Title','Titre'),method:types().method,domain:axisTitle('domain'),role:axisTitle('role')}
 const names=match.fields.map(k=>fields[k]||k.replaceAll('_',' '))
 return [names.join(' / '),match.terms.join(', ')].filter(Boolean).join(' · ')
}
export function axisTitle(level:Group['level']){
 return {
   domain:t('研究领域','Domains','Domaines'),role:t('证据角色','Evidence roles','Rôles'),
   unit:types().unit,family:t('方法族','Families','Familles'),method:types().method
 }[level]
}
