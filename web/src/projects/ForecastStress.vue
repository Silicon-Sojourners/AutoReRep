<script setup lang="ts">
import {computed} from 'vue'
import {t} from '../i18n'
import {fitAccuracy,type Generalization} from './benchmark'
import {change} from './insights'
const props=defineProps<{risk:Generalization,point:number,raw:number}>()
const scenarios=computed(()=>{
 const g=props.risk
 const n=g.correct+g.errors,agreement=g.agreement_delta??null
 return [
  {left:t('远离邻点','Move away','Éloignement'),a:g.outward_delta,right:t('靠近邻点','Move closer','Rapprochement'),b:g.inward_delta},
  {left:t('远端','Distant','Éloignés')+' · n='+g.tail_n,a:g.tail_delta,right:t('其余','Others','Autres')+' · n='+(n-g.tail_n),b:g.core_delta},
  {left:t('与邻域分歧','Local disagreement','Désaccord local')+' · n='+g.vulnerable_n,a:g.vulnerable_delta,right:t('与邻域一致','Local agreement','Accord local')+' · n='+(n-g.vulnerable_n),b:agreement},
  {left:t('原始干预','Original edit','Intervention initiale'),a:props.raw,right:t('通道乱序','Shuffled channels','Canaux mélangés'),b:g.control_delta}
 ]
})
const contrast=computed(()=>scenarios.value.filter(p=>p.a!=null&&p.b!=null&&p.a!==p.b)
 .sort((l,r)=>Math.abs(r.a!-r.b!)-Math.abs(l.a!-l.b!))[0])
</script>
<template>
 <div class="stress">
  <div class="steps">
   <span>{{t('调整分布后','After reweighting','Après pondération')}} <b>{{change(risk.transported)}}</b></span>
   <span>× {{t('保留权重','Retained weight','Poids conservé')}} <b>{{fitAccuracy(risk.reliability)}}</b></span>
   <span>≈ {{t('预计增益','Forecast','Prévision')}} <b>{{change(point)}}</b></span>
  </div>
  <div v-if="contrast" class="key-contrast">
   <span>{{contrast.left}} <b>{{change(contrast.a)}}</b></span>
   <span>{{contrast.right}} <b>{{change(contrast.b)}}</b></span>
  </div>
  <details>
   <summary>{{t('表征偏移、纠错与误伤','Representation shifts, fixes and new errors','Déplacements, corrections et nouvelles erreurs')}}</summary>
   <p>{{t('以训练折中每个留出样本的最近拟合样本为参照，将表征向外或向内移动两者距离的 20%，重新比较干预与原模型。假设标签不变。远端约为邻域距离最大的四分之一样本。','For each held-out training case, move its representation 20% of the gap toward or away from its nearest fitting example. Recompare the edit and baseline, assuming unchanged labels. Distant cases are roughly the furthest quarter by neighborhood distance.','Pour chaque cas exclu du pli d’apprentissage, déplacer sa représentation de 20 % de l’écart vers le plus proche exemple ajusté ou à l’opposé. Recalculer les deux modèles à étiquettes fixes. Le groupe éloigné correspond environ au quart le plus distant du voisinage.')}}</p>
   <dl>
    <template v-for="pair in scenarios" :key="pair.left">
     <div><dt>{{pair.left}}</dt><dd>{{change(pair.a)}}</dd></div>
     <div><dt>{{pair.right}}</dt><dd>{{change(pair.b)}}</dd></div>
    </template>
   </dl>
   <div class="cases">
    <b>{{t('样本数','Cases','Exemples')}}</b><b>{{t('纠正','Fixes','Corrections')}}</b><b>{{t('误伤','New errors','Nouvelles erreurs')}}</b>
    <span>{{t('折外原始结果','Original out-of-fold','Hors pli initial')}}</span><span>{{risk.errors?risk.fixes+' / '+risk.errors:'—'}}</span><span>{{risk.correct?risk.harms+' / '+risk.correct:'—'}}</span>
    <span>{{t('两次位移后都保留','Persist after both shifts','Persistent après les deux déplacements')}}</span><span>{{risk.stable_fixes}}</span><span>{{risk.stable_harms}}</span>
   </div>
   <p v-if="risk.vulnerable_n">{{t(
    `邻域投票与原模型分歧的 ${risk.vulnerable_n} 个样本中，原模型错了 ${risk.vulnerable_errors} 个。`,
    `The baseline was wrong on ${risk.vulnerable_errors} of ${risk.vulnerable_n} cases where its class disagreed with the neighborhood vote.`,
    `Le modèle initial se trompait pour ${risk.vulnerable_errors} des ${risk.vulnerable_n} cas en désaccord avec le vote local.`
   )}}</p>
   <p v-if="risk.scenarios?.length===3">{{t('按距离加权的增益（原始 / 远离 / 靠近）','Distance-weighted gains (original / away / closer)','Gains pondérés par distance (initial / éloignement / rapprochement)')}} {{risk.scenarios.map(change).join(' / ')}}</p>
   <p>{{t('保留权重决定估计值向零收缩的幅度，取决于组间差异、位移敏感性和候选数，不能解读为成功概率。','The retained weight shrinks the estimate toward zero based on group variation, shift sensitivity and candidate count. It gives no probability of success.','Le poids réduit l’estimation vers zéro selon la variation entre groupes, la sensibilité au déplacement et le nombre de candidats. Il ne donne aucune probabilité de succès.')}}</p>
  </details>
 </div>
</template>
<style scoped>
.stress{margin-top:10px;padding-top:10px;border-top:1px solid var(--line)}
.steps,.key-contrast{display:flex;gap:4px 14px;flex-wrap:wrap;align-items:center}
.steps b,.key-contrast b,dd,.cases b{color:var(--ink);font-weight:550}
.steps span:last-child b{color:#087770}
.key-contrast{margin-top:5px;color:var(--text)}
details{margin-top:6px}
summary{cursor:pointer;color:var(--accent)}
p{margin:7px 0 0;color:var(--muted)}
dl{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 20px;margin:10px 0}
dl div{display:flex;align-items:baseline;justify-content:space-between;gap:6px;border-bottom:1px solid var(--line);padding-bottom:4px}
dd{margin:0;white-space:nowrap}
.cases{display:grid;grid-template-columns:2fr 1fr 1fr;gap:5px 8px;text-align:right;margin-top:14px}
.cases>:nth-child(3n+1){text-align:left}
</style>
