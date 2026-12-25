<script setup lang="ts">
import {computed} from 'vue'
import {ArrowRightOutlined,BarChartOutlined,CheckCircleOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {candidateComparison,type Benchmark} from './benchmark'
import {change} from './insights'
import Narrative from './Narrative.vue'

const props=defineProps<{benchmark:Benchmark}>()
defineEmits<{open:[id:string]}>()
const comparison=computed(()=>candidateComparison(props.benchmark))
</script>
<template>
 <details v-if="comparison" class="candidate-comparison">
  <summary>
   <strong><BarChartOutlined/> {{t('选案对照','Candidate comparison','Comparaison des candidats')}} · {{comparison.rows.length}}</strong>
   <span>{{t('入选','Selected','Retenu')}} <b>{{comparison.choice}}</b></span>
   <span>{{t('最高预测','Highest forecast','Prévision maximale')}} <b>{{comparison.highest.join(' / ')}} · {{change(comparison.best)}}</b></span>
   <span>{{t('入选差距','Gap to best forecast','Écart au maximum')}} <b>{{change(comparison.gap)}}</b> {{t('个百分点','pp','points')}}</span>
  </summary>
  <p>{{t('所有候选按相同的候选数校正，只比较训练折上的预测和压力测试。只有入选方案进入独立测试。','All forecasts use the same candidate count. The table shows training-fold estimates and stress tests only. Only the selected candidate advances to independent testing.','Les estimations utilisent le même nombre de candidats. Le tableau porte sur les plis d’entraînement et les tests de sensibilité. Seul le candidat retenu passe au test indépendant.')}}</p>
  <div class="scroll">
   <table>
    <thead>
     <tr>
      <th scope="col">{{t('方案','Candidate','Candidat')}}</th>
      <th scope="col">{{t('预计增益','Forecast','Gain prévu')}}</th>
      <th scope="col">{{t('稳定纠正 / 误伤','Stable fixes / harms','Corrections / préjudices stables')}}</th>
      <th scope="col">{{t('局部波动样本','Shift-sensitive cases','Cas sensibles au déplacement')}}</th>
      <th scope="col">{{t('远离 / 靠近增益','Gain away / closer','Gain éloignement / rapprochement')}}</th>
     </tr>
    </thead>
    <tbody>
     <tr v-for="{id,p,risk} of comparison.rows" :key="id" :class="{chosen:id===comparison.choice}">
      <th scope="row">
       <button type="button" class="text-link" :aria-label="id+' · Evidence Hub'" @click="$emit('open',id)">{{id}} <ArrowRightOutlined/></button>
       <span v-if="id===comparison.choice" class="picked"><CheckCircleOutlined/> {{t('入选','Selected','Retenu')}}</span>
      </th>
      <td><strong>{{change(p.point)}}</strong><span v-if="p.point===comparison.best" class="best">{{t('最高','Highest','Maximum')}}</span></td>
      <td>{{risk?risk.stable_fixes+' / '+risk.stable_harms:'—'}}</td>
      <td>{{risk?.unstable_n!=null?risk.unstable_n+' / '+(risk.correct+risk.errors):'—'}}</td>
      <td>{{risk?change(risk.outward_delta)+' / '+change(risk.inward_delta):'—'}}</td>
     </tr>
    </tbody>
   </table>
  </div>
  <p>{{t('增益以百分点计。稳定指原始位置、远离和靠近最近邻 20% 后均纠正或均误伤。局部波动统计三种情景中纠正、误伤或净效应为零的状态发生变化的样本。','Gains in percentage points. A stable fix or harm persists at the original representation and after moving 20% toward or away from the nearest neighbor. Sensitive cases switch between a fix, a new error and no net change.','Gains en points. Une correction ou une erreur induite stable persiste à la position initiale et après un déplacement de 20 % vers le plus proche voisin ou à l’opposé. Un cas sensible change de statut entre correction, nouvelle erreur et effet nul.')}}</p>
  <div v-if="comparison.reason" class="rationale">
   <b>{{comparison.choice}} · {{t('Agent 选案理由与取舍 · 原文','Agent rationale and trade-off · original','Motif et compromis de l’agent · texte original')}}</b>
   <Narrative :content="comparison.reason.reason"/>
   <Narrative :content="comparison.reason.tradeoff"/>
  </div>
 </details>
</template>
<style scoped>
.candidate-comparison{border-top:1px solid var(--line);padding:14px var(--gutter);font-size:13px;line-height:1.7;color:var(--text)}
summary{cursor:pointer;color:var(--accent)}
summary strong{font-size:14px;color:var(--ink)}
summary strong .anticon{color:var(--accent)}
summary>span{margin-left:20px;color:var(--muted);display:inline-block}
summary b{color:var(--tint);font-weight:550}
p{margin:8px 0;color:var(--muted)}
.scroll{overflow:auto}
table{width:100%;min-width:640px;text-align:right;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:9px 12px;border-bottom:1px solid var(--line);font-weight:450}
th:first-child{text-align:left}
thead th{color:var(--muted);font-size:12px}
td{white-space:nowrap}
.chosen{background:#f0f8fa}
.picked,.best{display:inline-flex;gap:5px;align-items:center;margin-left:9px;color:#007369;font-size:12px;font-weight:550}
.best{color:#6952b6}
.rationale{margin-top:12px;padding-left:14px;border-left:3px solid #b9c8f4}
.rationale>b{color:var(--ink)}
</style>
