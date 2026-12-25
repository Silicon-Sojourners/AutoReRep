<script setup lang="ts">
import {computed} from 'vue'
import {decimal,type LabAudit} from './model'
import {t} from '../i18n'
import {accuracy,roleNames,percentagePoints} from './calibration'
const props=defineProps<{audit:LabAudit,full?:boolean}>()
const rows=computed(()=>(['baseline','control','candidate'] as const).map(key=>({
 key,title:roleNames()[key],loss:props.audit.scores?.[key],top1:props.audit.top1?.[key]
})))
const control=computed(()=>props.audit.comparisons?.find(c=>c.against==='control'))
</script>
<template>
 <div class="calibration" :class="{full}">
  <table>
   <thead><tr>
    <th scope="col">{{full?t('同一检查点','Fixed weights','Poids fixes'):'n = '+audit.n}}</th>
    <th scope="col">{{t('对数损失','Log loss','Perte log')}} ↓</th>
    <th scope="col">Top-1 ↑</th>
   </tr></thead>
   <tbody>
    <tr v-for="row in rows" :key="row.key" :class="'score-'+row.key">
     <th scope="row">{{row.title}}</th>
     <td :title="String(row.loss??'')"><b>{{decimal(row.loss)}}</b></td>
     <td>{{accuracy(row.top1)}}</td>
    </tr>
    <tr v-if="full&&audit.scores?.reference!=null" class="reference">
      <th scope="row">{{t('平台参照','Reference','Référence')}}</th>
      <td>{{decimal(audit.scores.reference)}}</td><td>—</td>
    </tr>
   </tbody>
  </table>
  <p v-if="full&&control">{{t('相对未校准双视图，对数损失优势','Log-loss gain over raw two-view scores','Gain sur les deux vues non calibrées')}} <strong>{{decimal(control.delta)}}</strong> · 95% {{t('联合区间','joint interval','intervalle simultané')}} [{{decimal(control.low)}}, {{decimal(control.high)}}]</p>
  <p>{{t('相对未校准双视图，Top-1 变化','Top-1 vs raw two-view','Top-1 vs deux vues brutes')}} <strong>{{percentagePoints(audit.top1)}}</strong>{{full?t('。准确率只作描述，判定采用对数损失。','. Accuracy is descriptive. Log loss determines the verdict.','. La précision est descriptive. La décision repose sur la perte log.'):''}}</p>
 </div>
</template>
<style scoped>
.calibration{margin:8px 0 0;color:var(--text);line-height:1.5;font-size:13px;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%}
td,th{text-align:right;font-weight:400;padding:6px 4px}
th:first-child{text-align:left}
thead th{font-size:12px;color:var(--muted);border-bottom:1px solid var(--line)}
.score-candidate{background:var(--soft)}
.score-candidate b,.score-candidate th{color:var(--tint);font-weight:600}
.reference{color:var(--muted)}
p{font-size:12px;line-height:1.6;margin:8px 0 0;color:var(--muted)}
.full p{font-size:13px}
.full td,.full th{padding:8px 9px}
@media(max-width:1250px){.calibration:not(.full){font-size:12px}}
</style>
