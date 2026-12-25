<script setup lang="ts">
import {computed,ref} from 'vue'
import {Segmented} from 'ant-design-vue'
import {CheckCircleFilled,InfoCircleFilled,ProfileOutlined} from '@ant-design/icons-vue'
import {decimal,measure,scoreName,signed,type Comparator,type LabAudit} from './model'
import {t} from '../i18n'
const props=defineProps<{audit:LabAudit}>()
const arms=computed(()=>props.audit.by_arm??props.audit.metrics)
const against=ref<Comparator>('baseline')
const choices=computed(()=>(['baseline','control','reference'] as const)
 .filter(key=>arms.value?.[key]).map(key=>({value:key,label:scoreName(key)})))
const selected=computed(()=>choices.value.find(c=>c.value===against.value)?.value??choices.value[0]?.value)
const rows=computed(()=>{
 const candidate=arms.value?.candidate
 if(!candidate||!selected.value)return []
 const other=arms.value?.[selected.value]
 return Object.keys(candidate).sort((a,b)=>Number(b===props.audit.metric)-Number(a===props.audit.metric)).map(key=>{
  const specified=key===props.audit.metric?props.audit.higher_is_better:undefined
  const higher=specified??!['mae','rmse','peak_mae','log_loss','brier','error_rate','mse','lpips'].includes(key)
  const value=other?.[key]
  const delta=value!=null&&Number.isFinite(value)&&Number.isFinite(candidate[key])?(candidate[key]-value)*(higher?1:-1):null
  return {key,higher,base:value,candidate:candidate[key],delta}
 })
})
</script>
<template>
 <section v-if="rows.length" class="native-metrics">
  <h3><ProfileOutlined/>{{t('任务指标','Task metrics','Mesures de la tâche')}} <small v-if="audit.n_groups">{{audit.n_groups}} {{t('独立组','groups','groupes')}}</small></h3>
  <aside v-if="audit.goal_progress">
   <div>{{t('目标进度','Goal progress','Progression')}} · {{measure(audit.goal_progress.metric)}}
    <b>{{audit.goal_progress.estimate!=null?signed(audit.goal_progress.estimate):'—'}} / {{decimal(audit.goal_progress.target)}} {{audit.goal_progress.unit}}</b>
   </div>
   <p>{{t('相对最强对照','Against strongest comparator','Face au meilleur témoin')}} · {{scoreName(audit.goal_progress.against)}} · {{t('这里只比较点估计，正式判定见联合区间。','Point estimates only. See the intervals for formal evidence.','Estimations ponctuelles. Vérifiez les intervalles pour la décision.')}}</p>
  </aside>
  <Segmented size="small" :options="choices" :value="selected" @change="against=$event as Comparator" block/>
  <table>
   <thead><tr><th>{{t('指标','Measure','Mesure')}}</th><th>{{scoreName(selected)}}</th><th>{{t('候选','Candidate','Candidat')}}</th><th>{{t('优势','Gain','Gain')}}</th></tr></thead>
   <tbody>
    <tr v-for="row in rows" :key="row.key" :class="{primary:row.key===audit.metric}">
     <th :title="row.key">{{measure(row.key)}} {{row.higher?'↑':'↓'}}</th>
     <td>{{decimal(row.base)}}</td>
     <td>{{decimal(row.candidate)}}</td>
     <td :class="{better:row.delta!=null&&row.delta>0,worse:row.delta!=null&&row.delta<0}">{{row.delta!=null?signed(row.delta):'—'}}</td>
    </tr>
   </tbody>
  </table>
  <p>{{t('箭头标明优化方向。正值表示改善，着色行是主指标。','Arrows show the desired direction. Positive gains favor the candidate. The primary metric is highlighted.','Les flèches indiquent le sens souhaité. Le critère principal est surligné. Gain positif en faveur du candidat.')}}</p>
  <template v-if="audit.guards?.length">
   <h4>{{t('相对基线的退化约束','Limits vs baseline','Limites par rapport à la base')}}</h4>
   <div v-for="g in audit.guards" :key="g.metric" class="guard">
    <CheckCircleFilled class="better" v-if="g.passed"/><InfoCircleFilled v-else class="worse"/>
    <div><b>{{measure(g.metric)}} · {{g.passed?t('通过','Passed','Validée'):t('未通过','Not passed','Non validée')}}</b>
     <small>{{t('优势下界','Lower bound','Borne inférieure')}} {{decimal(g.low)}} {{g.passed?'≥':'&lt;'}} {{decimal(-g.max_drop)}}</small></div>
   </div>
  </template>
 </section>
</template>
<style scoped>
.native-metrics{font-size:13px;margin-top:18px;border-top:1px solid var(--line);padding-top:18px;min-width:0}
aside{padding:12px 14px;background:var(--canvas);border-radius:9px;margin-bottom:14px}
aside div{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px}
aside b{font-size:16px;color:var(--tint)}
aside p{margin-top:2px}
h3{font-size:15px;margin-bottom:14px}
h3 small{margin-left:auto;font-weight:400}
.native-metrics :deep(.ant-segmented-item-label){white-space:normal;line-height:1.45;padding:4px}
table{width:100%;border-collapse:collapse;line-height:1.5;text-align:right;font-variant-numeric:tabular-nums;margin:12px 0;overflow-wrap:anywhere}
th,td{padding:9px 6px;border-bottom:1px solid var(--line)}
th{font-weight:500;color:var(--text)}
th:first-child{text-align:left}
thead th,small,p{font-size:12px;color:var(--muted)}
.primary{background:var(--soft)}
.primary th{color:var(--tint)}
.better{color:#067963}
.worse{color:#b04836}
h4{margin:16px 0 8px;font-size:14px}
.guard{display:flex;align-items:baseline;gap:8px;margin:7px 0}
.guard small{display:block}
</style>
