<script setup lang="ts">
import {computed} from 'vue'
import {t} from '../i18n'
import {gainUnit,signedMeasurement} from './studyResults'

const props=defineProps<{folds:number[],target?:number,unit:string}>()
const chart=computed(()=>{
  const rows=props.folds.flatMap((value,i)=>Number.isFinite(value)
    ?[{value,label:t(`第 ${i+1} 折`,`Fold ${i+1}`,`Pli ${i+1}`),test:false}]:[])
  if(!rows.length)return
  if(props.target!=null&&Number.isFinite(props.target))
    rows.push({value:props.target,label:t('测试集','Test','Test'),test:true})
  // All bars share a zero and a scale, including the held-out result.
  const values=rows.map(row=>row.value)
  const low=Math.min(0,...values),span=Math.max(0,...values)-low||1
  const percent=(n:number)=>n/span*100+'%'
  return {
    zero:percent(-low),
    rows:rows.map(row=>({...row,left:percent(Math.min(0,row.value)-low),width:percent(Math.abs(row.value))}))
  }
})
</script>
<template>
 <figure v-if="chart" class="brief-plot">
  <figcaption>{{t('改善量','Gain','Gain')}}<span v-if="unit"> · {{gainUnit(unit)}}</span></figcaption>
  <div class="plot-body" :style="{'--zero':chart.zero}">
   <div v-for="row in chart.rows" :key="row.label" class="plot-entry" :class="{test:row.test,loss:row.value<0,flat:!row.value}">
    <span>{{row.label}}</span>
    <span class="plot-axis" aria-hidden="true"><i :style="{left:row.left,width:row.width}"/></span>
    <b :title="String(row.value)">{{signedMeasurement(row.value)}}</b>
   </div>
  </div>
 </figure>
</template>
<style scoped>
.brief-plot{margin:0;min-width:0;font-size:13px;line-height:1.45;font-variant-numeric:tabular-nums}
figcaption{font-weight:600;color:var(--text);margin-bottom:6px}
figcaption span,.plot-entry{color:var(--muted);font-weight:400}
.plot-body{max-height:125px;overflow:auto;overscroll-behavior:contain}
.plot-entry{--ink:#087970;display:grid;align-items:center;grid-template-columns:3.5em minmax(0,1fr) 5em;gap:7px;min-height:26px}
.plot-entry.loss{--ink:#6553b6}
.plot-entry.flat{--ink:var(--muted)}
.plot-entry b{text-align:right;color:var(--ink);font-weight:550;overflow-wrap:anywhere}
.plot-entry.test{position:sticky;bottom:0;color:var(--text);font-weight:600;border-top:1px solid var(--line);margin-top:4px;padding-top:5px;background:var(--panel,#fff)}
.plot-axis{position:relative;height:7px;border-radius:2px;background:#eaf0f6}
.plot-axis i{position:absolute;height:100%;background:var(--ink);border-radius:2px;opacity:.82}
.plot-axis::after{content:'';position:absolute;left:var(--zero);top:-3px;bottom:-3px;width:1px;background:#95a6bd}
.test .plot-axis i{opacity:1}
@container journal (min-height:425px) and (min-width:735px){
 .brief-plot{font-size:14px}
 .plot-body{max-height:166px}
 .plot-entry{min-height:34px}
 .plot-axis{height:9px}
}
html[data-dual="true"] .plot-entry{grid-template-columns:4.8em minmax(0,1fr) 5em}
</style>
