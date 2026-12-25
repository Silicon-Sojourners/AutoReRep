<script setup lang="ts">
import {computed,onMounted,ref,shallowRef} from 'vue'
import {Segmented,Spin,Switch} from 'ant-design-vue'
import {BarChartOutlined} from '@ant-design/icons-vue'
import {api} from '../api'
import {locale,t} from '../i18n'
import {decimal,measure,pairedLosses,scoreName,signed,type Comparator,type Observations} from './model'
const props=defineProps<{run:string,trial:string,n:number,metric?:string}>()
const observations=shallowRef<Observations>()
const waiting=ref(true)
const issue=ref('')
const against=ref<Comparator>('baseline'),sorted=ref(true)
const options=computed(()=>['baseline','control','reference'].map(value=>({value,label:scoreName(value)})))
const distribution=computed(()=>observations.value&&pairedLosses(observations.value,against.value,sorted.value))
const label=computed(()=>observations.value?.task==='geometry'?t('查询点','Query','Requête'):t('样本','Observation','Observation'))
const percent=(n:number)=> (n/props.n).toLocaleString(locale(),{style:'percent',maximumFractionDigits:1})
const index=ref(0)
const position=computed(()=>distribution.value?.points.findIndex(p=>p.index===index.value)??0)
const selected=computed(()=>distribution.value?.points[position.value])
const readout=computed(()=>selected.value&&label.value+' '+(selected.value.index+1)+' · Δ '+signed(selected.value.delta))
const bars=computed(()=>{
 const d=distribution.value
 const path={better:'',worse:'',flat:''}
 if(d)d.points.forEach((point,i)=>{
   const key=point.delta>0?'better':point.delta<0?'worse':'flat'
   path[key]+='M'+(i+.5)+' 0V'+(d.max?(-point.delta/d.max).toFixed(6):0)
 })
 return path
})
function select(position:number){
 const point=distribution.value?.points[Math.max(0,Math.min(props.n-1,position))]
 if(point)index.value=point.index
}
function inspect(e:PointerEvent){
 const {left,width}=(e.currentTarget as HTMLElement).getBoundingClientRect()
 select(Math.floor(props.n*(e.clientX-left)/width))
}
onMounted(async()=>{
 try{
  const raw=await api.observations(props.run,props.trial)
  if(raw?.arms?.candidate?.length===props.n&&raw.metric===props.metric)observations.value=raw
 }catch(error){if(error instanceof Error&&!['Not Found','Failed to fetch'].includes(error.message))issue.value=error.message}
 finally{waiting.value=false}
})
</script>
<template>
 <section class="panel ol-body ol-observed">
  <div class="row">
   <h3><BarChartOutlined/>{{t('逐例损失差','Paired differences','Écarts appariés')}}</h3>
   <div class="grow"/>
   <span v-if="distribution" class="small-note">{{measure(metric)}} · n = {{n}}</span>
  </div>
  <Spin v-if="waiting" size="small"/>
  <p v-else-if="!distribution" class="ol-help">{{issue||t('暂时无法读取逐例损失，可在实验文件中核查原始输出。','Per-observation losses unavailable. Inspect the raw experiment files.','Pertes individuelles indisponibles. Consultez les fichiers bruts.')}}</p>
  <template v-else>
   <p class="ol-help">{{t('逐项计算参照损失减候选损失，正值表示候选更好。仅作描述，不参与判定。','Comparator minus candidate. A positive value favors the candidate. Descriptive only.','Témoin moins candidat. Une valeur positive favorise le candidat. À titre descriptif.')}}</p>
   <Segmented v-model:value="against" :options="options" block/>
   <div class="ol-totals">
    <span class="better">{{t('更好','Better','Mieux')}} <b>{{distribution.better}} · {{percent(distribution.better)}}</b></span>
    <span>{{t('相同','Tied','Égal')}} <b>{{distribution.equal}} · {{percent(distribution.equal)}}</b></span>
    <span class="worse">{{t('更差','Worse','Moins bien')}} <b>{{distribution.worse}} · {{percent(distribution.worse)}}</b></span>
   </div>
   <div class="ol-pairs">
    <div class="ol-scale"><span>{{distribution.max?signed(distribution.max):''}}</span><span>0</span><span>{{distribution.max?decimal(-distribution.max):''}}</span></div>
    <div class="ol-plot" role="slider" tabindex="0" :aria-label="label" :aria-valuetext="readout" :aria-valuemin="1" :aria-valuemax="n" :aria-valuenow="position+1"
      @keydown.left.prevent="select(position-1)" @keydown.right.prevent="select(position+1)" @keydown.home.prevent="select(0)" @keydown.end.prevent="select(n-1)"
      @pointermove="inspect" @pointerdown="inspect">
     <svg :viewBox="'0 -1.07 '+n+' 2.14'" preserveAspectRatio="none" aria-hidden="true">
      <path v-for="(path,key) of bars" :key="key" :d="path" :class="key" stroke="currentColor" :stroke-width="n>120?1:.78" fill="none"/>
     </svg>
     <i :style="{left:(position+.5)/n*100+'%'}"/>
    </div>
   </div>
   <div v-if="selected" class="ol-detail">
    <b>{{label}} {{selected.index+1}}</b>
    <span>{{scoreName('candidate')}} <b>{{decimal(selected.loss)}}</b></span>
    <span>{{scoreName(against)}} <b>{{decimal(selected.other)}}</b></span>
    <strong :class="selected.delta>0?'better':selected.delta<0?'worse':''">Δ {{signed(selected.delta)}}</strong>
   </div>
   <div class="row ol-display">
    <span>{{t('指向图表或按 ← → 查看','Hover or use ← →','Survol ou touches ← →')}}</span>
    <div class="grow"/>
    <span>{{t('按差值排序','Sort by difference','Trier par écart')}}</span>
    <Switch v-model:checked="sorted" size="small" :aria-label="t('按差值排序','Sort by difference','Trier par écart')"/>
   </div>
  </template>
 </section>
</template>
<style scoped>
.ol-observed .row,.ol-detail,.ol-totals{flex-wrap:wrap}
.ol-observed .ant-segmented{width:100%;margin:8px 0}
.ol-observed :deep(.ant-segmented-item-label){white-space:normal;line-height:1.4;padding:6px 4px;font-size:13px}
.ol-detail,.ol-totals,.ol-display{font-size:13px;color:var(--muted);line-height:1.55;font-variant-numeric:tabular-nums}
.ol-detail,.ol-totals{display:flex;gap:5px 14px;align-items:center;justify-content:space-between}
.ol-totals{margin:7px 0 17px}
.ol-totals b{font-weight:600}
.better{color:#07876e}.worse{color:#c25740}
.ol-pairs{display:flex;gap:10px;height:152px}
.ol-scale{display:flex;flex-direction:column;align-items:flex-end;justify-content:space-between;font-size:11px;font-variant-numeric:tabular-nums;color:var(--muted);min-width:35px}
.ol-plot{position:relative;flex:1;min-width:0;cursor:crosshair;background:linear-gradient(#f3faf9 50%,#fff7f5 50%);border-radius:5px}
.ol-plot:before{position:absolute;content:"";left:0;top:50%;right:0;height:1px;background:#93a3bd}
.ol-plot svg{width:100%;height:100%;position:relative}
.ol-plot i{position:absolute;top:0;bottom:0;width:2px;transform:translateX(-50%);background:var(--ink);box-shadow:0 0 0 1px #ffffff96}
.ol-detail{background:var(--canvas);padding:9px 12px;border-radius:7px;margin:14px 0 10px}
.ol-detail b{font-weight:550;color:var(--text)}
.ol-display{font-size:12px}
</style>
