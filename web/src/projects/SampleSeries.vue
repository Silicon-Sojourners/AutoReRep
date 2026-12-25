<script setup lang="ts">
import {computed,ref,watch} from 'vue'
import {Segmented,Select,Switch} from 'ant-design-vue'
import {t} from '../i18n'
import {decimal} from '../lab/model'
import {columns,historyMatches,inputColumn,label,line,type SampleRow} from './samples'
const props=defineProps<{row:SampleRow}>()
const variable=ref(0),showHistory=ref(false),cursor=ref(0)
const hidden=ref<string[]>(props.row.arms.specialist?['control','control_reference','confirmation']:[])
const count=computed(()=>props.row.shape[1])
const steps=computed(()=>props.row.shape[0])
const options=computed(()=>Array.from({length:count.value},(_,i)=>({label:label(props.row,i),value:i})))
const hasHistory=computed(()=>historyMatches(props.row))
const past=computed(()=>showHistory.value&&hasHistory.value?props.row.input_shape[0]:0)
const last=computed(()=>past.value+steps.value-1)
watch(past,(now,before)=>cursor.value=Math.max(0,cursor.value+now-before))
watch(count,()=>{variable.value=0;cursor.value=past.value})
const traces=computed(()=>{
 const rows=columns(props.row)
 if(past.value)rows.unshift(inputColumn(props.row))
 return rows.map(item=>({...line(item,count.value,variable.value),start:item.key==='input'?0:past.value}))
})
const isShown=(key:string)=>key==='truth'||!hidden.value.includes(key)
function toggle(key:string){
 hidden.value=isShown(key)?[...hidden.value,key]:hidden.value.filter(k=>k!==key)
}
// A shared vertical domain stays fixed while the user hides traces for comparison.
const limits=computed(()=>{
 let low=Infinity,high=-Infinity
 for(const trace of traces.value)for(const v of trace.values){low=Math.min(low,v);high=Math.max(high,v)}
 const pad=(high-low)*.08||Math.abs(low*.08)||1
 return {lo:low-pad,hi:high+pad}
})
const left=88,right=975,top=17,bottom=272
const x=(i:number)=>left+(right-left)*i/last.value
const y=(n:number)=>top+(bottom-top)*(limits.value.hi-n)/(limits.value.hi-limits.value.lo)
const yticks=computed(()=>Array.from({length:5},(_,i)=>limits.value.lo+(limits.value.hi-limits.value.lo)*i/4))
const xticks=computed(()=>{
 const n=Math.min(8,last.value)
 const ticks=Array.from({length:n+1},(_,i)=>Math.round(i*last.value/n))
 if(past.value>0){
  const nearest=ticks.reduce((a,b)=>Math.abs(a-past.value)<Math.abs(b-past.value)?a:b)
  if(nearest>0&&nearest<last.value)ticks[ticks.indexOf(nearest)]=past.value
 }
 return ticks
})
const paths=computed(()=>traces.value.filter(a=>isShown(a.key)).map(a=>({
 ...a,points:a.values.map((v,i)=>x(i+a.start).toFixed(2)+','+y(v).toFixed(2)).join(' ')
})).sort((a,b)=>Number(['candidate','specialist'].includes(a.key))-Number(['candidate','specialist'].includes(b.key))))
const mae=computed(()=>columns(props.row).filter(c=>['specialist','baseline'].includes(c.key))
 .map(c=>({label:c.label,value:c.values.reduce((sum,y,i)=>sum+Math.abs(y-props.row.truth[i]),0)/c.values.length})))
function inspect(e:PointerEvent){
 const m=(e.currentTarget as SVGSVGElement).getScreenCTM()
 if(!m)return
 const point=new DOMPoint(e.clientX,e.clientY).matrixTransform(m.inverse())
 cursor.value=Math.max(0,Math.min(last.value,Math.round((point.x-left)/(right-left)*last.value)))
}
const step=computed(()=>t('时间步','Step','Pas')+' '+(cursor.value-past.value+1))
</script>

<template>
 <div class="series">
  <header class="row" v-if="count>1||hasHistory">
   <template v-if="count>1">
   <Segmented v-if="options.length<=9&&options.every(o=>o.label.length<=8)" v-model:value="variable" :options="options"/>
   <Select v-else v-model:value="variable" :options="options" show-search option-filter-prop="label" :aria-label="t('变量','Variable','Variable')" style="width:258px"/>
   </template>
   <template v-if="row.arms.specialist&&row.metric==='mae'&&count===1">
    <b>{{t('本例 MAE','Sample MAE','MAE de l’exemple')}}</b>
    <span v-for="v in mae" :key="v.label">{{v.label}} <strong>{{decimal(v.value)}}</strong></span>
   </template>
   <div class="grow"/>
   <label v-if="hasHistory"><Switch v-model:checked="showHistory" size="small"/> {{t('显示历史输入','Show past inputs','Afficher l’historique')}}</label>
  </header>
  <section>
   <div class="row chart-title">
    <h3>{{label(row,variable)}}</h3>
    <span>{{steps}} {{t('步预测','forecast steps','pas de prévision')}}</span>
    <div class="grow"/>
    <strong>{{step}}</strong>
   </div>
   <svg viewBox="0 0 1000 310" role="slider" :aria-label="label(row,variable)" :aria-valuemin="1-past" :aria-valuemax="steps" :aria-valuenow="cursor+1-past"
    tabindex="0" @pointermove="inspect" @keydown.left.prevent="cursor=Math.max(0,cursor-1)" @keydown.right.prevent="cursor=Math.min(last,cursor+1)" @keydown.home.prevent="cursor=0" @keydown.end.prevent="cursor=last">
    <rect v-if="past" :x="left" :y="top" :width="x(past-.5)-left" :height="bottom-top" fill="#f3f6fb"/>
    <g v-for="tick in yticks" :key="tick">
     <line :x1="left" :x2="right" :y1="y(tick)" :y2="y(tick)" stroke="#e1e8f1"/>
     <text :x="left-12" :y="y(tick)+4" text-anchor="end">{{decimal(tick)}}</text>
    </g>
    <text v-for="i in xticks" :key="i" :x="x(i)" y="296" text-anchor="middle">{{i-past+1}}</text>
    <polyline v-for="a in paths" :key="a.key" :points="a.points" fill="none" :stroke="a.color" stroke-linejoin="round"
      stroke-linecap="round" :stroke-width="['candidate','specialist','truth'].includes(a.key)?3:2" :opacity="['candidate','specialist','truth'].includes(a.key)?1:.82"/>
    <line :x1="x(cursor)" :x2="x(cursor)" :y1="top" :y2="bottom" stroke="#879ab1" stroke-width="1.6"/>
    <template v-for="a in paths" :key="a.key">
     <circle v-if="a.values[cursor-a.start]!=null" :cx="x(cursor)" :cy="y(a.values[cursor-a.start])" r="4.8" :fill="a.color" stroke="white" stroke-width="1.8"/>
    </template>
   </svg>
   <div class="legend">
    <button v-for="a in traces" :key="a.key" :disabled="['truth','input'].includes(a.key)" :aria-pressed="isShown(a.key)" @click="toggle(a.key)">
      <span><i :style="{background:a.color}"/>{{a.label}}</span>
      <strong>{{decimal(a.values[cursor-a.start])}}</strong>
    </button>
   </div>
  </section>
  <p>{{t('悬停或用方向键查看逐点读数。点击图例可隐藏对应预测。','Hover or use arrow keys for values. Select a legend entry to hide a prediction.','Survolez la courbe ou utilisez les flèches. Cliquez sur la légende pour masquer une prévision.')}}</p>
 </div>
</template>

<style scoped>
.series{font-size:13px;color:var(--muted)}
header{flex-wrap:wrap;margin-bottom:15px}
label{display:flex;align-items:center;gap:8px}
section{border:1px solid var(--line);border-radius:12px;padding:15px 18px}
.chart-title{gap:12px;padding:0 4px 4px;flex-wrap:wrap}
.chart-title h3{overflow-wrap:anywhere}
svg{display:block;width:100%;max-height:36vh;cursor:crosshair;outline-offset:2px;margin-block:8px}
svg:focus-visible{outline:2px solid var(--accent);border-radius:6px}
svg text{font-size:13px;fill:#687e95}
.legend{display:flex;flex-wrap:wrap;align-items:stretch;gap:4px;padding-top:12px;border-top:1px solid var(--line)}
.legend button{flex:1;border-radius:8px;padding:6px 9px;min-width:124px;display:flex;flex-direction:column;justify-content:space-between;gap:4px}
.legend button[aria-pressed=false]{opacity:.5;text-decoration:line-through}
.legend button:enabled:hover{background:var(--canvas)}
.legend span{display:flex;gap:7px;align-items:center;font-size:13px;color:var(--text);line-height:1.4}
.legend i{width:10px;height:10px;border-radius:50%;flex-shrink:0}
.legend strong{font-size:17px;font-weight:550;padding-left:17px}
p{font-size:13px;color:var(--muted);margin:9px 1px}
</style>
