<script setup lang="ts">
import {computed,ref,onMounted,onBeforeUnmount} from 'vue'
import {t} from '../i18n'
import {number,color,type Layer,type VisualData} from './model'
import {channels} from './space'
const props=defineProps<{layer:Layer,method?:VisualData['method'],sampleId:number,active?:number,labels:string[]}>()
const emit=defineEmits<{choose:[id:number]}>()
const root=ref<HTMLElement>()
const w=ref(640),h=ref(340)
const resize=new ResizeObserver(([entry])=>{
 w.value=Math.max(280,entry.contentRect.width)
 h.value=entry.contentRect.height
})
onMounted(()=>{if(root.value)resize.observe(root.value)})
onBeforeUnmount(()=>resize.disconnect())
const axes=computed(()=>channels(props.layer,props.method??undefined))
const hover=ref<number>()
const probe=ref<number>()
const chart=computed(()=>{
 const left=37,right=w.value-left,top=37,bottom=h.value-58
 const gap=(right-left)/(axes.value.length-1)
 const items=axes.value.map((axis,i)=>{
  const x=left+i*gap
  const y=(v:number)=>bottom-axis.fraction(v)*(bottom-top)
  return {...axis,x,y}
 })
 const rows=props.layer.points.map((p,j)=>{
  const points=items.map(a=>[a.x,a.y(a.values[j])])
  const path=points.map(v=>v.join(',')).join(' ')
  const paired=props.method?items.map(a=>a.x+','+a.y(a.paired![j])).join(' '):undefined
  return {j,id:p[3],label:p[2],path,paired}
 })
 return {items,rows,top,bottom,gap}
})
const featured=computed(()=>chart.value.rows.find(r=>r.id===(hover.value??props.sampleId)))
const current=computed(()=>probe.value==null?null:chart.value.items[probe.value])
const axisText=(n:number)=>Math.abs(n)>=1000? n.toExponential(0):String(Number(n.toPrecision(chart.value.gap>57?3:2)))
function point(event:PointerEvent){
 const x=event.clientX-(event.currentTarget as SVGElement).getBoundingClientRect().left
 const {items,gap}=chart.value
 probe.value=Math.max(0,Math.min(items.length-1,Math.round((x-items[0].x)/gap)))
}
</script>
<template>
 <div class="parallel" ref="root">
  <svg :width="w" :height="h" :viewBox="'0 0 '+w+' '+h" @pointermove="point" @pointerleave="probe=undefined;hover=undefined"
   role="img" :aria-label="t('高维通道平行坐标','Parallel coordinates','Coordonnées parallèles')">
   <g v-for="(a,i) in chart.items" :key="a.id" text-anchor="middle">
    <rect v-if="probe===i" :x="a.x-12" :y="chart.top" width="24" :height="chart.bottom-chart.top" rx="4" fill="var(--soft)"/>
    <line :x1="a.x" :x2="a.x" :y1="chart.top" :y2="chart.bottom" :stroke="probe===i?'var(--accent)':'#bfd0e6'" stroke-width="1.8"/>
    <g v-if="chart.gap>44 || i%2===0">
     <text :x="a.x" :y="chart.top-10">{{axisText(a.hi)}}</text>
     <text :x="a.x" :y="chart.bottom+16">{{axisText(a.lo)}}</text>
    </g>
    <text :x="a.x" :y="chart.bottom+35+(chart.gap<40&&i%2?14:0)" class="channel">{{a.id+1}}</text>
   </g>
   <polyline v-for="r in chart.rows" :key="r.id" :points="r.path" :stroke="color(r.label)" stroke-width="1.7"
     :opacity="active==null?.085:active===r.label?.38:.014" :style="{pointerEvents:active==null||r.label===active?'stroke':'none'}"
     @pointerenter="hover=r.id" @pointerleave="hover=undefined" @click="emit('choose',r.id)"/>
   <g v-if="featured" pointer-events="none">
    <polyline :points="featured.path" stroke="white" stroke-width="6"/>
    <polyline :points="featured.path" stroke="#173768" stroke-width="3.3"/>
    <polyline v-if="featured.paired" :points="featured.paired" stroke="#e16a26" stroke-width="3.2"/>
    <g v-for="a in chart.items" :key="a.id">
     <circle :cx="a.x" :cy="a.y(a.values[featured.j])" r="4.5" fill="#173768" stroke="white" stroke-width="1.5"/>
     <rect v-if="a.paired" :x="a.x-4" :y="a.y(a.paired[featured.j])-4" width="8" height="8" rx="1" fill="#e16a26" stroke="white" stroke-width="1.2"/>
    </g>
   </g>
  </svg>
  <div v-if="featured&&current" class="channel-value" :style="{left:Math.max(6,Math.min(w-194,current.x+12))+'px'}">
    <b>#{{featured.id}} · {{labels[featured.label]}} · {{t('通道','Channel','Axe')}} {{current.id+1}}</b>
    <span>{{number(current.values[featured.j])}} <template v-if="current.paired"> → {{number(current.paired[featured.j])}}</template></span>
    <small>{{number(current.lo)}} – {{number(current.hi)}}</small>
  </div>
 </div>
</template>
<style scoped>
.parallel{height:clamp(310px,36vh,470px);position:relative;overflow:hidden}
svg{display:block}
polyline{fill:none;stroke-linejoin:round;cursor:pointer}
text{font-size:11px;fill:#677b99}
.channel{font-size:12px;fill:#29446a;font-weight:600}
.channel-value{position:absolute;top:38%;background:#15294aed;display:grid;gap:4px;color:white;font-size:12px;padding:9px 13px;border-radius:8px;pointer-events:none;max-width:188px;overflow-wrap:anywhere}
.channel-value small{font-size:11px;color:#d7e0f0}
</style>
