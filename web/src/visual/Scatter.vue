<script setup lang="ts">
import { computed,onBeforeUnmount,onMounted,ref,watch } from 'vue'
import {t as translate} from '../i18n'
import {color,pointBounds,number,type Point} from './model'

const props=defineProps<{points:Point[],labels:string[],sampleId?:number,after?:Point[],blend?:number,pc1?:string,pc2?:string,scope?:'fit'}>()
const emit=defineEmits<{inspect:[id:number]}>()
const plane=ref<HTMLDivElement>()
const size=ref(560)
const observe=new ResizeObserver(([entry])=>{size.value=entry.contentRect.width})
onMounted(()=>{if(plane.value)observe.observe(plane.value)})
onBeforeUnmount(()=>observe.disconnect())
const active=ref<number>()
const hovered=ref<number>()
const destination=computed(()=>new Map(props.after?.map(p=>[p[3],p])))
const chart=computed(()=>{
  const w=Math.max(280,size.value)
  const h=330
  const left=58, right=w-24, top=18, bottom=h-44
  const bounds=pointBounds(props.points,props.after)
  const ratio=Math.min((right-left-24)/bounds.w,(bottom-top-20)/bounds.h)
  const x=(v:number)=>(v-bounds.cx)*ratio+(right+left)/2
  const y=(v:number)=>(bounds.cy-v)*ratio+(top+bottom)/2
  const tick=(v:number)=>Math.abs(v)>=10000||Math.abs(v)>0&&Math.abs(v)<.01?v.toExponential(1):number(v)
  const span=Math.min((right-left),(bottom-top))/ratio/4
  const magnitude=Math.pow(10,Math.floor(Math.log10(span)))
  const step=Math.ceil(span/magnitude)*magnitude
  const ticks=(low:number,high:number,fn:(v:number)=>number)=>{
    const items=[]
    for(let i=Math.ceil(low/step);i<=Math.floor(high/step);i++)items.push({at:fn(i*step),text:tick(i*step),axis:!i})
    return items
  }
  const xs=ticks(bounds.cx-(right-left)/2/ratio,bounds.cx+(right-left)/2/ratio,x)
  const ys=ticks(bounds.cy-(bottom-top)/2/ratio,bounds.cy+(bottom-top)/2/ratio,y)
  const dots=props.points.map(p=>{
    const next=destination.value.get(p[3])||p
    const t=props.blend??0
    return {id:p[3],label:p[2],ox:x(p[0]),oy:y(p[1]),cx:x(p[0]+t*(next[0]-p[0])),cy:y(p[1]+t*(next[1]-p[1]))}
  })
  return {w,h,left,right,top,bottom,xs,ys,dots}
})
const selected=computed(()=>chart.value.dots.find(d=>d.id===(hovered.value??(active.value==null?props.sampleId:undefined))))
const classes=computed(()=>Array.from(new Set(props.points.map(p=>p[2]))).sort((a,b)=>a-b))
function highlight(label:number){active.value=active.value===label?undefined:label}
watch(()=>props.points,()=>{if(active.value!=null&&!classes.value.includes(active.value))active.value=undefined;hovered.value=undefined})
</script>
<template>
 <div class="cloud-plot">
  <div class="plane" ref="plane" @mouseleave="hovered=undefined">
   <svg width="100%" :height="chart.h" :viewBox="'0 0 '+chart.w+' '+chart.h" role="img" :aria-label="points.length+' · '+(scope==='fit'?translate('拟合区主成分图','Fit PCA','ACP d’entraînement'):translate('诊断区主成分图','Diagnostic PCA','ACP de diagnostic'))">
    <rect :x="chart.left" :width="chart.right-chart.left" :y="chart.top" :height="chart.bottom-chart.top" rx="5" fill="#fbfcff"/>
    <g v-for="t in chart.xs" :key="t.at">
     <line :x1="t.at" :x2="t.at" :y1="chart.top" :y2="chart.bottom" :stroke="t.axis?'#cad6e8':'#ebeff6'" :stroke-width="t.axis?1.7:1.15"/>
     <text :x="t.at" :y="chart.bottom+17" text-anchor="middle">{{t.text}}</text>
    </g>
    <g v-for="t in chart.ys" :key="t.at">
     <line :y1="t.at" :y2="t.at" :x1="chart.left" :x2="chart.right" :stroke="t.axis?'#cad6e8':'#ebeff6'" :stroke-width="t.axis?1.7:1.15"/>
     <text :x="chart.left-6" :y="t.at+4" text-anchor="end">{{t.text}}</text>
    </g>
    <text :x="(chart.left+chart.right)/2" :y="chart.h-5" text-anchor="middle" class="axis-label">{{pc1||'PC1'}}</text>
    <text :transform="'translate(12 '+(chart.top+chart.bottom)/2+') rotate(-90)'" text-anchor="middle" class="axis-label">{{pc2||'PC2'}}</text>
    <g v-if="after&&blend" opacity=".6" pointer-events="none">
     <template v-for="d in chart.dots" :key="d.id">
      <line v-if="(active!=null&&d.label===active)||d.id===hovered" :x1="d.ox" :x2="d.cx" :y1="d.oy" :y2="d.cy" :stroke="color(d.label)" stroke-width="3.5"/>
     </template>
    </g>
    <circle v-for="d in chart.dots" :key="d.id" :cx="d.cx" :cy="d.cy" :r="hovered===d.id?6:4.2" :fill="color(d.label)"
     :opacity="active!=null&&d.label!==active?.08:.84" stroke="white" stroke-width=".75"
     :style="{pointerEvents:active!=null&&d.label!==active?'none':'auto'}"
     @mouseenter="hovered=d.id" @mouseleave="hovered=undefined" @click="emit('inspect',d.id)"/>
    <ellipse v-if="selected" :cx="selected.cx" :cy="selected.cy" rx="9" ry="9" stroke="var(--vl-ink)" stroke-width="1.7" fill="none" pointer-events="none"/>
   </svg>
   <div v-if="selected" class="hint" :style="{left:Math.min(chart.w-166,selected.cx+14)+'px',top:Math.max(4,selected.cy-54)+'px'}">
    <b>{{translate('样本','Sample','Exemple')}} #{{selected.id}}</b><span v-if="labels.length">{{translate('类别','Class','Classe')}} {{labels[selected.label]??selected.label}}</span>
    <small v-if="scope!=='fit'">{{translate('点击查看概率分布','Select to see probabilities','Sélectionnez pour voir les probabilités')}}</small>
   </div>
  </div>
  <div class="legend" v-if="labels.length" :aria-label="translate('高亮指定类别','Highlight class','Mettre en évidence une classe')">
   <button type="button" :aria-pressed="active==null" @click="active=undefined">{{translate('全部','All','Tous')}}</button>
   <button v-for="c in classes" :key="c" type="button" :aria-pressed="active===c" @click="highlight(c)" :title="labels[c]">
    <i :style="{background:color(c)}"/><span>{{labels[c]??c}}</span>
   </button>
  </div>
 </div>
</template>
<style scoped>
.plane{position:relative;min-width:0}
svg{display:block;overflow:visible}
text{font-size:11px;fill:#718299;font-variant-numeric:tabular-nums}
.axis-label{font-weight:500;font-size:12px;fill:#506784}
circle{cursor:pointer;transition:opacity .18s}
.hint{position:absolute;display:grid;gap:2px;pointer-events:none;z-index:1;background:#172847f2;border-radius:8px;padding:9px 14px;color:#e7efff;font-size:12px;max-width:160px;overflow-wrap:anywhere;box-shadow:0 4px 10px #334d761a}
.hint b{color:#fff}.hint small{font-size:11px;color:#bacbea}
.legend{display:flex;flex-wrap:wrap;gap:3px;justify-content:center;padding-top:11px;max-height:88px;overflow:auto}
.legend button{font-size:12px;color:#516684;border-radius:5px;display:flex;align-items:center;gap:5px;padding:3px 7px;min-width:0}
.legend button span{max-width:160px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.legend button:hover,.legend button[aria-pressed=true]{background:#edf3ff;color:#2d51cd}
.legend i{border-radius:50%;width:9px;height:9px;flex-shrink:0}
</style>
