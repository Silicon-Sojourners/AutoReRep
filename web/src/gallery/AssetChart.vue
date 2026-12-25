<script setup lang="ts">
import {computed,ref,watchEffect} from 'vue'
import {Slider} from 'ant-design-vue'
import {decimal} from '../lab/model'
import {colors,traces,type Asset,type Panel} from './model'
import {t} from '../i18n'
const props=defineProps<{asset:Asset,panel:Panel,large?:boolean}>()
const tracesData=computed(()=>traces(props.asset.values,props.panel.domain))
const probability=computed(()=>props.panel.domain?.[0]===0&&props.panel.domain[1]===1&&tracesData.value?.lo===0&&tracesData.value.hi===1)
const linePaths=computed(()=>{
 const data=tracesData.value
 if(!data||props.panel.kind!=='series')return []
 const span=data.hi-data.lo
 return data.lines.map(row=>row.map((v,i)=>[row.length===1?120:+(10+220*i/(row.length-1)).toFixed(3),span?+(100-88*(v-data.lo)/span).toFixed(3):56]))
})
const curves=computed(()=>linePaths.value.map(row=>row.join(' ')))
const cursor=ref(0)
const aligned=computed(()=>props.large&&linePaths.value[0]?.length>1&&linePaths.value.every(row=>row.length===linePaths.value[0].length))
function inspect(e:PointerEvent){
 if(!aligned.value)return
 const matrix=(e.currentTarget as SVGSVGElement).getScreenCTM()
 if(!matrix)return
 const {x}=new DOMPoint(e.clientX,e.clientY).matrixTransform(matrix.inverse())
 cursor.value=Math.round(Math.min(1,Math.max(0,(x-10)/220))*(linePaths.value[0].length-1))
}
const bars=computed(()=>{
 const data=tracesData.value
 if(!data||props.panel.kind!=='bars')return []
 const lo=Math.min(data.lo,0),span=Math.max(data.hi,0)-lo||1
 return data.lines[0].map((v,i)=>({v,name:props.asset.labels?.[i]??String(i+1),left:(Math.min(v,0)-lo)*100/span,width:Math.abs(v)*100/span}))
})
const canvas=ref<HTMLCanvasElement>()
watchEffect(()=>{
 const el=canvas.value,data=tracesData.value,ctx=el?.getContext('2d')
 if(!el||!ctx||!data)return
 const {lines,lo,hi}=data
 el.width=lines[0].length;el.height=lines.length
 const grid=ctx.createImageData(el.width,el.height)
 const palette=[[22,44,100],[32,119,154],[36,169,150],[204,213,108],[255,184,75]]
 lines.forEach((line,y)=>line.forEach((n,x)=>{
  const v=(hi===lo?.5:(n-lo)/(hi-lo))*4,k=Math.min(3,Math.floor(v)),frac=v-k
  const rgb=palette[k].map((c,ch)=>c*(1-frac)+palette[k+1][ch]*frac)
  grid.data.set([...rgb,255],(y*el.width+x)*4)
 }))
 ctx.putImageData(grid,0,0)
})
</script>
<template>
 <div class="chart" :class="{large,baseline:panel.id==='baseline'}" v-if="tracesData">
  <div v-if="linePaths.length" class="lines">
   <svg viewBox="0 0 240 110" role="img" @pointermove="inspect" :aria-label="asset.caption||t('实测序列','Measured series','Série mesurée')">
    <path d="M10 12H230M10 34H230M10 56H230M10 78H230M10 100H230" stroke="#dfe6ed" fill="none" stroke-width=".9"/>
    <path v-if="aligned" :d="'M'+linePaths[0][cursor][0]+' 12V100'" stroke="#7d91a4" stroke-width=".55"/>
    <g v-for="(path,i) in linePaths" :key="i">
     <circle v-if="path.length===1" :cx="path[0][0]" :cy="path[0][1]" r="3" :fill="colors[i%colors.length]"/>
     <polyline v-else :points="curves[i]" :stroke="colors[i%colors.length]" stroke-linecap="round" stroke-linejoin="round" :stroke-width="large?1:2.5" fill="none"/>
     <circle v-if="aligned" :cx="path[cursor][0]" :cy="path[cursor][1]" r="1.5" :fill="colors[i%colors.length]" stroke="white" stroke-width=".5"/>
    </g>
   </svg>
   <Slider v-if="aligned" v-model:value="cursor" :min="0" :max="linePaths[0].length-1" style="width:89%"/>
   <div v-if="asset.labels||aligned" class="legend">
    <span v-if="aligned">{{t('坐标','Index','Indice')}} {{cursor}}</span>
    <span v-for="(line,i) in linePaths" :key="line.length+'-'+i"><i :style="{background:colors[i%colors.length]}"/>{{asset.labels?.[i]}} <b v-if="aligned">{{decimal(tracesData.lines[i][cursor])}}</b></span>
   </div>
  </div>
  <div v-else-if="bars.length" class="bars">
   <div v-for="(b,i) in large?bars:bars.slice(0,3)" :key="i" :title="b.name+' · '+decimal(b.v)">
    <span class="clip">{{b.name}}</span><strong>{{probability?(100*b.v).toFixed(large?3:1)+'%':decimal(b.v)}}</strong><div><i :style="{left:b.left+'%',width:b.width+'%'}"/></div>
   </div>
   <small v-if="!large&&bars.length>3">+ {{bars.length-3}}</small>
  </div>
  <div v-else-if="panel.kind==='heatmap'&&tracesData.lines.every(r=>r.length===tracesData!.lines[0].length)" class="heat">
   <canvas ref="canvas"/>
  </div>
  <div v-if="!bars.length" class="range">{{decimal(tracesData.lo)}} <div :class="{scale:panel.kind==='heatmap'}"/>{{decimal(tracesData.hi)}}</div>
 </div>
 <span v-else>—</span>
</template>
<style scoped>
.chart{height:100%;width:100%;min-width:0;display:flex;flex-direction:column;justify-content:center;background:#f5f8fc;font-size:11px;line-height:1.45;color:var(--text);padding:8px 10px;overflow:hidden}
.chart.large{font-size:15px;padding:20px}
.legend,.legend span,.range{display:flex;gap:6px;align-items:center;justify-content:center}
.legend{flex-wrap:wrap;gap:3px 10px}
.legend i{height:7px;width:7px;border-radius:50%}
.lines,.heat{flex:1;min-height:0;display:flex;align-items:center;justify-content:center;flex-direction:column}
.heat canvas{width:100%;height:100%;object-fit:contain}
.lines svg{display:block;min-height:0;width:100%;flex:1}
.range{justify-content:space-between;margin-top:3px}
.scale{flex:1;height:5px;border-radius:5px;background:linear-gradient(to right,#162c64,#20779a,#24a996,#ccd56c,#ffb84b)}
.bars>div{display:grid;align-items:center;grid-template-columns:minmax(0,1fr) auto;gap:3px 7px;padding:2px 0}
.bars>div>div{grid-column:1/-1;position:relative;height:5px;border-radius:3px;background:#dfe6f0}
.bars i{position:absolute;height:100%;background:var(--accent);border-radius:3px;top:0}
.baseline .bars i{background:#768db1}
.bars strong{font-weight:550}
.bars span{font-size:1.07em}
.bars small{display:block;text-align:center}
.large .bars{overflow-y:auto}
.large .bars>div{padding:9px}
.large .bars>div>div{height:13px}
</style>
