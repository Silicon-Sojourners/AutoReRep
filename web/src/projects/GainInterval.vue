<script setup lang="ts">
import {computed} from 'vue'
import {measurement} from './studyResults'

const props=defineProps<{gain:number,limits:[number,number]|null,extent?:number}>()
// A shared, symmetric scale keeps zero and the unit consistent across candidate rows.
const scale=computed(()=>{
 const [low,high]=props.limits??[]
 if(!Number.isFinite(props.gain)||low==null||high==null||!Number.isFinite(low)||!Number.isFinite(high)||low>high)return
 const span=Math.max(Math.abs(low),Math.abs(high),Math.abs(props.gain),props.extent||0)
 const pos=(value:number)=>50+(span?value/span*46:0)
 return {left:pos(low)+'%',width:(pos(high)-pos(low))+'%',point:pos(props.gain)+'%',extent:span}
})
</script>
<template>
 <span v-if="scale" aria-hidden="true" class="interval-plot" :class="{negative:gain<0,mini:extent!=null}">
  <span class="interval-axis">
   <span class="limits" :style="{left:scale.left,width:scale.width}"/>
   <i :style="{left:scale.point}"/>
  </span>
  <span v-if="extent==null&&scale.extent" class="ticks">
   <span>−{{measurement(scale.extent)}}</span><span>0</span><span>+{{measurement(scale.extent)}}</span>
  </span>
 </span>
</template>
<style scoped>
.interval-plot{--tone:#087e78;display:block;min-width:0;color:var(--tone)}
.interval-plot.negative{--tone:#7354a7}
.interval-axis{display:block;height:24px;position:relative}
.interval-axis:before{content:'';position:absolute;top:calc(50% - 1px);height:2px;left:4%;right:4%;background:#d8e1ec;border-radius:2px}
.interval-axis:after{content:'';position:absolute;width:1px;left:50%;top:2px;bottom:2px;background:#62728e}
.limits,.interval-axis i{position:absolute;top:50%;transform:translateY(-50%);background:currentColor}
.limits{height:5px;border-radius:2px;min-width:1px;opacity:.75}
.limits:after,.limits:before{content:'';position:absolute;width:2px;height:13px;left:0;top:-4px;background:currentColor}
.limits:after{right:0;left:auto}
.interval-axis i{z-index:1;width:12px;height:12px;transform:translate(-50%,-50%);border:2px solid white;border-radius:50%;box-shadow:0 0 0 1px var(--tone)}
.ticks{display:grid;grid-template-columns:1fr auto 1fr;color:var(--muted);font-size:12px;text-align:center}
.ticks span:first-child{text-align:left}
.ticks span:last-child{text-align:right}
.mini .interval-axis{height:18px}
.mini .interval-axis i{width:7px;height:7px;border-width:1px}
.mini .limits{height:3px}
.mini .limits:after,.mini .limits:before{height:9px;top:-3px}
</style>
