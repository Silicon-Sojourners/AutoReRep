<script lang="ts">
export interface FlowLink {
  id:string
  path:string
  color:string
  dim?:boolean
  active?:boolean
}
</script>

<script setup lang="ts">
import {computed,useId} from 'vue'
const props=defineProps<{links:FlowLink[],width:number,height:number}>()
const prefix='flow-'+useId()+'-'
const colors=computed(()=>new Map([...new Set(props.links.map(line=>line.color))].map((c,i)=>[c,prefix+i])))
// Shared rails must paint their highlighted branch last.
const layers=computed(()=>[...props.links].sort((a,b)=>Number(!!a.active)-Number(!!b.active)))
</script>

<template>
 <svg class="flow-links" :width="width" :height="height" aria-hidden="true" fill="none">
  <defs>
   <marker v-for="[color,id] of colors" :id="id" :key="id" markerUnits="userSpaceOnUse" orient="auto"
     markerWidth="15" markerHeight="16" refX="10" refY="8">
    <path d="M1.2 2.7Q.4.3 2.9 1.4L13.1 6.8Q15.1 8 13.1 9.2L2.9 14.6Q.4 15.7 1.2 13.3L3.5 8Z" :fill="color"/>
   </marker>
  </defs>
  <g class="track" stroke-linecap="round" stroke-linejoin="round">
   <path v-for="line in layers" :key="line.id" :d="line.path" stroke-width="8.5" stroke="#fff"/>
  </g>
  <g stroke-linejoin="round" stroke-linecap="round">
   <path v-for="line in layers" :key="line.id" :d="line.path" :class="{muted:line.dim}"
    :stroke="line.color" :stroke-width="line.active?5.6:4.4" :marker-end="'url(#'+colors.get(line.color)+')'"/>
  </g>
 </svg>
</template>
<style scoped>
.flow-links{position:absolute;inset:0;overflow:visible;pointer-events:none}
.flow-links path{transition:opacity .14s,stroke-width .14s}
.flow-links .muted{opacity:.23}
@media(prefers-reduced-motion:reduce){.flow-links path{transition:none}}
</style>
