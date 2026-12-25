<script setup lang="ts">
import {computed,onMounted,onBeforeUnmount,ref,useId} from 'vue'
import {Button,Tooltip} from 'ant-design-vue'
import {AimOutlined,MinusOutlined,PlusOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {color,number,type VisualData} from './model'
import {home,orbit,screen,volume,type Camera,type ProjectedLayer,type XYZ} from './space'

const props=defineProps<{layer:ProjectedLayer,method?:VisualData['method'],sampleId:number,active?:number,after:boolean,labels:string[]}>()
const emit=defineEmits<{choose:[id:number]}>()
const camera=defineModel<Camera>('camera',{required:true})
const area=ref<HTMLElement>()
const neighbors=ref(false)
const w=ref(620),h=ref(342)
const resize=new ResizeObserver(([entry])=>{
 w.value=Math.max(280,entry.contentRect.width)
 h.value=Math.max(240,entry.contentRect.height)
})
onMounted(()=>{if(area.value)resize.observe(area.value)})
onBeforeUnmount(()=>resize.disconnect())
const base=useId().replace(/\W/g,'')
const scene=computed(()=>volume(props.layer,props.method??undefined))
const pairs=computed(()=>{
 const {positions,half}=scene.value
 return [
  {x:0,y:1,azimuth:0,elevation:0},
  {x:0,y:2,azimuth:0,elevation:-Math.PI/2},
  {x:2,y:1,azimuth:-Math.PI/2,elevation:0}
 ].map(p=>{
  const ratio=Math.min(56/half[p.x],37/half[p.y])
  const dots=positions.map(d=>{
   const values=props.after?d.after:d.before
   return {x:65+ratio*values[p.x],y:42-ratio*values[p.y],id:d.id,label:d.label}
  })
  return {...p,dots,selected:dots.find(point=>point.id===props.sampleId)}
 })
})
const chart=computed(()=>{
 const {half,positions}=scene.value
 const project=screen(half,w.value,h.value,camera.value)
 const signed=half.map((d,i)=>{
  const unit:XYZ=[0,0,0]
  unit[i]=1
  return orbit(unit,camera.value)[2]>=0?-d:d
 }) as XYZ
 // The three planes always occupy the far sides of the bounding box.
 const corner=(...indices:number[])=>project(signed.map((d,i)=>indices.includes(i)?-d:d) as XYZ)
 const origin=corner()
 const walls=[0,1,2].map((i)=>{
  const a=(i+1)%3,b=(i+2)%3
  const poly=[origin,corner(a),corner(a,b),corner(b)].map(p=>p.x+','+p.y).join(' ')
  const grid=[a,b].flatMap(dim=>[.2,.4,.6,.8].map(t=>{
   const pt=[...signed] as XYZ
   pt[dim]*=1-2*t
   const p=project(pt)
   const other=dim===a?b:a
   pt[other]*=-1
   const q=project(pt)
   return 'M'+p.x+' '+p.y+' L'+q.x+' '+q.y
  })).join(' ')
  return {poly,grid}
 })
 const axes=signed.map((d,i)=>{
  const target=corner(i)
  const midX=(target.x+origin.x)/2,midY=(target.y+origin.y)/2
  const length=Math.hypot(target.x-origin.x,target.y-origin.y)
  const px=midX-w.value/2,py=midY-h.value/2
  return {dim:i+1,target,positive:d<0,length,
   textX:Math.min(w.value-21,Math.max(22,midX+px*26/(Math.hypot(px,py)||1))),
   textY:Math.min(h.value-8,Math.max(14,midY+py*22/(Math.hypot(px,py)||1)+4))}
 })
 const dots=positions.map(p=>({...p,...project(props.after?p.after:p.before),
  muted:props.active!=null&&props.active!==p.label,
  values:props.after?p.alt:p.v,
  other:project(props.after?p.before:p.after)
 })).sort((a,b)=>a.z-b.z)
 return {origin,walls,axes,dots}
})
const hover=ref<number>()
const selected=computed(()=>chart.value.dots.find(p=>p.id===(hover.value??props.sampleId)))
const linked=computed(()=>{
 if(!neighbors.value||!props.layer.neighborhood)return []
 const j=props.layer.points.findIndex(p=>p[3]===selected.value?.id)
 if(j<0)return []
 const ids=props.layer.neighborhood.indices[j].map(index=>props.layer.points[index][3])
 return chart.value.dots.filter(p=>ids.includes(p.id))
})
const held=ref<{x:number,y:number,id?:number,cam:Camera}>()
let moved=false
function drag(event:PointerEvent){
 if(event.button!==0)return
 const target=(event.target as SVGElement).dataset.index
 held.value={x:event.clientX,y:event.clientY,id:target?Number(target):undefined,cam:camera.value}
 const canvas=event.currentTarget as SVGSVGElement
 canvas.setPointerCapture(event.pointerId)
 moved=false
}
function rotate(dx:number,dy:number,cam=camera.value){
 camera.value={...cam,azimuth:cam.azimuth+dx,elevation:Math.min(1.52,Math.max(-1.52,cam.elevation+dy))}
}
function move(e:PointerEvent){
 if(!held.value)return
 const dx=e.clientX-held.value.x,dy=e.clientY-held.value.y
 if(!moved && Math.hypot(dx,dy)<3)return
 moved=true
 hover.value=undefined
 rotate(-dx*.008,-dy*.008,held.value.cam)
}
function end(){
 if(!moved&&held.value?.id!==undefined)emit('choose',held.value.id)
 held.value=undefined
 hover.value=undefined
}
function zoom(s:number){camera.value={...camera.value,zoom:Math.min(4,Math.max(.45,camera.value.zoom*s))}}
function wheel(event:WheelEvent){
 if(!event.altKey)return
 event.preventDefault()
 zoom(Math.exp(-event.deltaY*.002))
}
</script>
<template>
 <div class="volume">
 <div class="orbit plane" ref="area">
  <svg :width="w" :height="h" :viewBox="'0 0 '+w+' '+h" tabindex="0" role="group"
    :aria-label="t('三维主成分图，方向键旋转，加减键缩放','3D PCA. Arrows rotate, plus and minus zoom.','ACP 3D. Flèches pour tourner, plus et moins pour agrandir.')"
    :class="{grabbing:held}" @pointerdown="drag" @pointermove="move" @pointerup="end" @pointercancel="held=undefined"
    @wheel="wheel" @keydown.left.prevent="rotate(.12,0)" @keydown.right.prevent="rotate(-.12,0)"
    @keydown.up.prevent="rotate(0,.12)" @keydown.down.prevent="rotate(0,-.12)"
    @keydown="event=>event.key==='+'?zoom(1.2):event.key==='-'?zoom(1/1.2):undefined" @keydown.home.prevent="camera=home()">
    <defs>
     <marker :id="'axis'+base" markerWidth="5" markerHeight="5" refX="4" refY="2.5" orient="auto-start-reverse">
      <path d="M0 0 L5 2.5 L0 5 Z" fill="#728ab1"/>
     </marker>
    </defs>
    <g pointer-events="none">
     <g v-for="(wall,i) in chart.walls" :key="i">
      <polygon :points="wall.poly" :fill="['#f6f9fe','#eef4fc','#f9fbfe'][i]" stroke="#c8d6ea" stroke-width="1.2"/>
      <path :d="wall.grid" stroke="#dbe5f3" fill="none"/>
     </g>
     <g v-for="axis in chart.axes" :key="axis.dim">
      <line v-if="axis.length>4" :x1="chart.origin.x" :y1="chart.origin.y" :x2="axis.target.x" :y2="axis.target.y"
       :marker-start="axis.positive?undefined:'url(#axis'+base+')'" :marker-end="axis.positive?'url(#axis'+base+')':undefined"
       stroke="#8196ba" stroke-width="1.9"/>
     </g>
    </g>
    <g v-if="selected&&!selected.muted&&neighbors" pointer-events="none">
     <line v-for="peer in linked" :key="peer.id" :x1="selected.x" :y1="selected.y" :x2="peer.x" :y2="peer.y" stroke="#224e91" stroke-width="3.8" opacity=".72"/>
    </g>
    <circle v-for="dot in chart.dots" :key="dot.id" :data-index="dot.id" :cx="dot.x" :cy="dot.y"
     :r="dot.id===hover?6.8:Math.max(3.1,4.6+.9*dot.z)" :fill="color(dot.label)"
     :opacity="dot.muted?.065:neighbors?.22:Math.min(.99,.83+dot.z*.18)" :style="{pointerEvents:dot.muted?'none':'auto'}"
     @pointerenter="!held&&(hover=dot.id)" @pointerleave="hover=undefined"/>
    <g pointer-events="none">
     <text v-for="axis in chart.axes.filter(a=>a.length>30)" :key="axis.dim" :x="axis.textX" :y="axis.textY" text-anchor="middle">PC{{axis.dim}}</text>
    </g>
    <g v-if="selected&&!selected.muted" pointer-events="none">
     <g v-for="peer in linked" :key="peer.id">
      <ellipse :cx="peer.x" :cy="peer.y" rx="7.5" ry="7.5" :fill="color(peer.label)" stroke="white" stroke-width="2"/>
     </g>
     <g v-if="method&&after">
      <line :x1="selected.x" :y1="selected.y" :x2="selected.other.x" :y2="selected.other.y" stroke="#2455c8" stroke-width="3.5"/>
      <ellipse :cx="selected.other.x" :cy="selected.other.y" rx="5" ry="5" fill="white" stroke="#2455c8" stroke-width="2"/>
     </g>
     <ellipse :cx="selected.x" :cy="selected.y" rx="11" ry="11" fill="none" stroke="white" stroke-width="5"/>
     <ellipse :cx="selected.x" :cy="selected.y" rx="11" ry="11" fill="none" stroke="#192e53" stroke-width="2.5"/>
     <ellipse :cx="selected.x" :cy="selected.y" rx="6.2" ry="6.2" :fill="color(selected.label)"/>
    </g>
  </svg>
  <Button v-if="layer.neighborhood" :aria-pressed="neighbors" class="neighbors" size="small" :type="neighbors?'primary':'default'" @click="neighbors=!neighbors">
   {{t('原空间近邻','Original neighbors','Voisins initiaux')}} · {{layer.neighborhood.k}}
  </Button>
  <div class="camera">
   <Button type="text" size="small" :aria-label="t('缩小','Zoom out','Réduire')" @click="zoom(1/1.2)"><MinusOutlined/></Button>
   <span>{{Math.round(camera.zoom*100)}}%</span>
   <Button type="text" size="small" :aria-label="t('放大','Zoom in','Agrandir')" @click="zoom(1.2)"><PlusOutlined/></Button>
   <Tooltip :title="t('复位相机','Reset camera','Réinitialiser')"><Button type="text" size="small"
     :aria-label="t('复位相机','Reset camera','Réinitialiser')" @click="camera=home()"><AimOutlined/></Button></Tooltip>
  </div>
  <div v-if="hover!=null&&selected&&!held" class="probe" :style="{left:Math.max(4,Math.min(w-195,selected.x+15))+'px',top:Math.max(4,selected.y-60)+'px'}">
   <b>#{{selected.id}}　<template v-if="labels.length">{{t('类别','Class','Classe')}} {{labels[selected.label]}}</template></b>
   <span>{{selected.values.map(number).join(' · ')}}</span>
  </div>
 </div>
 <div class="orthogonal">
  <button v-for="p in pairs" :key="p.x+'-'+p.y" :aria-pressed="camera.azimuth===p.azimuth&&camera.elevation===p.elevation"
   @click="camera={azimuth:p.azimuth,elevation:p.elevation,zoom:1}" :title="t('切换正交视角','Orthographic view','Vue orthogonale')">
   <svg viewBox="0 0 130 84" aria-hidden="true">
    <ellipse v-for="dot in p.dots" :key="dot.id" rx="1.42" ry="1.42" :cx="dot.x" :cy="dot.y" :fill="color(dot.label)" :opacity="active==null||dot.label===active?.74:.06"/>
    <ellipse v-if="p.selected" rx="3.8" ry="3.8" :cx="p.selected.x" :cy="p.selected.y" fill="none" stroke="#183459" stroke-width="1.7"/>
   </svg>
   PC{{p.x+1}} × PC{{p.y+1}}
  </button>
 </div>
 </div>
</template>
<style scoped>
.volume{container:space / inline-size;display:flex;align-items:stretch;gap:8px}
.neighbors{position:absolute;top:4px;left:3px;font-size:12px}
.orthogonal{font-size:11px;display:flex;flex-direction:column;gap:7px;width:clamp(126px,20%,230px)}
.orthogonal button{background:#fbfcff;border:1px solid #dfe7f3;border-radius:9px;display:flex;align-items:center;justify-content:center;flex-direction:column;padding:5px;flex:1;min-height:0;color:#516a8e}
.orthogonal button:hover,.orthogonal button[aria-pressed=true]{background:var(--soft);border-color:var(--accent);color:var(--accent)}
.orthogonal svg{width:100%;height:1px;flex:1;cursor:pointer}
@container space (max-width:600px){.orthogonal{display:none}}
.orbit{position:relative;overflow:hidden;height:clamp(320px,37vh,570px);flex:1;min-width:0;background:radial-gradient(ellipse at 45% 50%,#f2f7ff,#fff 78%)}
svg{display:block;touch-action:none;cursor:grab;user-select:none}
svg:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
text{font-size:12px;font-weight:600;fill:#50688c;paint-order:stroke;stroke:white;stroke-width:4px}
circle{stroke:white;stroke-width:.9px;cursor:crosshair}
svg.grabbing,svg.grabbing circle{cursor:grabbing}
.camera{display:flex;align-items:center;gap:5px;position:absolute;top:4px;right:4px;border:1px solid var(--line);border-radius:7px;background:#fffffff2;padding:3px;font-size:12px;color:#445775}
.camera>span{min-width:34px;text-align:center}
.probe{position:absolute;display:grid;font-size:12px;gap:2px;padding:7px 13px;pointer-events:none;border-radius:7px;background:#15294aec;color:white}
.probe span{font-size:11px;color:#d1e2fc}
</style>
