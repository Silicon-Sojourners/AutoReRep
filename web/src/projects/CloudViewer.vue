<script setup lang="ts">
import {computed,onMounted,onBeforeUnmount,ref,watch} from 'vue'
import {Button,Segmented,Spin,Alert} from 'ant-design-vue'
import {CompressOutlined,MinusOutlined,PlusOutlined,RotateLeftOutlined,RotateRightOutlined} from '@ant-design/icons-vue'
import {t,locale} from '../i18n'
import type {Source} from './model'
import {viewCloud,type Mode} from './pointCloud'
const props=defineProps<{id:string,scenes:NonNullable<Source['geometry']>}>()
const index=ref(0),mode=ref<Mode>('rgb'),canvas=ref<HTMLCanvasElement>(),loading=ref(false),failed=ref(false)
const scene=computed(()=>props.scenes[index.value])
const scenes=computed(()=>props.scenes.map((s,i)=>({value:i,label:s.name})))
const modes=computed(()=>[
 {value:'rgb',label:t('预测点云','Prediction','Prédiction')},
 {value:'reference',label:t('参考点云','Reference','Référence')},
 {value:'error',label:t('空间误差','Point error','Écart 3D')}
])
const home=()=>({yaw:-.23,pitch:.13,zoom:1.22})
let camera=home(),renderer:ReturnType<typeof viewCloud>|undefined,frame=0
let request:AbortController|undefined,observer:ResizeObserver|undefined
function draw(){
 if(frame)return
 frame=requestAnimationFrame(()=>{frame=0;renderer?.draw(mode.value,camera)})
}
function reset(){camera=home();draw()}
function zoom(factor:number){camera.zoom=Math.min(6,Math.max(.35,camera.zoom*factor));draw()}
function rotate(x:number,y=0){
 camera.yaw+=x
 camera.pitch=Math.min(1.52,Math.max(-1.52,camera.pitch+y))
 draw()
}
function move(e:PointerEvent){
 if(canvas.value?.hasPointerCapture(e.pointerId)&&e.buttons)rotate(e.movementX*.005,-e.movementY*.005)
}
async function open(){
 request?.abort()
 const start=request=new AbortController()
 loading.value=true
 failed.value=false
 renderer?.dispose()
 renderer=undefined
 try{
  const r=await fetch('/api/projects/runs/'+encodeURIComponent(props.id)+'/geometry/'+index.value,{signal:start.signal})
  if(!r.ok)throw Error()
  const raw=await r.arrayBuffer()
  if(start.signal.aborted)return
  const s=scene.value
  if(raw.byteLength!==28*s.n)throw Error()
  renderer=viewCloud(canvas.value!,raw,s.center,s.extent)
  reset()
 }catch{if(!start.signal.aborted)failed.value=true}
 finally{if(!start.signal.aborted)loading.value=false}
}
onMounted(()=>{
 const el=canvas.value!
 observer=new ResizeObserver(()=>{
  const ratio=Math.min(2,window.devicePixelRatio)
  el.width=Math.round(el.clientWidth*ratio)
  el.height=Math.round(el.clientHeight*ratio)
  draw()
 })
 observer.observe(el)
 void open()
})
watch(index,open)
watch(mode,draw)
onBeforeUnmount(()=>{observer?.disconnect();request?.abort();cancelAnimationFrame(frame);renderer?.dispose()})
</script>
<template>
 <section class="panel cloud">
  <header class="row">
   <h3>{{t('稠密三维重建','Dense 3D reconstruction','Reconstruction 3D dense')}}</h3>
   <Segmented v-model:value="index" :options="scenes"/>
   <div class="grow"/>
   <Segmented v-model:value="mode" :options="modes"/>
  </header>
  <div class="viewport">
   <canvas ref="canvas" tabindex="0" :aria-label="scene.name" :style="{visibility:loading||failed?'hidden':'visible'}"
    @pointerdown="e=>canvas?.setPointerCapture(e.pointerId)" @pointermove="move" @dblclick="reset"
    @wheel.prevent="zoom(Math.exp(-$event.deltaY*.001))"
    @keydown.left.prevent="rotate(-.1)" @keydown.right.prevent="rotate(.1)" @keydown.up.prevent="rotate(0,.1)" @keydown.down.prevent="rotate(0,-.1)" @keydown.home.prevent="reset"/>
   <Spin v-if="loading"/>
   <Alert v-if="failed" :message="t('读取点云失败','Unable to read point cloud','Lecture impossible')" type="info"/>
   <div class="counts">{{scene.n.toLocaleString(locale())}} {{t('个有效对应点','valid correspondences','correspondances valides')}}</div>
   <div v-if="mode==='error'" class="legend">0<i/>≥ 20 cm</div>
   <div class="tools">
    <Button :aria-label="t('向左旋转','Rotate left','Tourner à gauche')" @click="rotate(-.25)"><RotateLeftOutlined/></Button>
    <Button :aria-label="t('向右旋转','Rotate right','Tourner à droite')" @click="rotate(.25)"><RotateRightOutlined/></Button>
    <Button :aria-label="t('缩小','Zoom out','Réduire')" @click="zoom(.8)"><MinusOutlined/></Button>
    <Button :aria-label="t('放大','Zoom in','Agrandir')" @click="zoom(1.25)"><PlusOutlined/></Button>
    <Button :aria-label="t('重置视角','Reset view','Recentrer')" @click="reset"><CompressOutlined/></Button>
   </div>
  </div>
  <div class="metrics">
   <div>{{t('三维点平均误差','Mean 3D error','Erreur 3D moyenne')}}<strong>{{(scene.point*100).toFixed(2)}} cm</strong></div>
   <div>{{t('深度相对绝对误差','Depth AbsRel','AbsRel de profondeur')}}<strong>{{(scene.rel*100).toFixed(2)}}%</strong></div>
   <div>{{t('深度均方根误差','Depth RMSE','RMSE de profondeur')}}<strong>{{(scene.rmse*100).toFixed(2)}} cm</strong></div>
   <div>{{t('重建点总数','All predicted points','Total de points')}}<strong>{{scene.total.toLocaleString(locale())}}</strong></div>
  </div>
  <p class="note">{{t('拖动旋转，滚轮缩放，双击复位。首帧仅用于定尺度，图中展示其余帧有参考深度的点。相邻帧相关，不能视作独立场景。','Drag to orbit, scroll to zoom, double-click to reset. First view sets scale. Only scored points with reference depth are shown. Adjacent views are dependent.','Glisser pour tourner, molette pour zoomer, double-clic pour réinitialiser. La première vue fixe l’échelle. Seuls les points évalués sont affichés. Les vues sont corrélées.')}}</p>
 </section>
</template>
<style scoped>
.cloud{padding:18px 22px}
.cloud header{flex-wrap:wrap;gap:12px;margin-bottom:14px}
.cloud h3{margin:0 10px 0 0}
.viewport{position:relative;display:grid;place-items:center;background:#091321;border-radius:10px;overflow:hidden}
canvas{display:block;width:100%;height:clamp(330px,48vh,720px);cursor:grab;touch-action:none}
canvas:active{cursor:grabbing}
.viewport>*:not(canvas){position:absolute}
.counts,.legend{display:flex;align-items:center;gap:10px;left:16px;color:#d3e6fe;background:#0f213ed9;padding:6px 12px;font-size:12px;border-radius:6px;pointer-events:none}
.counts{top:16px}.legend{bottom:16px}
.legend i{width:158px;height:7px;border-radius:5px;background:linear-gradient(to right,#1e54ad,#1ce8d6,#d480ff)}
.tools{bottom:16px;right:16px;display:flex;gap:4px}
.tools button{padding:0;width:32px;color:white;background:#132942df;border-color:#9ac3ef50}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);font-size:13px;color:var(--muted);margin:18px 0 12px}
strong{display:block;margin-top:3px;font-size:20px;color:var(--ink);font-variant-numeric:tabular-nums}
p{margin:0}
</style>
