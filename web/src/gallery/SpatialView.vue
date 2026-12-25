<script setup lang="ts">
import {computed,onMounted,onBeforeUnmount,ref,watchEffect} from 'vue'
import {Button} from 'ant-design-vue'
import {AimOutlined,MinusOutlined,PlusOutlined} from '@ant-design/icons-vue'
import {home,orbit,type XYZ} from '../visual/space'
import {t} from '../i18n'
const props=defineProps<{points:number[][],gaussian?:boolean,large?:boolean}>()
const surface=ref<HTMLCanvasElement>()
const camera=ref(home())
const size=ref([256,176])
const scene=computed(()=>{
 const rows=props.points.filter(row=>row.length>=3&&row.every(Number.isFinite))
 if(!rows.length)return
 const low=[...rows[0].slice(0,3)],high=[...low]
 for(const row of rows)for(let i=0;i<3;i++){low[i]=Math.min(low[i],row[i]);high[i]=Math.max(high[i],row[i])}
 const center=low.map((v,i)=>(v+high[i])/2)
 const span=Math.max(...low.map((v,i)=>high[i]-v))||1
 return {span,points:rows.map(row=>({
  xyz:row.slice(0,3).map((v,i)=>v-center[i]) as XYZ,
  color:row.length>=6?row.slice(3,6).map(x=>Math.max(0,Math.min(255,x))).join(','):'115,194,255',
  sigma:row[6],opacity:Math.min(1,Math.max(0,row[7]??1))
 }))}
})
let observer:ResizeObserver|undefined
onMounted(()=>{
 observer=new ResizeObserver(([e])=>size.value=[e.contentRect.width,e.contentRect.height])
 observer.observe(surface.value!)
})
onBeforeUnmount(()=>observer?.disconnect())
watchEffect(()=>{
 const canvas=surface.value,ctx=canvas?.getContext('2d')
 if(!canvas||!ctx)return
 const [w,h]=size.value,dpr=window.devicePixelRatio||1
 canvas.width=w*dpr;canvas.height=h*dpr;ctx.scale(dpr,dpr)
 if(!scene.value)return
 const {points,span}=scene.value
 const scale=Math.min(w,h)*.76*camera.value.zoom/span
 const sorted=points.map(pt=>({...pt,screen:orbit(pt.xyz,camera.value)})).sort((a,b)=>a.screen[2]-b.screen[2])
 for(const p of sorted){
   const x=w/2+p.screen[0]*scale,y=h/2-p.screen[1]*scale
   ctx.globalAlpha=p.opacity
   if(props.gaussian&&p.sigma>0){
    const radius=3*scale*p.sigma
    const gradient=ctx.createRadialGradient(x,y,0,x,y,radius)
    for(let i=0;i<=8;i++)gradient.addColorStop(i/8,'rgba('+p.color+','+Math.exp(-4.5*(i/8)**2)+')')
    ctx.fillStyle=gradient
    ctx.fillRect(x-radius,y-radius,2*radius,2*radius)
   }else{
    const r=props.large?2:1.2
    ctx.fillStyle='rgb('+p.color+')';ctx.fillRect(x-r,y-r,r*2,r*2)
   }
 }
})
let start:{x:number,y:number}|undefined
function move(e:PointerEvent){
 if(!start)return
 camera.value.azimuth-=(e.clientX-start.x)*.01
 camera.value.elevation=Math.min(Math.PI/2,Math.max(-Math.PI/2,camera.value.elevation-(e.clientY-start.y)*.01))
 start={x:e.clientX,y:e.clientY}
}
function drag(e:PointerEvent){
 if(!props.large)return
 surface.value?.setPointerCapture(e.pointerId)
 start={x:e.clientX,y:e.clientY}
}
function zoom(step:number){camera.value.zoom=Math.max(.2,Math.min(8,camera.value.zoom*step))}
</script>
<template>
 <div class="spatial" :class="{large}">
  <canvas ref="surface" :tabindex="large?0:undefined" :aria-label="t('三维点集，方向键旋转','3D data, arrow keys to rotate','Nuage 3D, rotation avec les flèches')"
   @pointerdown="drag" @pointermove="move" @pointerup="start=undefined" @lostpointercapture="start=undefined"
   @keydown.left.prevent="camera.azimuth+=.15" @keydown.right.prevent="camera.azimuth-=.15"
   @keydown.up.prevent="camera.elevation+=.15" @keydown.down.prevent="camera.elevation-=.15"/>
  <div v-if="large" class="controls">
   <Button :aria-label="t('缩小','Zoom out','Réduire')" @click="zoom(.8)"><MinusOutlined/></Button>
   <Button :aria-label="t('复位','Reset view','Réinitialiser')" @click="camera=home()"><AimOutlined/></Button>
   <Button :aria-label="t('放大','Zoom in','Agrandir')" @click="zoom(1.25)"><PlusOutlined/></Button>
  </div>
  <small v-if="large">{{gaussian?t('各向同性高斯投影','Isotropic Gaussian projection','Projection gaussienne isotrope'):t('点云','Point cloud','Nuage de points')}} · {{scene?.points.length}}　{{t('拖动旋转','Drag to rotate','Glisser pour tourner')}}</small>
 </div>
</template>
<style scoped>
.spatial{position:relative;width:100%;height:100%;background:radial-gradient(ellipse at center,#203955,#0e1e32);overflow:hidden}
canvas{display:block;width:100%;height:100%}
.large canvas{cursor:grab;touch-action:none}
.large canvas:active{cursor:grabbing}
.controls{position:absolute;right:14px;bottom:14px;display:flex;gap:6px}
small{position:absolute;left:14px;top:14px;color:#ddeafb;pointer-events:none}
</style>
