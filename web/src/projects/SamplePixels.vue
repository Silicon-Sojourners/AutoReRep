<script setup lang="ts">
import {ref,watchPostEffect} from 'vue'
import {rgba,type PixelMode} from './samples'
const props=defineProps<{shape:number[],values:number[],mode:PixelMode,label:string}>()
const canvas=ref<HTMLCanvasElement>()
watchPostEffect(()=>{
 const el=canvas.value,context=el?.getContext('2d')
 if(!el||!context)return
 el.width=props.shape.at(-1)!
 el.height=props.shape.at(-2)!
 context.putImageData(new ImageData(rgba(props.shape,props.values,props.mode),el.width,el.height),0,0)
})
</script>
<template>
 <canvas ref="canvas" role="img" :aria-label="label" :class="{mask:mode==='mask'}"/>
</template>
<style scoped>
canvas{display:block;max-width:100%;object-fit:contain;border-radius:6px}
.mask{image-rendering:pixelated}
</style>
