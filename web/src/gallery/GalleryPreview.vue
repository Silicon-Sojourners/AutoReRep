<script setup lang="ts">
import {computed,onMounted,onUnmounted} from 'vue'
import {ArrowRightOutlined, PictureOutlined} from '@ant-design/icons-vue'
import {api} from '../api'
import {t} from '../i18n'
import {mediaUrl,splitName,type Gallery} from './model'
const props=defineProps<{run:string,trial?:string}>()
const emit=defineEmits<{open:[]}>()
const gallery=defineModel<Gallery>('gallery')
const rows=computed(()=>props.trial&&props.trial!==gallery.value?.trial?[]:gallery.value?.samples.slice(0,4).map(sample=>({
 id:sample.id,
 frames:gallery.value?.components?.filter(p=>['image','heatmap'].includes(p.kind)).map(p=>({
  name:p.title,url:mediaUrl(props.run,sample.views?.[p.id]?.url)
 })).filter(frame=>frame.url).slice(0,2)
})).filter(row=>row.frames?.length))
let closed=false
onUnmounted(()=>{closed=true})
onMounted(async()=>{
 if(gallery.value&&(!props.trial||gallery.value.trial===props.trial))return
 try{
  const data=await api.gallery(props.run,false,props.trial)
  if(!closed)gallery.value=data
 }
 catch{/* A failed optional preview leaves the dedicated gallery available for retry. */}
})
</script>
<template>
 <button class="preview panel" v-if="gallery&&rows?.length" @click="emit('open')">
  <div class="label">
   <strong><PictureOutlined/> {{t('样本展厅','Sample gallery','Galerie')}}</strong>
   <span>{{gallery.source}}</span>
   <small>{{splitName(gallery.split)}} · {{gallery.samples.length}} / {{gallery.n??'—'}}</small>
  </div>
  <div class="pairs">
   <div class="pair" v-for="row in rows" :key="row.id">
    <img v-for="frame in row.frames" :key="frame.name" :src="frame.url" :alt="row.id+' · '+frame.name">
   </div>
  </div>
  <ArrowRightOutlined/>
 </button>
</template>
<style scoped>
.preview{display:flex;width:100%;gap:22px;align-items:center;padding:17px var(--pad);margin-top:18px;font-size:13px}
.preview:hover{border-color:var(--accent);box-shadow:0 6px 14px #2845a00b}
.label{flex:1;display:grid;gap:5px;min-width:200px}
.label strong{font-size:16px;display:flex;align-items:center;gap:9px}
.label span{color:var(--text);overflow-wrap:anywhere}
.label small{color:var(--muted);font-size:12px}
.pairs,.pair{display:flex;align-items:center;gap:clamp(7px,.9vw,17px)}
.pair{border-radius:7px;overflow:hidden;gap:2px;background:var(--canvas)}
img{display:block;width:clamp(58px,5.15vw,88px);aspect-ratio:1;object-fit:contain}
.anticon{color:var(--accent);font-size:17px}
@media(max-width:1150px){.pair:nth-child(4){display:none}}
</style>
