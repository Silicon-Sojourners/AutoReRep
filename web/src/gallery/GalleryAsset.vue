<script setup lang="ts">
import {computed,ref,watch} from 'vue'
import {FileImageOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {mediaUrl,validBox,type Panel,type Asset} from './model'
import SpatialView from './SpatialView.vue'
import AssetChart from './AssetChart.vue'
const props=defineProps<{run:string,panel:Panel,asset?:Asset,large?:boolean}>()
const source=computed(()=>mediaUrl(props.run,props.asset?.url))
const dimensions=ref([1,1])
const failed=ref(false)
const boxes=computed(()=>(props.asset?.boxes??[]).filter(validBox))
function readSize(event:Event){
 const image=event.target as HTMLImageElement
 dimensions.value=[image.naturalWidth,image.naturalHeight]
}
watch(source,()=>failed.value=false)
</script>

<template>
 <div class="frame" :class="{large}">
  <template v-if="source&&!failed&&['image','heatmap','boxes'].includes(panel.kind)">
   <img :src="source" :alt="asset?.caption||panel.title" loading="lazy" @load="readSize" @error="failed=true">
   <svg v-if="panel.kind==='boxes'&&boxes.length" :viewBox="'0 0 '+dimensions.join(' ')" role="img" :aria-label="boxes.map(b=>b.label).join(', ')">
    <g v-for="(box,i) in boxes" :key="i">
     <rect :x="box.x*dimensions[0]" :y="box.y*dimensions[1]" :width="box.w*dimensions[0]" :height="box.h*dimensions[1]" fill="#3df7cd0d" stroke="#3df7cd" :stroke-width="large?3:2" vector-effect="non-scaling-stroke"/>
     <text v-if="box.label" :x="box.x*dimensions[0]" :y="Math.max(.065,box.y-.014)*dimensions[1]" :font-size="Math.min(...dimensions)*(large?.03:.064)" :stroke-width=".01*Math.min(...dimensions)" paint-order="stroke" stroke="#12233d" fill="white">{{box.label}}</text>
    </g>
   </svg>
  </template>
  <p v-else-if="panel.kind==='text'&&asset?.caption" class="excerpt">{{asset.caption}}</p>
  <SpatialView v-else-if="asset?.points?.length&&(panel.kind==='cloud'||panel.kind==='gaussian')" :points="asset.points" :large="large" :gaussian="panel.kind==='gaussian'"/>
  <AssetChart v-else-if="asset?.values?.length&&['heatmap','bars','series'].includes(panel.kind)" :panel="panel" :asset="asset" :large="large"/>
  <span v-else class="absent"><FileImageOutlined/> {{failed?t('加载失败','Load failed','Échec du chargement'):t('未记录','Not recorded','Non enregistré')}}</span>
 </div>
</template>

<style scoped>
.frame{position:relative;width:100%;height:100%;border-radius:8px;overflow:hidden;display:grid;grid-template:minmax(0,1fr)/minmax(0,1fr);place-items:center;background:#eef2f8}
.frame>img,.frame>svg{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}
.frame>svg{pointer-events:none}
.frame.large{background:#142338}
.frame:has(.excerpt){padding:10px 14px;background:var(--canvas);justify-items:start}
.excerpt{color:var(--text);font-size:13px;line-height:1.6;text-align:left;display:-webkit-box;-webkit-line-clamp:4;-webkit-box-orient:vertical;overflow:hidden}
.large:has(.excerpt){justify-items:center;padding:6%}
.large .excerpt{display:block;font-size:clamp(17px,2vw,27px);max-width:39em;max-height:100%;overflow:auto;user-select:text}
.absent{display:flex;align-items:center;color:var(--muted);gap:7px;font-size:13px}
.large .absent{color:#e2e9f6}
</style>
