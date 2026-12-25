<script setup lang="ts">
import {computed, onBeforeUnmount, onMounted, ref, watch} from 'vue'
import {Button, Drawer, Empty, Image as AImage, Segmented, Spin} from 'ant-design-vue'
import {ArrowLeftOutlined, ArrowRightOutlined, AimOutlined, ApartmentOutlined, BarsOutlined,
  BookOutlined, BulbOutlined, CloudOutlined, FileSearchOutlined, FundOutlined, LineChartOutlined,
  PictureOutlined, ScissorOutlined, SkinOutlined, TagsOutlined, ThunderboltOutlined} from '@ant-design/icons-vue'
import {t, ui} from '../i18n'

type Sample={file:string,caption:string}
type Entry={
 id:string,title:string,model:string,dataset:string,metric:string,higher:boolean,n:number,unit:string,
 baseline:number,candidate:number,interval:[number,number]|null,method:string,protocol:string,limits:string,
 samples:Sample[],sources:{url:string,title:string}[],group:string,icon:string,measure:string,
 reference?:number, reference_label?:string,referenceInterval?:number[],baseline_label?:string,
 insight?:string,guard?:string,measurements?:Record<string,{guard:number}>,units?:string[]
}
const props=defineProps<{path:string}>()
const emit=defineEmits<{visit:[path:string]}>()
const items=ref<Entry[]>([]),group=ref('all'),photo=ref(0),open=ref(false),loading=ref(true)
const failed=ref(false)
const icons:Record<string,unknown>={mask:ScissorOutlined,cloud:CloudOutlined,registration:ApartmentOutlined,box:AimOutlined,
  noise:PictureOutlined,pet:TagsOutlined,time:LineChartOutlined,flower:SkinOutlined,texture:BarsOutlined}
const labels=computed(()=>[
 {value:'all',label:t('全部实验','All experiments','Toutes')},
 {value:'classic',label:t('经典任务','Classic','Classiques')},
 {value:'jepa',label:'I-JEPA'},
 {value:'positive',label:t('正向点估计','Positive estimates','Estimations positives')}
])
const filtered=computed(()=>items.value.filter(i=>group.value==='all'||i.group===group.value||
 (group.value==='positive' && delta(i)>0)))
const requested=computed(()=>props.path.split('/')[1])
const current=computed(()=>requested.value?filtered.value.find(i=>i.id===requested.value):filtered.value[0])
const gallery=computed(()=>current.value?.samples||[])
const tiled=computed(()=>current.value?.measure==='tile')
const visible=computed(()=>tiled.value?gallery.value:gallery.value.slice(photo.value,photo.value+1))
function delta(e:Entry,from=e.baseline){return (e.candidate-from)*(e.higher?1:-1)}
const language=computed(()=>({zh:'zh-CN',en:'en-US',fr:'fr-FR'}[ui.primary]))
const format=(v:number,d=3)=>v.toLocaleString(language.value,{minimumFractionDigits:d,maximumFractionDigits:d})
const precision=(e:Entry)=>Math.abs(delta(e))<.01?5:3
const value=(e:Entry,v:number)=>format(v,precision(e))+(e.unit==='%'?'%':' '+e.unit)
const signed=(e:Entry,v:number)=>(v>0?'+':'')+format(v,precision(e))
const referenceRange=(e:Entry)=>e.referenceInterval?.map(v=>signed(e,v)).join(', ')
const difference=(e:Entry,from=e.baseline)=>signed(e,delta(e,from))+' '+(e.unit==='%'?'pp':e.unit)
const conclusion=(e:Entry)=>delta(e)<0?t('未改善','No gain','Recul'):delta(e)===0?t('持平','Tie','Égalité'):
 e.interval&&e.interval[0]>0?t('区间为正','Positive interval','Intervalle positif'):t('正向信号','Positive signal','Signal positif')
function choose(id:string){emit('visit','exhibition/'+id)}
function change(value:string|number){
 group.value=String(value)
 if(!current.value&&filtered.value.length)choose(filtered.value[0].id)
}
function step(direction:number){
 const n=filtered.value.length
 if(!n)return
 const i=filtered.value.findIndex(e=>e.id===current.value?.id)
 choose(filtered.value[(i+direction+n)%n].id)
}
watch(requested,id=>{
 if(id && !filtered.value.some(e=>e.id===id))group.value='all'
})
watch(current,()=>{
 photo.value=0
 open.value=false
 document.querySelector('.ex-index [aria-current]')?.scrollIntoView({block:'nearest'})
},{flush:'post'})
function keydown(e:KeyboardEvent){
 if(e.defaultPrevented||open.value||e.altKey||e.metaKey||e.ctrlKey||document.querySelector('.ant-image-preview-wrap:not([style*="display: none"]),.ant-drawer-open'))return
 if((e.target as Element)?.closest?.('input,textarea,select,[contenteditable=true],.ant-segmented'))return
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();step(e.key==='ArrowRight'?1:-1)}
}
const controller=new AbortController()
function valid(e:Entry){
 const interval=(x?:number[]|null)=>x==null||(Array.isArray(x)&&x.length===2&&x.every(Number.isFinite)&&x[0]<=x[1])
 return e && /^[a-z0-9_-]+$/.test(e.id) && typeof e.title==='string' && typeof e.higher==='boolean' &&
  [e.n,e.candidate,e.baseline].every(Number.isFinite) && (e.reference==null||Number.isFinite(e.reference)) &&
  interval(e.interval) && interval(e.referenceInterval) &&
  Array.isArray(e.samples) && e.samples.every(s=>s&&/^[a-z0-9_-]+\.png$/.test(s.file)) &&
  Array.isArray(e.sources) && e.sources.every(s=>s&&typeof s.url==='string') &&
  (!e.measurements||[e.measurements.baseline?.guard,e.measurements.candidate?.guard].every(Number.isFinite))
}
async function load(){
 loading.value=true
 failed.value=false
 try{
  const response=await fetch('/api/exhibition/index.json',{signal:controller.signal})
  if(!response.ok)throw new Error()
  const rows=await response.json()
  if(!Array.isArray(rows)||!rows.every(valid)||new Set(rows.map(e=>e.id)).size!==rows.length)throw new Error()
  items.value=rows
 }catch{failed.value=true}
 finally{loading.value=false}
}
onMounted(()=>{
 window.addEventListener('keydown',keydown)
 load()
})
onBeforeUnmount(()=>{controller.abort();window.removeEventListener('keydown',keydown)})
</script>
<template>
<section class="page exhibit">
 <header class="ex-head">
  <h1>{{t('跨任务对比','Task comparisons','Comparaisons')}}<small>{{filtered.length}} / {{items.length}}</small></h1>
  <Segmented :options="labels" :value="group" @change="change"/>
  <span class="grow"/>
  <div class="ex-prev">
   <span>{{t('切换实验','Switch experiment','Parcourir')}}</span>
   <Button :aria-label="t('上一项','Previous','Précédent')" @click="step(-1)"><ArrowLeftOutlined/></Button>
   <Button :aria-label="t('下一项','Next','Suivant')" @click="step(1)"><ArrowRightOutlined/></Button>
  </div>
 </header>
 <Spin v-if="loading"/>
 <Empty v-else-if="failed" :description="t('无法读取展厅清单','Could not read the collection','Collection illisible')"><Button @click="load">{{t('重试','Retry','Réessayer')}}</Button></Empty>
 <Empty v-else-if="!current"><Button v-if="items.length" @click="group='all';choose(items[0].id)">{{t('查看全部实验','Show all','Tout voir')}}</Button></Empty>
 <div class="ex-content" v-else>
  <nav class="ex-index" :aria-label="t('实验目录','Experiment list','Catalogue')">
   <button v-for="e of filtered" :key="e.id" :aria-current="e.id===current.id?'true':undefined" @click="choose(e.id)" :title="e.title+' · '+difference(e)">
    <i><component :is="icons[e.icon]||FundOutlined"/></i>
    <span><strong>{{e.title}}</strong><small>{{e.model}}</small></span>
    <span class="ex-direction" :class="{loss:delta(e)<0}" :title="conclusion(e)">{{delta(e)>0?'↗':delta(e)<0?'↘':'–'}}</span>
   </button>
  </nav>
  <article class="ex-focus" :key="current.id">
   <header class="ex-title">
    <div>
     <h2>{{current.title}} <span class="ex-signal" :class="{loss:delta(current)<0}">{{conclusion(current)}}</span></h2>
     <p>{{current.dataset}} <span>·</span> {{current.model}} <span>·</span> n = {{current.n.toLocaleString(language)}}</p>
    </div>
    <Button @click="open=true"><FileSearchOutlined/> {{t('方法与证据','Methods & evidence','Méthode et preuves')}}</Button>
   </header>
   <div class="ex-stats">
    <div>
     <small>{{current.baseline_label||t('原始基线','Baseline','Référence')}} · {{current.metric}} {{current.higher?'↑':'↓'}}</small>
     <b>{{value(current,current.baseline)}}</b>
    </div>
    <div v-if="current.reference!=null">
     <small>{{current.reference_label}}</small><b>{{value(current,current.reference)}}</b>
    </div>
    <div>
     <small>{{t('干预后','Intervention','Intervention')}}</small><b>{{value(current,current.candidate)}}</b>
    </div>
    <div class="ex-gain" :class="{loss:delta(current)<0}">
     <small>{{t('相对基线改善','Gain vs baseline','Gain sur la référence')}}</small>
     <b>{{difference(current)}}</b>
    </div>
   </div>
   <div class="ex-meta">
    <span v-if="current.interval">{{t('改善量的 95% 区间','95% interval of gain','Intervalle à 95 % du gain')}} <em>[{{signed(current,current.interval[0])}}, {{signed(current,current.interval[1])}}]</em></span>
    <span v-else>{{t('未估计置信区间','No interval estimated','Intervalle non estimé')}}</span>
    <span v-if="current.reference!=null">{{t('相对','vs','vs')}} {{current.reference_label}} <em>{{difference(current,current.reference)}}</em></span>
   </div>
   <section class="ex-figure" v-if="gallery.length">
    <div class="ex-controls" v-if="!tiled && gallery.length>1">
     <button v-for="(_,i) of gallery" :key="i" :aria-pressed="photo===i" @click="photo=i">{{String(i+1).padStart(2,'0')}}</button>
    </div>
    <div class="ex-shots" :class="{tiled}">
     <figure v-for="s in visible" :key="s.file">
      <AImage :src="'/api/exhibition/'+encodeURIComponent(s.file)" :alt="s.caption">
       <template #previewMask>{{t('放大查看','Enlarge','Agrandir')}}</template>
      </AImage>
      <figcaption>{{s.caption}}</figcaption>
     </figure>
    </div>
   </section>
   <section class="ex-insight">
    <BulbOutlined/>
    <div><h3>{{t('观察与解释','Observations','Observations')}}</h3>
     <p>{{current.insight||current.method}}</p>
    </div>
   </section>
  </article>
 </div>
 <Drawer v-if="current" :open="open" :width="540" :title="current.title" @close="open=false">
  <div class="ex-notes">
   <section><h3><ThunderboltOutlined/>{{t('干预机制','Mechanism','Mécanisme')}}</h3><p>{{current.method}}</p>
    <div v-if="current.units?.length"><code v-for="id in current.units" :key="id">{{id}}</code></div>
   </section>
   <section><h3><FileSearchOutlined/>{{t('评价协议','Protocol','Protocole')}}</h3><p>{{current.protocol}}</p>
    <p v-if="current.referenceInterval && current.reference_label">{{t('相对','vs','vs')}} {{current.reference_label}} · 95% [{{referenceRange(current)}}]</p>
    <p v-if="current.measurements">{{current.guard}} · {{format(current.measurements.baseline.guard,4)}} → {{format(current.measurements.candidate.guard,4)}}</p>
   </section>
   <section><h3><FundOutlined/>{{t('证据边界','Limitations','Limites')}}</h3><p>{{current.limits}}</p>
    <p>{{t('图中样例用于解释个体差异。结论以全部配对数据为准。','Examples illustrate variation. Results use the full set of pairs.','Les exemples illustrent la variation. Les résultats utilisent toutes les paires.')}}</p>
   </section>
   <section><h3><BookOutlined/>{{t('资料来源','Sources','Sources')}}</h3>
    <template v-for="s in current.sources" :key="s.url"><a v-if="s.url.startsWith('https://')" :href="s.url" target="_blank" rel="noopener noreferrer">{{s.title}} ↗</a></template>
   </section>
  </div>
 </Drawer>
</section>
</template>
<style src="./exhibition.css"></style>


