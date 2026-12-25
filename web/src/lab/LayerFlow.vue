<script setup lang="ts">
import {computed,nextTick,ref,useId,watch} from 'vue'
import {Button,Segmented} from 'ant-design-vue'
import {AimOutlined,ArrowRightOutlined,LeftOutlined,RightOutlined} from '@ant-design/icons-vue'
import {locale,t} from '../i18n'
import {decimal,intervention,type Takeover,type Plan} from './model'
import {layerSeries} from './views'

const props=defineProps<{model:Takeover,plan?:Plan}>()
const emit=defineEmits<{inspect:[]}>()
const mode=ref<'volume'|'scale'>('volume')
const board=ref<HTMLElement>()
const uid=useId().replace(/\W/g,'')
const selected=ref(0)
const site=computed(()=>props.model.layers.findIndex(l=>l.name===props.plan?.site))
const layers=computed(()=>layerSeries(props.model.layers))
const detail=computed(()=>layers.value[selected.value])
const spacing=computed(()=>Math.max(100,Math.min(146,((board.value?.clientWidth||840)-30)/layers.value.length)))
const width=computed(()=>spacing.value*layers.value.length)
const pos=(i:number)=>spacing.value*(i+.5)
const size=(i:number)=>mode.value==='volume'?layers.value[i].height:(layers.value[i].scale??0)
const height=(i:number)=>7+size(i)*73
const color=(i:number)=>site.value===i?'#018d84':selected.value===i?'var(--tint)':'var(--accent)'
function connection(i:number){
 const start=pos(i)+11,stop=pos(i+1)-11,mid=(start+stop)/2
 const a=height(i),b=height(i+1)
 return 'M'+start+' '+(-a)+' C'+mid+' '+(-a)+' '+mid+' '+(-b)+' '+stop+' '+(-b)
  +' V'+b+' C'+mid+' '+b+' '+mid+' '+a+' '+start+' '+a+' Z'
}
function select(i:number){
 selected.value=Math.min(layers.value.length-1,Math.max(0,i))
 if(board.value)board.value.scrollLeft=pos(selected.value)-board.value.clientWidth/2
}
watch([site,()=>props.model.layers.length],async()=>{await nextTick(); select(site.value)},{immediate:true})
</script>
<template>
 <div class="vl-stage">
  <div class="vl-display">
   <div class="vl-head">
    <h3>{{model.model}} <small>{{layers.length}} {{t('个实测模块','measured modules','modules mesurés')}}</small></h3>
    <Segmented v-if="layers.every(l=>l.std!=null)" v-model:value="mode" :options="[
     {label:t('张量规模','Tensor size','Taille'),value:'volume'},{label:t('激活离散度','Activation spread','Dispersion'),value:'scale'}]"/>
   </div>
   <div class="flow-surface" ref="board" tabindex="0" role="group" :aria-label="t('前向返回顺序，方向键选择模块','Return order. Use arrow keys to select a module','Ordre de retour. Flèches pour sélectionner un module')"
    @keydown.left.prevent="select(selected-1)" @keydown.right.prevent="select(selected+1)"
    @keydown.home.prevent="select(0)" @keydown.end.prevent="select(layers.length-1)">
    <svg :width="width" height="282" :viewBox="'0 -134 '+width+' 282'" role="img" :aria-label="t('模块输出实测图','Module output measurements','Mesures de sortie')">
     <defs>
      <linearGradient :id="uid+'ribbon'" x1="0" y1="0" x2="0" y2="1">
       <stop offset="0%" stop-color="var(--accent)" stop-opacity=".25"/><stop offset="50%" stop-color="var(--accent)" stop-opacity=".08"/><stop offset="100%" stop-color="var(--accent)" stop-opacity=".2"/>
      </linearGradient>
     </defs>
     <g v-for="i in layers.length-1" :key="'edge'+i">
      <path :d="connection(i-1)" :fill="'url(#'+uid+'ribbon)'"/>
      <g :transform="'translate('+spacing*i+' 0)'" stroke="var(--tint)" fill="none" opacity=".64" stroke-width="3.4" stroke-linejoin="round" stroke-linecap="round"><path d="M-10 0H9 M3 -6L9 0L3 6"/></g>
     </g>
     <g v-for="(r,i) in layers" :key="r.name" :transform="'translate('+pos(i)+' 0)'" class="slab" @click="select(i)">
      <title>{{r.name}} · {{r.type}} · {{r.shape.join(' × ')}}</title>
      <rect :x="-spacing/2+3" y="-126" :width="spacing-6" height="262" rx="9" :fill="color(i)" :fill-opacity="i===selected ? .09 : 0"/>
      <g :fill="color(i)" :opacity="i===selected||i===site?1:.74">
       <path :d="'M-14 '+(-height(i))+' h22 v'+(height(i)*2)+' h-22 Z'"/>
       <path :d="'M8 '+(-height(i))+' l7 -6 v'+height(i)*2+' l-7 6Z'" fill="var(--ink)" opacity=".8"/>
       <path :d="'M-14 '+(-height(i))+'l7 -6 h22 l-7 6Z'" opacity=".55"/>
       <line x1="-8" x2="-8" :y1="-height(i)+4" :y2="height(i)-4" stroke="white" opacity=".3" stroke-width="2"/>
      </g>
      <text :fill="color(i)" y="-103" class="layer-name">{{i===site?'● ':''}}{{r.ordinal.toString().padStart(2,'0')}}</text>
      <text y="103">{{r.type.length>13?r.type.slice(0,12)+'…':r.type}}</text>
      <text y="123" class="value">{{mode==='volume'?r.volume.toLocaleString(locale()):decimal(r.std)}}</text>
     </g>
    </svg>
   </div>
   <div class="flow-scale">
    <span><i/>{{mode==='volume'?t('高度为每例元素数的对数尺度','Log scale, elements per sample','Éléments par exemple, échelle log.'):t('高度为标准差的线性尺度','Linear scale, standard deviation','Écart-type, échelle linéaire')}}</span>
    <button v-if="site>=0" class="vl-link locate" @click="select(site)"><AimOutlined/>{{t('干预点','Intervention site','Intervention')}} · {{plan?.site}}</button>
   </div>
   <div class="picker">
    <button v-for="(row,i) in layers" :key="row.name" :style="{background:color(i)}" @click="select(i)" :title="row.name" :aria-label="row.name" :aria-pressed="selected===i"/>
   </div>
   <p class="vl-note">{{t('按拟合区试步的返回顺序排列。箭头表示观察顺序，嵌套模块可能包含同一次计算。','Ordered by return during the fit probe. Arrows show observation order. Nested modules may share computation.','Ordre de retour du test sur les données d’entraînement. Les flèches indiquent l’ordre observé. Les modules imbriqués peuvent partager un calcul.')}}</p>
  </div>
  <aside class="vl-aside" v-if="detail">
   <div class="row">
    <Button size="small" :aria-label="t('上一个模块','Previous module','Module précédent')" @click="select(selected-1)" :disabled="!selected"><LeftOutlined/></Button>
    <span class="small-note">{{selected+1}} / {{layers.length}}</span>
    <Button size="small" :aria-label="t('下一个模块','Next module','Module suivant')" @click="select(selected+1)" :disabled="selected===layers.length-1"><RightOutlined/></Button>
   </div>
   <h3>{{detail.name}}</h3>
   <p>{{detail.type}}</p>
   <div class="tensor">{{detail.shape.join(' × ')||t('标量','Scalar','Scalaire')}}</div>
   <dl class="vl-meta">
    <dt>{{t('每例元素数','Elements per sample','Éléments par exemple')}}</dt><dd>{{detail.volume.toLocaleString(locale())}}</dd>
    <dt>{{t('自身参数','Own parameters','Paramètres directs')}}</dt><dd>{{detail.parameters.toLocaleString(locale())}}</dd>
    <dt>{{t('均值','Mean','Moyenne')}} · μ</dt><dd>{{decimal(detail.mean)}}</dd>
    <dt>{{t('标准差','Std. dev.','Écart-type')}} · σ</dt><dd>{{decimal(detail.std)}}</dd>
   </dl>
   <details v-if="detail.signal">
    <summary>{{t('拟合区探查信号','Fit probe signals','Signaux observés')}}</summary>
    <dl class="vl-meta signals">
     <dt>{{t('跨样本方差 / 均方','Row variance / power','Variance / puissance')}}</dt><dd>{{decimal(detail.signal.between_row_variation)}}</dd>
     <dt>{{t('零值占比','Zero fraction','Fraction nulle')}}</dt><dd>{{decimal(detail.signal.zero_fraction)}}</dd>
     <template v-if="detail.signal.within_class_share!=null"><dt>{{t('类内离差占比','Within-class share','Part intra-classe')}}</dt><dd>{{decimal(detail.signal.within_class_share)}}</dd></template>
     <template v-if="detail.signal.last_axis_diff_to_energy!=null"><dt>{{t('末轴差分能量比','Last axis difference ratio','Rapport des écarts · dernier axe')}}</dt><dd>{{decimal(detail.signal.last_axis_diff_to_energy)}}</dd></template>
     <template v-if="detail.signal.penultimate_diff_to_energy!=null"><dt>{{t('倒数第二轴差分能量比','Penultimate axis ratio','Rapport des écarts · avant-dernier axe')}}</dt><dd>{{decimal(detail.signal.penultimate_diff_to_energy)}}</dd></template>
    </dl>
   </details>
   <div v-if="plan&&site===selected" class="vl-part">
    <b class="locate"><AimOutlined/> {{intervention(plan.mode)}}</b><p>{{plan.title}}</p>
   </div>
   <div class="vl-part"><button class="vl-link" @click="emit('inspect')">{{t('查看工程与干预依据','Inspect project & rationale','Voir le projet et la justification')}} <ArrowRightOutlined/></button></div>
  </aside>
 </div>
</template>
<style scoped>
.vl-head small{font-size:13px;color:var(--muted);font-weight:400}
.flow-surface{overflow:auto;background:linear-gradient(#fdfefe,#f7faff);border-radius:9px;border:1px solid var(--line)}
svg{display:block;min-width:100%}
.slab{cursor:pointer;text-anchor:middle;font-size:12px;fill:var(--ink);font-weight:550}
.slab:hover rect{fill-opacity:.06}
.value{font-size:12px;fill:var(--muted);font-weight:400}
.layer-name{font-size:14px}
.flow-scale,.flow-scale span,.picker{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.flow-scale{font-size:12px;color:var(--muted);margin-top:13px;justify-content:space-between}
.flow-scale i{width:9px;height:9px;border-radius:2px;background:var(--accent)}
.picker{gap:4px;margin:15px 0 7px}
.picker button{flex:1;height:10px;min-width:6px;border-radius:3px;opacity:.32}
.picker button[aria-pressed=true],.picker button:hover{opacity:1}
.vl-aside h3{margin-top:20px;overflow-wrap:anywhere}
.vl-aside .signals{margin-top:12px}
.tensor{font-size:clamp(17px,1.45vw,22px);font-weight:600;letter-spacing:-.025em;color:var(--tint);padding:10px 0 21px}
.vl-aside .locate,.flow-scale .locate{color:#007c75}
</style>
