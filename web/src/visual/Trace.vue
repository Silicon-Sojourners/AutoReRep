<script setup lang="ts">
import {computed,ref} from 'vue'
import {Select,Tooltip,Button} from 'ant-design-vue'
import {ArrowRightOutlined,ArrowUpOutlined} from '@ant-design/icons-vue'
import {classify,layerName,percent,color,type VisualData} from './model'
import {t} from '../i18n'
const props=defineProps<{data:VisualData,sampleId?:number}>()
const emit=defineEmits<{choose:[id:number],inspect:[id:number],locate:[id:string]}>()
const samples=computed(()=>props.data.probabilities.samples)
const row=computed(()=>Math.max(0,samples.value.findIndex(s=>s.id===props.sampleId)))
const sample=computed(()=>samples.value[row.value])
const layers=computed(()=>props.data.layers.map(layer=>{
 const neighborhood=layer.neighborhood!
 const near=neighborhood.indices[row.value].map(i=>samples.value[i])
 return {layer,near,neighborhood,correct:near.filter(s=>s.actual===sample.value.actual).length}
}))
const first=computed(()=>layers.value[0].neighborhood)
const label=(i:number)=>props.data.labels[i]??i
const highlighted=ref<number>()
function links(i:number){
 const current=layers.value[i].near
 const next=layers.value[i+1].near
 return current.flatMap((s,j)=>{
   const k=next.findIndex(v=>v.id===s.id)
   return k===-1?[]:[{sample:s,path:'M'+(j+.5)+' 0 C'+(j+.5)+' .55 '+(k+.5)+' .45 '+(k+.5)+' 1'}]
 })
}
const focus=computed(()=>{
 const score=(i:number)=>layers.value.reduce((s,l)=>s+l.neighborhood.indices[i].filter(k=>samples.value[k].actual!==samples.value[i].actual).length,0)
 const scores=samples.value.map((_,i)=>score(i))
 return samples.value[scores.indexOf(Math.max(...scores))]
})
</script>
<template>
 <section class="vl-stage">
  <div class="vl-display">
   <div class="vl-head">
    <div><h3>{{t('同一个样本，各层的近邻是谁？','Neighbors of the same example','Voisins du même exemple')}}</h3>
     <p>{{t('点击近邻可切换样本，选择层名跳到该层散点分布。','Select a neighbor or open the layer’s scatter plot.','Sélectionnez un voisin ou ouvrez le nuage de la couche.')}}</p>
    </div>
    <div class="vl-actions">
     <Select :aria-label="t('追踪样本','Trace example','Exemple à suivre')" show-search option-filter-prop="label" :value="sample.id" :options="samples.map(s=>({label:'#'+s.id,value:s.id}))" @change="v=>emit('choose',Number(v))"/>
     <Button type="text" @click="emit('choose',focus.id)">{{t('查看异类近邻最多的样本','Most mixed','Voisinage le plus mixte')}}</Button>
    </div>
   </div>
   <div class="matrix-head layout">
    <span>{{t('模型层','Layer','Couche')}}</span>
    <span>{{t('当前样本的近邻 · 由近及远','Nearest first','Du plus proche au plus loin')}}</span>
    <span>{{t('全图同类率','All points','Ensemble')}}</span>
   </div>
   <div class="flow">
    <div class="layer-row layout" v-for="({layer,near,neighborhood,correct},i) in layers" :key="layer.id">
     <button class="layer-jump" @click="emit('locate',layer.id)"><b>{{layerName(layer)}} <ArrowUpOutlined :rotate="45"/></b><span>{{layer.dim}} D</span></button>
     <div class="neighbors">
      <div class="peer-grid" :style="{gridTemplateColumns:'repeat('+near.length+', 1fr)'}">
       <svg v-if="i<layers.length-1" :viewBox="'0 0 '+near.length+' 1'" preserveAspectRatio="none" aria-hidden="true">
        <path v-for="link in links(i)" :key="link.sample.id" :d="link.path" :stroke="color(link.sample.actual)" fill="none"
         :stroke-opacity="highlighted===link.sample.id?1:highlighted==null?.66:.14" :stroke-width="highlighted===link.sample.id?5.5:3.4" vector-effect="non-scaling-stroke"/>
       </svg>
      <Tooltip v-for="neighbor in near" :key="neighbor.id" :title="'#'+neighbor.id+' · '+label(neighbor.actual)">
       <button :style="{'--class':color(neighbor.actual)}" :class="{lit:highlighted===neighbor.id}"
          @mouseenter="highlighted=neighbor.id" @mouseleave="highlighted=undefined" @focus="highlighted=neighbor.id" @blur="highlighted=undefined"
          @click="highlighted=undefined;emit('choose',neighbor.id)">
        <span>{{label(neighbor.actual)}}</span>
       </button>
      </Tooltip>
      </div>
      <b>{{correct}}/{{neighborhood.k}}</b>
     </div>
     <div class="measure"><i><em :style="{width:percent(neighborhood.agreement,3)}"/><small :style="{left:percent(neighborhood.chance)}"/></i>
      <b>{{percent(neighborhood.agreement)}}</b>
     </div>
     <div v-if="i<layers.length-1" class="arrow"/>
    </div>
   </div>
   <p class="vl-note">{{t('方块为近邻真实类别，连线表示同一个近邻。横条汇总展示样本，短线为随机同类率。','Cells show true classes. Lines link the same neighbor. The bars show class agreement, the marker shows chance.','Cases par classe réelle, lignes par voisin commun. Les barres indiquent la concordance, le repère le hasard.')}}</p>
   <p class="vl-note" v-if="layers.some(l=>l.neighborhood.ties)">{{t('近邻边界有并列，按展示顺序取前 k 个。','Boundary ties use display order.','Les égalités suivent l’ordre d’affichage.')}}</p>
  </div>
  <aside class="vl-aside">
   <div class="vl-caption">{{t('当前样本','Selected sample','Exemple sélectionné')}} · #{{sample.id}}</div>
   <div class="truth"><i :style="{background:color(sample.actual)}"/><h3>{{t('真实类别','True class','Classe réelle')}} {{label(sample.actual)}}</h3></div>
   <dl class="vl-meta">
    <dt>{{t('原模型','Original','Initial')}}</dt><dd>{{label(sample.predicted)}} · {{percent(Math.max(...sample.probabilities),2)}}</dd>
    <template v-if="sample.after"><dt>{{t('变换后','Transformed','Après')}}</dt><dd>{{label(classify(sample.after))}} · {{percent(Math.max(...sample.after),2)}}</dd></template>
   </dl>
   <button type="button" class="vl-link" @click="emit('inspect',sample.id)">{{t('比较类别概率','See probabilities','Voir les probabilités')}} <ArrowRightOutlined/></button>
   <div class="vl-part">
    <h3>{{t('近邻保留率','Neighbor retention','Voisins conservés')}}</h3>
    <p>{{t('相邻两层共享的近邻比例，按展示样本取平均。','Average overlap of neighbor sets between consecutive layers.','Part moyenne des voisins communs entre deux couches successives.')}}</p>
    <div v-for="({layer,neighborhood},i) in layers.slice(1)" :key="layer.id" class="overlap">
     <span>{{layers[i].layer.id}} → {{layer.id}}</span><b>{{percent(neighborhood.overlap!)}}</b>
    </div>
   </div>
   <div class="vl-part">
    <div class="vl-caption">k = {{first.k}} · n = {{first.count}} · {{t('随机同类率','Chance','Hasard')}} {{percent(first.chance)}}</div>
    <p>{{t('在图中诊断样本的原始层向量上计算欧氏距离，排除自身。近邻变化不能单独证明分类改善。','Euclidean distance in full layer space on the displayed diagnostic panel, excluding self. Overlap alone does not establish accuracy.','Distances euclidiennes dans la couche complète, sans auto-voisinage. Le recouvrement ne suffit pas à établir un gain de précision.')}}</p>
   </div>
  </aside>
 </section>
</template>
<style scoped>
.vl-actions .ant-select{width:115px}
.vl-actions .ant-btn{font-size:12px;color:var(--vl-indigo);height:auto;white-space:normal}
.layout{display:grid;grid-template-columns:26% 1fr 28%;gap:10px;align-items:center;padding:0 13px}
.matrix-head{color:var(--vl-muted);font-size:12px;line-height:1.5;margin:22px 0 9px}
.flow{--step:74px;--chip:34px}
.layer-row{position:relative;height:var(--step);background:linear-gradient(90deg,#f8faff,#fff 69%);border-top:1px solid var(--vl-line)}
.layer-row:last-child{border-bottom:1px solid var(--vl-line)}
.layer-jump{padding:0;font-size:13px;overflow-wrap:anywhere}
.layer-jump span:not(.anticon){display:block;color:var(--vl-muted);font-size:11px}
.layer-jump .anticon{font-size:11px;color:var(--vl-muted)}
.layer-jump:hover b,.layer-jump:hover .anticon{color:var(--vl-indigo)}
.arrow{position:absolute;bottom:-4px;left:17px;width:8px;height:8px;background:#f8faff;transform:rotate(45deg);border:solid #b5c4e0;border-width:0 2.5px 2.5px 0;z-index:1}
.neighbors,.measure,.overlap,.truth{display:flex;align-items:center;gap:7px;font-size:12px}
.neighbors{min-width:0}
.peer-grid{position:relative;flex:1;display:grid;justify-items:center}
.peer-grid svg{position:absolute;top:100%;height:calc(var(--step) - var(--chip));width:100%;pointer-events:none;z-index:1}
.neighbors button{width:min(89%,var(--chip));height:var(--chip);min-width:0;display:grid;place-items:center;border-radius:9px;color:color-mix(in srgb,var(--class) 76%,#142947);background:color-mix(in srgb,var(--class) 17%,white);font-weight:600;border:1px solid color-mix(in srgb,var(--class) 32%,white)}
.neighbors button span{max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;padding:0 1px}
.neighbors button.lit{background:var(--class);color:white}
.neighbors b{margin:0 6px;white-space:nowrap;color:var(--vl-muted);font-weight:500}
.measure i{position:relative;flex:1;border-radius:6px;height:8px;background:var(--vl-grid)}
.measure em{display:block;height:100%;background:linear-gradient(90deg,#8baaf7,var(--vl-indigo));border-radius:inherit}
.measure small{position:absolute;top:-3px;height:14px;width:2px;background:var(--vl-ink)}
.measure b{text-align:right;min-width:44px;font-weight:500}
.truth{margin:10px 0 19px}
.truth i{width:10px;height:10px;border-radius:50%}
.vl-link{margin-top:15px}
.overlap{justify-content:space-between;gap:8px;line-height:1.6;color:var(--vl-muted);margin-top:9px}
.overlap b{color:var(--vl-ink)}
@container lab (max-width:990px){
 .layout{padding-inline:6px;grid-template-columns:23% 1fr 26%;gap:7px}
 .neighbors{gap:4px}
 .flow{--chip:27px}
 .layer-jump{font-size:12px}
 .neighbors b{margin:0 2px}
}
</style>
