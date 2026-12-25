<script setup lang="ts">
import {computed,ref} from 'vue'
import {InputNumber,Segmented} from 'ant-design-vue'
import {t} from '../i18n'
import Scatter from '../visual/Scatter.vue'
import Orbit from '../visual/Orbit.vue'
import {home} from '../visual/space'
import {color,percent} from '../visual/model'
import {decimal,type Projection} from './model'
import {projectionCloud} from './views'
const props=defineProps<{projection:Projection}>()
const cloud=computed(()=>projectionCloud(props.projection))
const camera=ref(home()),sample=ref(1),mode=ref('3D')
const point=computed(()=>props.projection.points[sample.value-1])
const is3d=computed(()=>cloud.value?.space.depth&&mode.value==='3D')
const variance=computed(()=>props.projection.variance.slice(0,is3d.value?3:2))
const labels=computed(()=>{
 const names:string[]=[]
 if(cloud.value?.classified)for(const c of props.projection.labels!)names[c]=String(c)
 return names
})
const active=ref<number>()
const classes=computed(()=>[...new Set(props.projection.labels)].sort((a,b)=>a-b))
</script>
<template>
 <div class="vl-stage" v-if="cloud">
  <section class="vl-display">
   <div class="vl-head">
    <h3>{{t('拟合区表征','Fit representations','Représentations')}} · {{projection.layer}}</h3>
    <Segmented v-if="cloud.space.depth" v-model:value="mode" :options="['2D','3D']"/>
   </div>
   <template v-if="is3d">
    <Orbit v-model:camera="camera" :layer="cloud" :sample-id="sample" :labels="labels" :active="active" :after="false" @choose="sample=$event"/>
    <div class="classes" v-if="cloud.classified">
     <button :aria-pressed="active==null" @click="active=undefined">{{t('全部','All','Tous')}}</button>
     <button v-for="c in classes" :key="c" :aria-pressed="active===c" @click="active=active===c?undefined:c"><i :style="{background:color(c)}"/>{{c}}</button>
    </div>
   </template>
   <Scatter v-else scope="fit" :points="cloud.points" :labels="labels" :sample-id="sample" @inspect="sample=$event"/>
   <p class="vl-note">{{is3d?t('拖动旋转，点击散点选中样本。右侧可切换正交视角。','Drag to rotate. Select a point or one of the orthographic views.','Faites pivoter par glissement. Sélectionnez un point ou une vue orthogonale.'):t('选择散点查看主成分坐标。','Select a point to inspect its coordinates.','Sélectionnez un point pour voir ses coordonnées.')}}</p>
  </section>
  <aside class="vl-aside">
   <h3>{{t('主成分分析','Principal components','Composantes principales')}}</h3>
   <p>{{t('训练前拟合区探查批次','Pre-training fit probe','Lot de test avant entraînement')}} · n = {{cloud.points.length}}</p>
   <div v-for="(v,i) in variance" :key="i" class="variance">
    <b>PC{{i+1}}</b><i><em :style="{width:100*v+'%'}"/></i>{{percent(v)}}
   </div>
   <p>{{t('累计解释方差','Variance explained','Variance expliquée')}} · {{percent(variance.reduce((s,v)=>s+v,0))}}</p>
   <div class="vl-part">
    <label class="row">{{t('样本','Sample','Exemple')}}
     <InputNumber :min="1" :max="cloud.points.length" :precision="0" :value="sample" @change="n=>{if(typeof n==='number'&&projection.points[n-1])sample=n}"/>
    </label>
    <dl class="vl-meta" v-if="point">
     <template v-if="cloud.classified"><dt>{{t('类别','Class','Classe')}}</dt><dd>{{projection.labels?.[sample-1]}}</dd></template>
     <template v-for="(v,i) in point.slice(0,variance.length)" :key="i"><dt>PC{{i+1}}</dt><dd>{{decimal(v)}}</dd></template>
    </dl>
   </div>
   <p class="vl-part">{{t('展示当前批次的局部结构。图中不含独立留出数据，类别聚集程度不作为干预证据。','A local view of this batch. Holdout data are excluded. Class clustering does not establish an intervention effect.','Vue locale de ce lot. Le jeu réservé est exclu. Le regroupement des classes ne démontre pas un effet.')}}</p>
  </aside>
 </div>
</template>
<style scoped>
.classes,.classes button{display:flex;gap:7px;align-items:center;flex-wrap:wrap;justify-content:center}
.classes{margin-top:9px;overflow:auto;max-height:90px}
.classes button{border-radius:5px;padding:4px 9px;font-size:13px}
.classes button[aria-pressed=true],.classes button:hover{background:var(--soft);color:var(--accent)}
.classes i{height:10px;width:10px;border-radius:50%}
.variance{display:grid;grid-template-columns:32px 1fr 52px;align-items:center;gap:10px;text-align:right;font-size:13px;padding:7px 0}
.variance i,.variance em{display:block;height:9px;border-radius:3px;background:#e6ecf4}
.variance em{background:var(--accent)}
.vl-aside p,.vl-aside label{margin-bottom:13px}
.vl-aside label{justify-content:space-between;flex-wrap:wrap}
</style>
