<script setup lang="ts">
import {computed,ref,watch} from 'vue'
import {Button,Select,Segmented,Modal,Tooltip} from 'ant-design-vue'
import {FullscreenOutlined,FullscreenExitOutlined,ArrowRightOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {color,percent,number,layerName,type Layer,type VisualData} from './model'
import {home,available3d,matchedMethod} from './space'
import Scatter from './Scatter.vue'
import Orbit from './Orbit.vue'
import Channels from './Channels.vue'
const props=defineProps<{data:VisualData,layer:Layer,sampleId?:number}>()
const emit=defineEmits<{select:[id:string],inspect:[id:number],choose:[id:number]}>()
const expanded=ref(false)
const camera=ref(home())
const tab=defineModel<string>('panel',{required:true})
const after=ref(false)
const active=ref<number>()
const classes=computed(()=>[...new Set(props.layer.points.map(p=>p[2]))].sort((a,b)=>a-b))
const matched=computed(()=>props.layer.id===props.data.card.site?matchedMethod(props.layer,props.data.method):undefined)
const panels=computed(()=>[
 {value:'orbit',label:'3D',disabled:!available3d(props.layer)},
 {value:'plane',label:'2D'},
 ...(props.layer.space?[{value:'channels',label:t('通道','Channels','Canaux')}]:[])
])
const current=computed(()=>panels.value.some(p=>p.value===tab.value&&(!('disabled' in p)||!p.disabled))?tab.value:'plane')
const volume=computed(()=>current.value==='orbit')
const parallel=computed(()=>current.value==='channels')
const variance=computed(()=>[...props.layer.variance,...(volume.value?[props.layer.space!.pc3!]:[])])
const row=computed(()=>props.layer.points.find(p=>p[3]===props.sampleId)??props.layer.points[0])
const samples=computed(()=>props.layer.points.map(p=>({label:'#'+p[3],value:p[3]})))
const hint=computed(()=>parallel.value?
 t('每个通道独立缩放。悬停查看数值和范围。深蓝为当前样本原值。','Axes scale independently. Navy shows the selected sample.','Échelles indépendantes. Le bleu foncé désigne l’exemple actif.')+
 (matched.value?t(' 橙色为投影重建值。',' Orange shows reconstruction.',' Orange pour la reconstruction.'):''):
 volume.value?t('拖动旋转，Alt + 滚轮缩放。点选样本，切换到通道查看原始分量。','Drag to rotate. Alt + scroll to zoom. Select a point to inspect its channels.','Glissez pour tourner. Alt + molette pour zoomer. Sélectionnez un point pour en voir les canaux.'):
 t('选择散点可查看该样本的预测概率。','Select a point to inspect predictions.','Sélectionnez un point pour examiner ses prédictions.'))
function highlight(label?:number){
 active.value=label===active.value?undefined:label
 if(active.value!=null&&row.value[2]!==active.value)emit('choose',props.layer.points.find(p=>p[2]===label)![3])
}
function choose(id:number){
 if(props.layer.points.find(p=>p[3]===id)?.[2]!==active.value)active.value=undefined
 emit('choose',id)
}
watch(()=>props.layer.id,()=>{camera.value=home();after.value=false})
watch(()=>props.data,()=>{after.value=false;active.value=undefined})
</script>
<template>
 <component :is="expanded?Modal:'div'" v-bind="expanded?{open:true,width:'min(95vw, 1730px)',footer:null,closable:false,centered:true,onCancel:()=>expanded=false}:{}">
  <div :class="{'vis-lab enlarged':expanded}">
   <section class="vl-stage">
    <div class="vl-display">
     <div class="vl-head">
      <div class="vl-actions">
       <Select :aria-label="t('观察层','Layer','Couche')" :value="layer.id" :options="data.layers.map(l=>({value:l.id,label:layerName(l)+' · '+l.dim+' D'}))"
        class="layers" :dropdown-match-select-width="false" @change="v=>emit('select',String(v))"/>
       <Segmented class="space-tabs" :value="current" :options="panels" @change="v=>tab=String(v)"/>
      </div>
      <div class="vl-actions">
       <Segmented v-if="matched&&!parallel" :value="after?1:0" @change="v=>after=!!v" class="rebuild" :options="[{value:0,label:t('原始','Original','Original')},{value:1,label:t('重建','Rebuilt','Reconstruit')}]"/>
       <Tooltip :title="expanded?t('退出放大','Restore','Réduire'):t('放大查看','Expand','Agrandir')">
        <Button class="expand" type="text" :aria-label="expanded?t('退出放大','Restore','Réduire'):t('放大查看','Expand','Agrandir')" @click="expanded=!expanded">
         <FullscreenExitOutlined v-if="expanded"/><FullscreenOutlined v-else/>
        </Button>
       </Tooltip>
      </div>
     </div>
     <div class="window">
      <header><span>{{parallel?t('平行坐标','Parallel axes','Coordonnées parallèles'):t('主成分空间','PCA space','Espace ACP')}}</span>
       <span>{{parallel?layer.space!.channels.length+' / '+layer.dim+' D':current==='orbit'?'PC1 × PC2 × PC3':'PC1 × PC2'}} · {{layer.points.length}} {{t('个样本','samples','exemples')}}</span>
      </header>
      <Orbit v-if="volume" v-model:camera="camera" :layer="layer" :method="matched" :after="!!(after&&matched)"
       :sample-id="row[3]" :active="active" :labels="data.labels" @choose="choose"/>
      <Channels v-else-if="parallel" :layer="layer" :method="matched" :sample-id="row[3]" :active="active" :labels="data.labels" @choose="choose"/>
      <Scatter v-else :points="layer.points" :sample-id="row[3]" :labels="data.labels" :after="matched?.after" :blend="after?1:0"
       :pc1="'PC1 · '+percent(layer.variance[0])" :pc2="'PC2 · '+percent(layer.variance[1])" @inspect="i=>emit('inspect',i)"/>
      <div class="legend" v-if="current!=='plane'">
       <button type="button" :aria-pressed="active==null" @click="highlight()">{{t('全部','All','Tous')}}</button>
       <button type="button" v-for="c in classes" :key="c" :aria-pressed="active===c" @click="highlight(c)" :title="data.labels[c]">
        <i :style="{background:color(c)}"/><span>{{data.labels[c]??c}}</span>
       </button>
      </div>
     </div>
     <p class="vl-note">{{hint}}</p>
    </div>
    <aside class="vl-aside">
     <div class="vl-caption">{{t('跟踪样本','Follow sample','Suivi')}} · {{layer.id}}</div>
     <div class="vl-actions">
      <Select class="sample" :aria-label="t('选择样本','Select sample','Exemple')" :value="row[3]" show-search option-filter-prop="label"
       :options="samples" @change="v=>choose(Number(v))"/>
      <span class="truth"><i :style="{background:color(row[2])}"/>{{t('真实类别','Class','Classe')}} {{data.labels[row[2]]}}</span>
     </div>
     <button type="button" class="vl-link" @click="emit('inspect',row[3])">{{t('查看预测概率','View probabilities','Voir les probabilités')}}<ArrowRightOutlined/></button>
     <div class="vl-part" v-if="!parallel">
      <h3>{{t('累计解释方差','Explained variance','Variance expliquée')}}</h3>
      <strong class="variance">{{percent(variance.reduce((s,x)=>s+x,0))}}</strong>
      <div class="components"><i v-for="(v,i) in variance" :key="i" :style="{width:v*100+'%'}"/></div>
      <div class="keys"><span v-for="(v,i) in variance" :key="i"><i/>PC{{i+1}} {{percent(v)}}</span></div>
       <p class="vl-note" v-if="!available3d(layer)">{{t('没有可用的第三主轴，保留平面视图。','No third axis available. Showing 2D.','Pas de troisième axe disponible. Vue 2D.')}}</p>
      <p class="vl-note" v-else>{{t('主轴仅在拟合集估计。投影有重叠时，仍可比较各通道。','Axes use fit data only. Compare channels even if points overlap.','Axes ajustés sur les données d’apprentissage. Comparez les canaux si les points se superposent.')}}</p>
     </div>
     <div class="vl-part" v-else>
      <h3>{{t('通道选择','Channel selection','Choix des canaux')}}</h3>
      <p class="vl-note">{{layer.dim>16?t('按拟合集方差从高到低选取前 16 个通道。','Top 16 channels by fit variance.','Les 16 canaux de plus grande variance à l’apprentissage.'):t('全部通道按原有顺序排列。','All channels in original order.','Tous les canaux dans l’ordre initial.')}}</p>
      <p class="vl-note">{{t('编号从 1 开始。通道间的高度不能直接比较。','IDs start at 1. Heights across axes are not comparable.','Numérotation à partir de 1. Les hauteurs ne sont pas comparables entre axes.')}}</p>
     </div>
     <div class="vl-part">
      <div class="vl-caption">{{t('原始层统计','Original layer','Couche initiale')}}</div>
      <dl class="vl-meta">
       <dt>{{t('输出宽度','Width','Largeur')}}</dt><dd>{{number(layer.dim)}}</dd>
       <dt>{{t('均值','Mean','Moyenne')}}</dt><dd>{{number(layer.mean)}}</dd>
       <dt>{{t('标准差','Standard deviation','Écart type')}}</dt><dd>{{number(layer.std)}}</dd>
       <dt>{{t('零值占比','Zeros','Zéros')}}</dt><dd>{{percent(layer.zero_rate)}}</dd>
      </dl>
     </div>
    </aside>
   </section>
  </div>
 </component>
</template>
<style scoped>
.layers{width:clamp(155px,16vw,210px)}
[data-dual=true] .layers{width:236px}
[data-dual=true] .layers :deep(.ant-select-selection-item){font-size:13px}
.vl-head{gap:8px}
.vl-head :deep(.ant-segmented-item-label){line-height:1.4;padding:5px 9px}
@container lab (max-width:1080px){
 .layers{width:157px}
 .vl-head :deep(.ant-segmented-item-label){font-size:13px;padding-inline:7px}
}
[data-dual=true] .vl-head :deep(.ant-segmented-item-label){white-space:normal;max-width:145px}
.sample{width:105px}
.truth,.keys span,.legend button{display:flex;align-items:center;gap:6px;color:#425d7e;font-size:13px}
.truth{flex-wrap:wrap;overflow-wrap:anywhere}
.truth i,.legend i{width:9px;height:9px;border-radius:50%;flex:none}
.vl-aside .vl-link{margin-top:13px}
.window{border:1px solid var(--vl-line);border-radius:11px;overflow:hidden;padding:0 8px 11px}
.window header,.legend,.keys,.components{display:flex;align-items:center}
.window header{justify-content:space-between;gap:6px;flex-wrap:wrap;padding:10px 10px 5px;font-size:12px;color:#687e99}
.window header span:first-child{font-weight:600;color:#405573}
.legend{flex-wrap:wrap;gap:3px;justify-content:center;padding-top:10px;max-height:90px;overflow:auto}
.legend button{border-radius:6px;min-width:0;padding:3px 9px}
.legend button span{max-width:120px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.legend button:hover,.legend button[aria-pressed=true]{background:var(--soft);color:var(--accent)}
.variance{font-size:26px;font-weight:600;line-height:1.5;color:var(--accent);margin-top:8px;display:block}
.components{background:#e6ecf6;border-radius:5px;height:9px;overflow:hidden;margin:5px 0 12px}
.keys{gap:8px 14px;flex-wrap:wrap}
.keys span{font-size:12px}
.keys i{width:9px;height:9px;border-radius:2px}
.components i{height:100%;border-right:1px solid white}
.components i:first-child,.keys span:first-child i{background:var(--accent)}
.components i:nth-child(2),.keys span:nth-child(2) i{background:#21aa9e}
.components i:nth-child(3),.keys span:nth-child(3) i{background:#9071d9}
.enlarged.vis-lab{border:0;box-shadow:none}
.enlarged :deep(.orbit),.enlarged :deep(.parallel){height:clamp(330px,calc(88vh - 200px),880px)}
.enlarged .vl-display{padding:0 22px 0 0}
.enlarged .vl-aside{border-radius:0 12px 12px 0}
</style>
