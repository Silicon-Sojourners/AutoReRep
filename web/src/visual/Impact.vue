<script setup lang="ts">
import {computed,ref} from 'vue'
import {ArrowRightOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {impactType,percent,type VisualData} from './model'
const props=defineProps<{data:VisualData,sampleId?:number}>()
const emit=defineEmits<{inspect:[id:number],choose:[id:number]}>()
const impact=computed(()=>props.data.method!.impact!)
const filters=computed(()=>({
 stable:{label:t('类别不变','Same class','Classe stable'),color:'var(--accent)'},
 worse:{label:t('新增错分','New errors','Nouvelles erreurs'),color:'#dc6649'},
 fixed:{label:t('纠正错分','Corrected','Corrigés'),color:'#099c88'},
 swapped:{label:t('错误换类','Wrong to wrong','Erreur modifiée'),color:'#9459c7'}
}))
type Outcome=keyof typeof filters.value
const active=ref<Outcome>()
const hovered=ref<number>()
const rows=computed(()=>props.data.probabilities.samples.map((sample,i)=>({
 sample,type:impactType(sample),x:impact.value.residual[i],y:impact.value.tv[i]
})).sort((a,b)=>a.y-b.y))
const shown=computed(()=>rows.value.filter(r=>!active.value||active.value===r.type))
const selection=computed(()=>shown.value.find(r=>r.sample.id===(hovered.value??props.sampleId))??shown.value.at(-1))
const n=(type:Outcome)=>rows.value.filter(r=>r.type===type).length
const axisX=computed(()=>Math.max(.1,Math.ceil(Math.max(...impact.value.residual)*10)/10))
const axisY=computed(()=>Math.min(1,Math.max(.0001,Math.max(...impact.value.tv)*1.04)))
const x=(value:number)=>value/axisX.value*100
const y=(value:number)=>100-Math.sqrt(value/axisY.value)*100
const ticks=[0,.25,.5,.75,1]
function tv(v:number){return v && v<.00001?'< 0.001%':percent(v,3)}
function select(type:Outcome){
 active.value=active.value===type?undefined:type
 if(selection.value)emit('choose',selection.value.sample.id)
}
</script>
<template>
 <div class="impact">
  <div class="filters">
   <template v-for="({label,color},key) in filters" :key="key">
    <button v-if="n(key)" :aria-pressed="active===key" @click="select(key)">
     <i :style="{background:color}"/>{{label}} <b>{{n(key)}}</b>
    </button>
   </template>
  </div>
  <div class="axis-y">{{t('概率总变差 · 平方根刻度','Probability TV · square-root scale','Variation totale · échelle racine carrée')}}</div>
  <div class="field" @mouseleave="hovered=undefined">
   <template v-for="tick in ticks" :key="tick">
    <i class="grid-x" :class="{edge:tick===1}" :style="{left:tick*100+'%'}"><span>{{percent(tick*axisX,1)}}</span></i>
    <i class="grid-y" :style="{top:(1-tick)*100+'%'}"><span>{{percent(tick*tick*axisY,axisY<.001?4:axisY<.01?3:1)}}</span></i>
   </template>
   <button v-for="r in rows" :key="r.sample.id" :class="['pt',{fade:active&&r.type!==active}]"
      :aria-label="'#'+r.sample.id+' · '+tv(r.y)" :disabled="active&&r.type!==active" tabindex="-1"
      :style="{left:x(r.x)+'%',top:y(r.y)+'%',background:filters[r.type].color}"
      @mouseenter="hovered=r.sample.id" @click="emit('inspect',r.sample.id)"/>
   <template v-if="selection">
    <i class="guide-x" :style="{left:x(selection.x)+'%',top:y(selection.y)+'%'}"/>
    <i class="guide-y" :style="{width:x(selection.x)+'%',top:y(selection.y)+'%'}"/>
    <i class="ring" :style="{left:x(selection.x)+'%',top:y(selection.y)+'%',borderColor:filters[selection.type].color}"/>
    <span class="point-id" :style="{left:x(selection.x)+'%',top:y(selection.y)+'%',transform:x(selection.x)>80?'translate(-120%,-50%)':'translate(13px,-50%)'}">#{{selection.sample.id}}</span>
   </template>
  </div>
  <div class="axis-x">{{t('全维相对重建误差','Relative reconstruction error','Erreur de reconstruction relative')}}</div>
  <div class="selected" v-if="selection">
   <span><b>#{{selection.sample.id}}</b>　{{filters[selection.type].label}}</span>
   <span>{{t('重建误差','Error','Erreur')}} <b>{{percent(selection.x,2)}}</b></span>
   <span>TV <b>{{tv(selection.y)}}</b></span>
   <button class="vl-link" @click="emit('inspect',selection.sample.id)">{{t('查看概率','Predictions','Prédictions')}} <ArrowRightOutlined/></button>
  </div>
  <p class="vl-note">{{t('每个点对应一个诊断样本。横轴对比原表征与重建表征，纵轴衡量整组类别概率的改变。','Each dot pairs full-vector error with the change in class probabilities for one diagnostic example.','Chaque point relie l’erreur sur le vecteur complet à la variation des probabilités d’un exemple.')}}</p>
  <p v-if="rows.length<data.card.splits.diagnostic" class="vl-note">{{t('图中及筛选计数仅含前','Chart and filters show the first','Graphique et filtres limités aux premiers')}} {{rows.length}} / {{data.card.splits.diagnostic}}</p>
 </div>
</template>
<style scoped>
.filters,.selected{display:flex;align-items:center;gap:6px 14px;flex-wrap:wrap;color:var(--vl-muted)}
.filters button{display:flex;align-items:center;gap:6px;padding:4px 6px;border-radius:6px;font-size:12px}
.filters button:hover,.filters button[aria-pressed=true]{background:var(--soft);color:var(--accent)}
.filters i{width:8px;height:8px;border-radius:50%}
.axis-x,.axis-y{color:var(--vl-muted);font-size:12px;margin-top:12px}
.axis-x{text-align:center;margin:33px 0 14px}
.field{height:clamp(200px,25vh,340px);position:relative;margin:17px 28px 0 68px;background:linear-gradient(170deg,#f9fbfe,#f3f7fe)}
.grid-x,.grid-y,.guide-x,.guide-y{position:absolute;pointer-events:none;font:11px/1.3 'Segoe UI',sans-serif;color:#60728d}
.grid-x{border-left:1px solid #dce5f1;top:0;bottom:0}
.grid-y{border-top:1px solid #dce5f1;right:0;left:0}
.grid-x span{position:absolute;top:calc(100% + 6px);transform:translateX(-50%)}
.grid-x.edge span{transform:translateX(-96%)}
.grid-y span{position:absolute;right:calc(100% + 7px);transform:translateY(-50%)}
.pt,.ring{position:absolute;border-radius:50%;transform:translate(-50%,-50%)}
.pt{opacity:.72;width:9px;height:9px;border:1px solid #fff}
.pt:hover{opacity:1;z-index:1}
.pt.fade{opacity:.09;pointer-events:none}
.guide-x{bottom:0;border-left:2px solid #93a6c5}
.guide-y{left:0;border-top:2px solid #93a6c5}
.ring{pointer-events:none;width:16px;height:16px;border:1.5px solid}
.point-id{position:absolute;pointer-events:none;font:600 11px/1.5 'Segoe UI',sans-serif;padding:2px 7px;color:white;border-radius:5px;background:#243b68}
.selected{background:var(--soft);border-radius:9px;padding:11px 15px;font-size:13px}
.selected button{margin-left:auto}
</style>
