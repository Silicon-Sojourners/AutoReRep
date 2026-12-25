<script setup lang="ts">
import {computed} from 'vue'
import {locale,t} from '../i18n'
import {measure} from '../lab/model'
import {change,measured,signedMeasurement,type TrialReading} from './studyResults'
const props=defineProps<{result:TrialReading,unit:string,compact?:boolean}>()
const info=computed(()=>props.result.details)
const number=(n:number)=>n.toLocaleString(locale())
const pairs=computed(()=>{
 const d=info.value
 if(!d)return []
 const rows:{name:string,values:number[],unit:string}[]=[]
 function add(name:string,values:number[]|undefined,unit:string){
  if(values?.length===2&&values.every(Number.isFinite))rows.push({name,values,unit})
 }
 add(measure('accuracy'),d.accuracy,'%')
 add(measure('balanced_accuracy'),d.balanced_accuracy,'%')
 add(measure('foreground_iou'),d.foreground_iou,'%')
 add(measure('peak_mae'),d.peak_mae,props.unit)
 add(measure('precision_at_1'),d.precision_at_1,'%')
 add(measure('cross_entropy'),d.cross_entropy,'')
 add(t('误差中位数','Median error','Erreur médiane'),d.median_mm,'mm')
 add(t('平均平移误差','Mean translation error','Erreur de translation moyenne'),d.mean_translation_mm,'mm')
 for(const [key,b] of Object.entries(d.baseline??{})){
   const c=d.candidate?.[key]
   if(c!=null)add(measure(key),[b,c],props.unit)
 }
 return rows
})
const counts=computed(()=>{
 const d=info.value
 return [
  [t('类别','Classes','Classes'),d?.categories??d?.classes],
  [t('图像','Images','Images'),d?.images],
  [t('配对','Pairs','Paires'),d?.pairs],
  [t('预测变化','Predictions changed','Prédictions modifiées'),d?.changed],
  [t('纠正像素','Pixels fixed','Pixels corrigés'),d?.corrected_pixels],
  [t('新增错分像素','New pixel errors','Nouvelles erreurs de pixels'),d?.spoiled_pixels]
 ].flatMap(([name,value])=>typeof value==='number'?[{name:String(name),value}]:[])
})
const scenes=computed(()=>Object.entries(info.value?.scenes??{}))
const guard=computed(()=>info.value?.guard_ok??info.value?.foreground_preserved)
const visible=computed(()=>pairs.value.length||counts.value.length||scenes.value.length||info.value?.uncertainty||info.value?.block60||guard.value!=null)
</script>
<template>
 <details class="details" v-if="info&&visible" :open="!compact">
  <summary>{{t('分项测量','Metric breakdown','Mesures détaillées')}}</summary>
  <dl>
   <div v-for="r in pairs" :key="r.name"><dt>{{r.name}}</dt><dd>{{measured(r.values[0],r.unit)}} → {{measured(r.values[1],r.unit)}}</dd></div>
   <div v-for="r in counts" :key="r.name"><dt>{{r.name}}</dt><dd>{{number(r.value)}}</dd></div>
   <div v-if="guard!=null">
    <dt>{{t('辅助指标','Secondary metric','Mesure secondaire')}}</dt>
    <dd>{{guard?t('未退化','No degradation','Sans dégradation'):t('出现退化','Degraded','Dégradation')}}</dd>
   </div>
   <div v-if="info.block60?.length===2"><dt>{{t('分块区间','Block interval','Intervalle par bloc')}} · 60</dt><dd>[{{info.block60.map(signedMeasurement).join(', ')}}] {{unit}}</dd></div>
  </dl>
  <div v-for="[scene,row] in scenes" :key="scene" class="scene">
   <b>{{scene}} <small v-if="scene===info.primary">{{t('主场景','Primary scene','Scène principale')}}</small></b>
   <span>{{number(row.valid_points)}} {{t('有效点','valid points','points valides')}}</span>
   <strong>{{measured(row.baseline,unit)}} → {{measured(row.candidate,unit)}}</strong>
   <details v-if="row.view_gains?.length">
    <summary>{{t('按视角查看改善量','Gain by view','Gain par vue')}}</summary>
    <p v-for="(v,i) in row.view_gains" :key="i">{{i+1}} · {{change(v,unit)}} <span v-if="row.leave_one_view_out?.[i]!=null"> · {{t('去除此视角后','Without this view','Sans cette vue')}} {{change(row.leave_one_view_out[i],unit)}}</span></p>
   </details>
  </div>
  <p v-if="info.uncertainty">{{info.uncertainty}}</p>
 </details>
</template>
<style scoped>
.details{margin:0;font-size:13px;color:var(--text);line-height:1.6;font-variant-numeric:tabular-nums;container-type:inline-size}
.details summary{cursor:pointer;color:var(--tint)}
dl{margin:10px 0 0;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 24px}
dl:empty{display:none}
dl div,.scene{display:flex;align-items:baseline;gap:5px 12px;justify-content:space-between;flex-wrap:wrap}
dt,.scene span,p{color:var(--muted)}
dd{margin:0;font-weight:550}
.scene,p{margin-top:9px}
.scene small{color:var(--tint);font-size:12px;margin-left:7px}
.scene details{flex-basis:100%;margin:0;padding:0;border:none}
@container(max-width:600px){dl{grid-template-columns:minmax(0,1fr)}}
</style>
