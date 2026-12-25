<script setup lang="ts">
import {computed} from 'vue'
import {CheckCircleFilled,CloseCircleFilled} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {decimal,signed} from '../lab/model'
import {columns,isImage,label,winner,type SampleRow} from './samples'
import SamplePixels from './SamplePixels.vue'

const props=defineProps<{row:SampleRow}>()
const truth=computed(()=>props.row.truth[0])
const pixels=computed(()=>{
 const {input_shape:shape,input}=props.row
 if(shape.length===3){
  const values=isImage(shape,input)?input:input.map(v=>v/255)
  if(isImage(shape,values)&&(values===input||input.every(Number.isInteger)))return {shape,values}
 }
 // Feature-based models receive vectors. Use only the source image linked to this example.
 const preview=props.row.thumbnails?.find(item=>item.index===props.row.index)
 if(!preview)return
 const values=preview.pixels.map(v=>v/255)
 if(isImage(preview.shape,values))return {shape:preview.shape,values,preview:true}
})
const imageLabel=computed(()=>pixels.value?.preview?t('原始样本缩略图','Source thumbnail','Vignette source'):t('输入图像','Input image','Image d’entrée'))
const predictions=computed(()=>columns(props.row).filter(c=>c.key!=='truth').map(c=>{
 const top=winner(c.values)
 const confidence=c.values[top]
 return {
  key:c.key,method:c.label,color:c.color,top,correct:top===truth.value,
  probabilities:[confidence,c.values[truth.value]],
  tied:c.values.lastIndexOf(confidence)!==top
 }
}))
// Preserve small, nonzero probabilities and avoid rounding near-certainty to 100%.
const percent=(p:number)=>p<1&&p>.99999?'>99.999%':decimal(100*p)+'%'
const trueClassPair=computed(()=>{
 const {baseline,candidate}=props.row.arms
 if(predictions.value.length!==2||!baseline||!candidate)return
 const from=baseline[truth.value],to=candidate[truth.value]
 if(Number.isFinite(from)&&Number.isFinite(to))return {from,to,change:signed(100*(to-from))}
})
const ranked=computed(()=>{
 const probabilities=props.row.arms.baseline
 if(!pixels.value||predictions.value.length!==1||!probabilities)return []
 return probabilities.map((value,i)=>({value,i})).sort((a,b)=>b.value-a.value).slice(0,7)
})
</script>
<template>
 <div class="classification">
  <div class="class-layout" :class="{pictured:pixels}">
   <figure>
    <template v-if="pixels">
     <div class="input-label">
      {{imageLabel}}
      <span>{{pixels.shape.at(-1)}} × {{pixels.shape.at(-2)}}</span>
     </div>
     <SamplePixels :shape="pixels.shape" :values="pixels.values" mode="image" :label="imageLabel"/>
    </template>
    <figcaption>
     <span>{{t('数据集标注','Dataset label','Annotation du jeu')}}</span>
     <strong>{{label(row,truth)}}</strong>
     <small v-if="row.names?.[truth]">#{{truth}}</small>
    </figcaption>
   </figure>
   <div class="predictions" :class="{ranked:ranked.length,paired:trueClassPair}">
    <div v-if="trueClassPair" class="true-class">
     <span>{{t('本例真类概率变化','True class probability for this sample','Probabilité de la classe réelle pour cet exemple')}}</span>
     <b>{{percent(trueClassPair.from)}} → {{percent(trueClassPair.to)}}</b>
     <strong>{{trueClassPair.change}} {{t('个百分点','pp','points')}}</strong>
    </div>
    <table>
     <thead><tr>
      <th scope="col">{{t('方法','Method','Méthode')}}</th>
      <th scope="col">{{t('Top-1 预测','Top-1 prediction','Prédiction top-1')}}</th>
      <th scope="col">{{t('结果','Result','Résultat')}}</th>
      <th scope="col">{{t('Top-1 概率','Top-1 probability','Probabilité top-1')}}</th>
      <th scope="col">{{t('真类概率','True class probability','Probabilité de la classe réelle')}}</th>
     </tr></thead>
     <tbody><tr v-for="p in predictions" :key="p.key">
      <th scope="row"><i :style="{background:p.color}"/>{{p.method}}</th>
      <td>
       <strong>{{label(row,p.top)}}</strong>
       <small v-if="row.names?.[p.top]">#{{p.top}}</small>
      </td>
      <td>
       <span v-if="p.correct" class="status correct"><CheckCircleFilled aria-hidden="true"/>{{t('正确','Correct','Correct')}}</span>
       <span v-else class="status"><CloseCircleFilled aria-hidden="true"/>{{t('错误','Incorrect','Incorrect')}}</span>
      </td>
      <td v-for="(value,i) in p.probabilities" :key="i" :title="String(value)">
       <b>{{percent(value)}}</b>
       <div class="track" aria-hidden="true"><i :style="{width:value*100+'%',background:p.color}"/></div>
      </td>
     </tr></tbody>
    </table>
    <div class="distribution" v-if="ranked.length">
     <div v-for="{value,i} in ranked" :key="i" :class="{actual:i===truth}">
      <span>{{label(row,i)}}</span>
      <div class="track"><i :style="{width:value*100+'%'}"/></div>
      <span>{{percent(value)}}</span>
     </div>
    </div>
   </div>
  </div>
  <p v-if="predictions.some(p=>p.tied)">{{t('最高概率并列时，取类别编号最小的一项。','Ties are resolved by the lowest class ID.','En cas d’égalité, la classe de plus petit indice est retenue.')}}</p>
 </div>
</template>
<style scoped>
.classification{container-type:inline-size;font-size:13px;line-height:1.55;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
.class-layout{display:grid;gap:14px;align-items:start}
.pictured{grid-template-columns:clamp(176px,19%,210px) minmax(0,1fr)}
figure,.predictions{margin:0;border:1px solid var(--line);border-radius:10px;overflow:hidden}
figure{background:var(--canvas);padding:10px 13px}
.input-label,figcaption{display:flex;align-items:center;flex-wrap:wrap;gap:3px 9px}
.input-label{justify-content:space-between;margin-bottom:9px}
.input-label span,small{color:var(--muted);font-size:12px}
canvas{width:100%;aspect-ratio:1;image-rendering:pixelated}
.pictured figcaption{margin-top:10px}
figcaption strong{font-size:18px}
.predictions{overflow-x:auto;align-self:stretch}
.predictions.paired{display:flex;flex-direction:column}
.true-class{display:flex;align-items:baseline;flex-wrap:wrap;gap:6px 15px;padding:15px;border-bottom:1px solid var(--line);min-width:545px}
.true-class span{font-weight:550}
.true-class b{font-weight:500;margin-left:auto}
.true-class strong{font-size:16px;color:var(--tint)}
.paired table{height:auto;flex:1}
table{width:100%;height:100%;min-width:545px;border-collapse:collapse;table-layout:fixed;text-align:left;font:inherit}
th,td{padding:12px;font-weight:500}
thead th{background:var(--canvas);padding-block:10px}
th:first-child{width:22%}
th:nth-child(2),th:nth-child(3){width:20%}
tr>*:nth-last-child(-n+2){text-align:right}
tbody tr+tr{border-top:1px solid var(--line)}
tbody th{position:relative;padding-left:27px}
tbody th i{position:absolute;left:12px;top:calc(50% - 4px);width:8px;height:8px;border-radius:50%}
td strong,td b{font-size:14px}
td small{display:inline-block;margin-left:6px}
.status{display:inline-flex;align-items:center;gap:5px;border-radius:5px;padding:3px 7px;font-size:12px;color:#624699;background:#f2eefb;word-break:keep-all}
.correct{color:#10725d;background:#e5f6f1}
.track{height:5px;margin-top:5px;background:#e9eef6;border-radius:4px}
.track i{display:block;height:100%;border-radius:inherit}
.ranked table{height:auto}
.distribution{padding:10px 12px;border-top:1px solid var(--line)}
.distribution>div{display:grid;grid-template-columns:minmax(156px,30%) 1fr 88px;align-items:center;gap:16px;margin:4px 0}
.distribution span:last-child{text-align:right}
.distribution .track{height:7px;margin:0}
.distribution i{background:#6486d9}
.distribution .actual{color:#138672;font-weight:600}
.actual i{background:#109987}
p{color:var(--muted);margin-top:9px}
@container(max-width:920px){
 th,td{padding-inline:7px}
 tbody th{padding-left:20px}
 tbody th i{left:7px}
 .status{padding-inline:5px;gap:3px}
}
@container(max-width:760px){
 .pictured{grid-template-columns:minmax(0,1fr)}
 .pictured figure{display:grid;grid-template-columns:minmax(110px,170px) 1fr;gap:9px 17px;align-items:center}
 .input-label{margin:0}
 .pictured figcaption{grid-column:2;grid-row:1/3;margin:0}
 figcaption span{width:100%}
}
</style>
