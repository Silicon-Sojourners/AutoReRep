<script setup lang="ts">
import {t} from "../i18n"
import {computed} from 'vue'
import {Table,type TableColumnsType} from 'ant-design-vue'
import type {Distribution} from '../api'
type Item=Distribution['classes'][number]
const props=defineProps<{data:Distribution}>()
const counts=computed(()=>props.data.classes.filter(c=>c.predicted>0))
const drop=(c:Item)=>c.recall==null||c.original_recall==null?null:c.recall-c.original_recall
const percent=({text}:{text:number|null})=>text==null?'—':text.toFixed(2)+'%'
const columns:TableColumnsType<Item>=[
 {get title(){return t('类别','Class','Classe')},dataIndex:'label',sorter:(a,b)=>a.label-b.label},
 {get title(){return t('实际','Actual','Réel')},dataIndex:'actual',align:'right'},
 {get title(){return t('预测','Predicted','Prédit')},dataIndex:'predicted',align:'right'},
 {get title(){return t('原召回率','Original recall','Rappel initial')},dataIndex:'original_recall',align:'right',customRender:percent},
 {get title(){return t('主方法召回率','Candidate recall','Rappel du candidat')},dataIndex:'recall',align:'right',customRender:percent,sorter:(a,b)=>(a.recall??-1)-(b.recall??-1)},
 {get title(){return t('变化 (pp)','Change (pp)','Écart (pt)')},key:'change',align:'right',sorter:(a,b)=>(drop(a)??0)-(drop(b)??0)}
]
</script>
<template>
 <details class="class-distribution">
  <summary>{{t('分类诊断','Class diagnostics','Diagnostic par classe')}} <span :class="data.missing.length?'warn':'muted'">{{t('主方法预测覆盖','Candidate predicts','Le candidat prédit')}} {{ counts.length }}/{{ data.classes.length }} {{t('类','classes','classes')}}</span></summary>
  <p v-if="counts.length===1&&data.classes.length>1" class="warn">{{t('全部样本均预测为类别','All predictions fell in class','Toutes les prédictions relèvent de la classe')}} {{ counts[0].label }}</p>
  <p v-if="data.missing.length" class="warn">{{t('未预测到的类别','Classes never predicted','Classes absentes des prédictions')}}　{{ data.missing.join(t('、',', ',', ')) }}</p>
  <div v-if="data.top_confusions.length" class="confusions">
    <span class="muted">{{t('常见错分（实际 → 预测）','Most common errors (actual → predicted)','Erreurs fréquentes (réel → prédit)')}}</span>
    <span v-for="pair in data.top_confusions.slice(0,5)" :key="pair.actual+'-'+pair.predicted">
      <b>{{ pair.actual }} → {{ pair.predicted }}</b>　{{ pair.count }} {{t('例','cases','cas')}}
    </span>
  </div>
  <p v-else>{{t('主方法没有错分样本。','The candidate made no classification errors.','Le candidat n’a commis aucune erreur de classification.')}}</p>
  <Table row-key="label" size="small" :data-source="data.classes" :columns="columns" :scroll="{x:500}" :pagination="data.classes.length>10?{pageSize:10,showSizeChanger:false,size:'small'}:false">
   <template #bodyCell="{column,record}">
    <span v-if="column.key==='change'" :class="{warn:(drop(record as Item)??0)<0}">
     {{ drop(record as Item)?.toFixed(2)??'—' }}
    </span>
   </template>
  </Table>
  <p class="small-note">{{t('召回率变化为主方法减原模型，单位为百分点。横线表示本组没有该类样本。','Recall change is candidate minus original in percentage points. A dash means this class is absent.','Écart de rappel en points entre candidat et origine. Un tiret indique une classe absente.')}}</p>
 </details>
</template>
<style scoped>
.class-distribution{padding-bottom:0}
.class-distribution summary{font-weight:600;color:#284659;font-size:15px}
.class-distribution summary span{font-weight:400;font-size:13px;margin-left:9px}
.class-distribution .warn{color:#ac632b}
.class-distribution p{margin-top:8px}
.confusions{display:flex;gap:6px 18px;flex-wrap:wrap;font-size:13px;color:#425c6d;margin-top:12px}
.class-distribution :deep(.ant-table){font-size:13px;margin-top:14px}
</style>
