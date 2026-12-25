<script setup lang="ts">
import {computed} from 'vue'
import {BookOutlined,ArrowRightOutlined,ReadOutlined,DotChartOutlined,BarChartOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import Article from '../components/Article.vue'
import EvidencePair from './EvidencePair.vue'
import {sourceGroups,type TaskStudy,type EvidenceStep} from './research'
import type {Trial} from './model'
const props=defineProps<{study:TaskStudy,trial:Trial,record?:EvidenceStep}>()
defineEmits<{visit:[view:string,id:string],knowledge:[key:string]}>()
const notes=computed(()=>[
 [t('现象与初步判断','Observation','Observation'),props.study.diagnosis],
 [t('竞争解释','Alternative','Autre explication'),props.trial.plan.alternative],
 [t('事前预测','Prediction','Prévision'),props.study.prediction],
 [t('检验量','Witness','Grandeur à mesurer'),props.trial.plan.witness],
 [t('实验设计','Procedure','Protocole'),props.study.procedure],
 [t('比较对象','Comparators','Comparaisons'),props.study.controls]
].filter(row=>row[1]))
</script>
<template>
 <div class="ol-layout task-study">
  <section class="panel ol-body">
   <h3><ReadOutlined/>{{trial.id}} · {{trial.plan.title}}</h3>
   <div class="line" v-for="([name,text],i) in notes" :key="name">
    <span>{{i+1}}</span><div><h4>{{name}}</h4><Article :content="text"/></div>
   </div>
   <p v-if="!notes.length" class="ol-help">{{trial.state}}</p>
  </section>
  <aside class="ol-stack">
   <section class="panel ol-body">
    <h3><DotChartOutlined/>{{t('实测与判断','Findings','Constats')}}</h3>
    <EvidencePair v-if="record" :effect="record.effect" :mechanism="record.mechanism"/>
    <Article :content="study.observed||trial.audit?.summary||trial.state"/>
    <Article v-if="record?.reason&&record.reason!==study.observed" :content="record.reason"/>
    <details v-if="trial.analysis">
     <summary>{{t('Agent 对结果的解读','Agent interpretation','Interprétation de l’agent')}}</summary>
     <Article :content="trial.analysis"/>
     <template v-if="trial.alternative"><h4>{{t('其他解释','Other explanations','Autres explications')}}</h4><Article :content="trial.alternative"/></template>
     <template v-if="trial.next_question"><h4>{{t('下一问题','Next question','Question suivante')}}</h4><Article :content="trial.next_question"/></template>
    </details>
    <button v-if="trial.audit" class="text-link" @click="$emit('visit','evidence',trial.id)">
     <BarChartOutlined/> {{t('对比各项指标','Compare metrics','Comparer les mesures')}} <ArrowRightOutlined/>
    </button>
   </section>
   <section class="panel ol-body" v-if="study.sources?.length">
    <h3><BookOutlined/>{{t('研究单元','Research units','Unités de recherche')}}</h3>
    <div class="source" v-for="source in sourceGroups(study.sources)" :key="source.id">
     <button class="text-link" @click="$emit('knowledge',source.id)">{{source.title||source.id}} <ArrowRightOutlined/></button>
     <div v-for="(item,i) in source.items" :key="i">
      <button class="method-link" v-if="item.method" @click="$emit('knowledge',item.method)">{{item.method}} <ArrowRightOutlined/></button>
      <Article :content="item.role"/>
     </div>
    </div>
   </section>
  </aside>
 </div>
</template>
<style scoped>
.task-study{overflow-wrap:anywhere}
.line{display:flex;align-items:baseline;gap:12px;padding-top:12px}
.line>span{line-height:24px;min-width:24px;background:var(--soft);color:var(--tint);border-radius:50%;font-weight:600;font-size:12px;text-align:center}
.line h4{font-size:15px;color:var(--ink);margin:0}
.line>div{min-width:0}
.kb-article{margin:9px 0 12px;line-height:1.75}
.source+.source{padding-top:14px;border-top:1px solid var(--line)}
.source .kb-article{color:var(--text);font-size:13px}
.method-link{display:inline-flex;align-items:center;gap:8px;margin-top:8px;color:var(--tint);background:var(--soft);padding:3px 7px;border-radius:5px;font-size:12px}
details{margin:10px 0 16px}
summary{cursor:pointer;color:var(--tint)}
</style>
