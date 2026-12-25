<script setup lang="ts">
import MathLabel from '../components/MathLabel.vue'
import {computed} from 'vue'
import {ApartmentOutlined,ArrowRightOutlined,CheckCircleOutlined,ExperimentOutlined,PictureOutlined,ReadOutlined} from '@ant-design/icons-vue'
import {Empty} from 'ant-design-vue'
import {locale,t} from '../i18n'
import {type Study} from './model'
import {change,effect,measured,resultNode,trialFor,trialTitle,type StudyResults} from './studyResults'
import Narrative from './Narrative.vue'
import StudyProposal from './StudyProposal.vue'
import RunScore from './RunScore.vue'
import MetricDetails from './MetricDetails.vue'
import ImplementationReview from './ImplementationReview.vue'
import DecisionRecord from './DecisionRecord.vue'
import {decisionFor,roleText} from './hub'

const props=defineProps<{study:Study,results:StudyResults,selection:string}>()
const emit=defineEmits<{visit:[section:string,id?:string],knowledge:[id:string]}>()
const active=computed(()=>trialFor(props.study,props.selection))
const target=computed(()=>resultNode(props.study))
const selectedDecision=computed(()=>decisionFor(props.study,active.value?.id))
</script>
<template>
 <section class="panel recorded">
  <article>
   <RunScore :study="study" :results="results" @decision="emit('visit','hub',$event)"/>
   <details v-if="study.hub?.status==='closed'&&study.hub.reason" class="selection">
    <summary>{{t('收束依据 · Agent 原文','Closing rationale · Agent notes','Motif de clôture · Notes de l’agent')}}</summary>
    <Narrative :content="study.hub.reason"/>
   </details>
   <ImplementationReview v-if="results.implementation_review" :review="results.implementation_review" :candidate="results.selected"/>
   <MetricDetails v-if="results.final" :result="results.final" :unit="results.unit"/>
   <details v-if="results.selected&&(results.rationale||results.forecast)" class="selection">
    <summary>{{results.selected}} · {{t('选择依据与测试前预测','Selection and pre-test forecast','Choix et prévision avant test')}}</summary>
    <Narrative v-if="results.rationale" :content="results.rationale"/>
    <Narrative v-if="results.forecast" :content="results.forecast"/>
   </details>
   <section class="actions row">
    <button v-if="target" class="text-link" @click="emit('visit','hub',target)"><ApartmentOutlined/> {{target}} · Evidence Hub</button>
    <span class="grow"/>
    <button v-if="results.final&&results.sample_count" class="text-link" @click="emit('visit','gallery')"><PictureOutlined/> {{t('查看测试样本','View test samples','Exemples de test')}} <ArrowRightOutlined/></button>
   </section>
   <section class="trials">
    <header class="row">
     <h3><ExperimentOutlined/>{{t('训练候选','Training candidates','Candidats sur entraînement')}}</h3>
     <span class="note">n = {{results.train_count.toLocaleString(locale())}}</span>
     <div class="grow"/>
     <button class="text-link" @click="emit('visit','visual',active?.id)">{{t('对比可视化','Compare visually','Comparer sur le graphique')}} <ArrowRightOutlined/></button>
    </header>
    <div v-if="results.trials.length" class="table">
     <div class="titles"><span>{{t('方案','Trial','Essai')}}</span><span>{{t('基线','Baseline','Référence')}}</span><span>{{t('候选','Candidate','Candidat')}}</span><span>{{t('改善量','Gain','Gain')}}</span></div>
     <button v-for="d in results.trials" :key="d.id" :aria-pressed="d.id===active?.id" @click="emit('visit','evidence',d.id)">
      <span class="trial-label"><b>{{d.id}}</b> <span v-if="d.role" class="role">{{roleText(d.role)}}</span>
       <small v-if="results.selected===d.id"><CheckCircleOutlined/> {{t('已选','Selected','Retenu')}}</small>
       <span class="trial-name"><MathLabel :text="trialTitle(d)"/></span>
      </span>
      <span>{{measured(d.result.baseline,results.unit)}}</span><span>{{measured(d.result.candidate,results.unit)}}</span>
      <b :class="{loss:effect(d.result,results.higher)<0,neutral:d.result.baseline===d.result.candidate}">{{change(effect(d.result,results.higher),results.unit)}}</b>
     </button>
    </div>
    <Empty v-else :description="t('暂无已测候选','Awaiting measurements','En attente des mesures')"/>
   </section>
   <section v-if="results.review" class="review">
    <h3><ReadOutlined/>{{t('实验审阅','Review','Examen')}}</h3>
    <Narrative :content="results.review"/>
   </section>
  </article>
  <aside v-if="active" :key="active.id">
   <div class="row">
    <button class="text-link" @click="emit('visit','design',active.hypothesis)">{{active.hypothesis}} · {{t('研究假设','Hypothesis','Hypothèse')}}</button>
    <div class="grow"/>
    <button class="text-link" @click="emit('visit','hub',active.id)">Evidence Hub <ArrowRightOutlined/></button>
   </div>
   <DecisionRecord v-if="selectedDecision" class="trial-judgment" :decision="selectedDecision" :unit="results.unit" compact @open="emit('visit','hub',$event)"/>
   <details v-if="selectedDecision" :key="selectedDecision.id" class="analysis">
    <summary>{{t('审计与配对对照','Audit and matched controls','Audit et témoins appariés')}} · {{selectedDecision.id}}</summary>
    <DecisionRecord :decision="selectedDecision" :unit="results.unit"/>
   </details>
   <StudyProposal :trial="active" :results="results" :decision="selectedDecision" @knowledge="emit('knowledge',$event)"/>
  </aside>
 </section>
</template>
<style scoped>
.recorded{display:grid;height:100%;min-height:360px;grid-template-columns:minmax(0,1fr) clamp(345px,35%,610px);grid-template-rows:minmax(0,1fr);font-size:14px;color:var(--text)}
article:only-child{grid-column:1/-1}
article,aside{min-width:0;overflow:auto;scrollbar-gutter:stable;overscroll-behavior:contain}
aside{border-left:1px solid var(--line);padding:var(--gutter)}
aside>.row{padding-bottom:13px;border-bottom:1px solid var(--line);margin-bottom:14px}
.trial-judgment{margin-bottom:15px}
.role{color:var(--text);font-size:12px;margin-left:5px}
.trial-label b{font:600 13px/1.5 Consolas,monospace}
.trial-name{display:block;color:var(--muted);font-size:12px;margin-top:3px;line-height:1.5}
.table button[aria-pressed=true] .trial-name{color:var(--text)}
.analysis{margin-bottom:16px;font-size:13px}
.analysis summary{color:var(--tint);cursor:pointer}
.analysis[open] summary{margin-bottom:12px}
article>.details{margin:0 var(--gutter) 14px;padding-top:12px;border-top:1px solid var(--line)}
article>.implementation-review{margin-inline:var(--gutter)}
.selection{margin:0 var(--gutter) 14px;border:0;padding:0}
.selection summary{cursor:pointer;color:var(--tint);font-size:13px}
.selection[open] summary{margin-bottom:10px}
.actions{padding:0 var(--gutter) 16px}
.actions:not(:has(button)){display:none}
.trials,.review{padding:18px var(--gutter);border-top:1px solid var(--line)}
h3{font-size:15px}
.table{margin-top:14px;font-size:13px;font-variant-numeric:tabular-nums;border:1px solid var(--line);border-radius:9px;overflow:hidden}
.table>*{display:grid;grid-template-columns:minmax(0,1fr) 16% 16% 21%;gap:9px;padding:12px 14px;align-items:center;width:100%;text-align:right;overflow-wrap:anywhere;line-height:1.55}
.table>*>span:first-child{text-align:left}
.table button{border-top:1px solid var(--line);color:var(--text)}
.table button:hover{background:var(--canvas)}
.table button[aria-pressed=true]{background:color-mix(in srgb,var(--soft) 70%,white)}
.table button:focus-visible{outline-offset:-2px}
.table button[aria-pressed=true]{box-shadow:inset 3px 0 var(--accent)}
.titles{background:var(--canvas);color:var(--muted)}
.table small{white-space:nowrap;color:var(--tint);margin-left:6px;font-size:12px}
.table button>b{color:#087b71}
.table button>b.loss{color:#6552a5}
.table button>b.neutral{color:var(--muted)}
.review h3{margin-bottom:12px}
@container(max-width:1100px){.recorded{grid-template-columns:minmax(0,1fr) 330px}.table>*{padding:10px;gap:6px}}
@media(max-height:950px){
 .table{margin-top:10px}
 .table>*{padding-block:10px}
 .trials,.review{padding-block:13px}
 .actions{padding-bottom:11px}
 article>.details,.selection{margin-bottom:10px;padding-bottom:0}
}
</style>
