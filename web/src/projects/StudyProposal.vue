<script setup lang="ts">
import Article from '../components/Article.vue'
import MathLabel from '../components/MathLabel.vue'
import {computed,ref,watch} from 'vue'
import {BookOutlined,CodeOutlined,FunctionOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import PythonSource from '../lab/PythonSource.vue'
import Narrative from './Narrative.vue'
import MetricDetails from './MetricDetails.vue'
import {roleText,type HubDecision} from './hub'
import {bounds,change,designNote,effect,fitReading,measured,readingScope,trialTitle,type StudyTrial,type StudyResults} from './studyResults'
const props=defineProps<{trial:StudyTrial,results:StudyResults,decision?:HubDecision}>()
defineEmits<{knowledge:[id:string]}>()
const reading=computed(()=>fitReading(props.trial,props.decision))
const bundle=computed(()=>props.trial.bundle)
const roles=computed(()=>[
 [t('主方法','Specialist','Méthode principale'),bundle.value?.specialist],
 [t('基线','Baseline','Référence'),bundle.value?.baseline],
 [t('复核','Confirmation','Confirmation'),bundle.value?.confirmation]
].filter(x=>x[1]))
const files=computed(()=>new Map([['candidate.py',props.trial.code],...Object.entries(props.trial.modules??{}).filter(([name])=>name!=='candidate.py')]))
const file=ref('candidate.py')
watch(()=>props.trial.id,()=>{file.value='candidate.py'})
</script>
<template>
 <div class="proposal">
  <div v-if="results.implementation_review?.verdict==='discrepancy' && trial.id===results.selected" class="source-note">
   {{t('以下为实验前的设计与原始记录，实际执行差异见左侧复核。','Original design and notes. See the implementation review for deviations.','Projet et notes d’origine. Les écarts sont précisés dans la vérification du code.')}}
  </div>
  <h3><FunctionOutlined/> <MathLabel :text="trial.id+' · '+trialTitle(trial)"/></h3>
  <div v-if="trial.role||trial.expected" class="role">
   <strong>{{trial.hypothesis}} · {{roleText(trial.role)}}</strong>
   <span v-if="trial.expected">{{t('事前方向','Predicted effect','Sens prévu')}} · {{trial.expected==='better'?t('改善','Better','Amélioration'):trial.expected==='worse'?t('退化','Worse','Dégradation'):t('不变','Unchanged','Inchangé')}}</span>
  </div>
  <div v-if="reading" class="training">
   <b>{{t('训练集','Training','Entraînement')}}</b>
   <span class="note">{{readingScope(reading,results.train_count)}}</span>
   <span>{{measured(reading.baseline,results.unit)}} → {{measured(reading.candidate,results.unit)}}</span>
   <strong>{{change(effect(reading,results.higher),results.unit)}}</strong>
   <span v-if="reading.interval">{{bounds(reading,results.unit)}}</span>
  </div>
  <div v-if="trial.units?.length" class="units">
   <b><BookOutlined/> {{t('设计参考','Design references','Références de conception')}}</b>
   <span v-for="pair in trial.units" :key="pair">
    <template v-for="(id,i) in pair.split('/')" :key="id"><span v-if="i"> / </span><button class="text-link" @click="$emit('knowledge',id)">{{id}}</button></template>
   </span>
   <small class="note">{{designNote()}}</small>
  </div>
  <MetricDetails v-if="reading" :result="reading" :unit="results.unit" compact/>
  <details v-if="bundle">
   <summary>{{t('方法组合','Method bundle','Combinaison de méthodes')}} {{bundle.id}} · {{bundle.eligible?t('满足前提','Prerequisites met','Prérequis satisfaits'):t('仅探索','Exploratory','Exploratoire')}}</summary>
   <dl v-if="roles.length" class="bundle">
    <template v-for="[label,key] in roles" :key="label">
     <dt>{{label}}</dt>
     <dd><button v-if="key" class="text-link" @click="$emit('knowledge',key)">{{key}}</button></dd>
    </template>
   </dl>
   <ul v-if="bundle.controls?.length"><li v-for="control in bundle.controls" :key="control"><MathLabel :text="control"/></li></ul>
   <Narrative v-if="bundle.reason" :content="bundle.reason"/>
   <Narrative v-if="bundle.limitation&&bundle.limitation!==bundle.reason" :content="bundle.limitation"/>
  </details>
  <div v-if="trial.formula" class="formula">
   <Article :content="trial.formula" formula/>
   <details>
    <summary>{{t('公式原文','Original formula','Formule originale')}}</summary>
    <code>{{trial.formula}}</code>
   </details>
  </div>
  <details v-if="trial.derivation||trial.rival||trial.falsifier">
   <summary>{{t('推导与反证条件','Derivation and falsification','Dérivation et réfutation')}}</summary>
   <Narrative v-if="trial.derivation" :content="trial.derivation"/>
   <div v-if="trial.rival"><b>{{t('竞争解释','Rival explanation','Explication concurrente')}}</b><Narrative :content="trial.rival"/></div>
   <div v-if="trial.falsifier"><b>{{t('反证条件','Falsifier','Critère de réfutation')}}</b><Narrative :content="trial.falsifier"/></div>
  </details>
  <div v-if="trial.forecast"><b>{{t('事前预测','Prediction','Prévision')}}</b><Narrative :content="trial.forecast"/></div>
  <div v-if="trial.analysis"><b>{{t('结果解释','Interpretation','Interprétation')}}</b><Narrative :content="trial.analysis"/></div>
  <details v-if="trial.next_step">
   <summary>{{t('下一步计划','Next step','Étape suivante')}}</summary>
   <Narrative :content="trial.next_step"/>
  </details>
  <details v-if="trial.code">
   <summary><CodeOutlined/> {{t('查看候选代码','View candidate code','Code du candidat')}} · {{files.size}}</summary>
   <div class="module-list">
    <button v-for="name in files.keys()" :key="name" :aria-pressed="name===file" @click="file=name">{{name}}</button>
   </div>
   <PythonSource :key="file" :text="files.get(file)??''"/>
  </details>
 </div>
</template>
<style scoped>
.source-note{font-size:12px;line-height:1.65;color:var(--muted);background:var(--canvas);padding:9px 12px;border-radius:7px}
.proposal{display:flex;flex-direction:column;align-items:stretch;gap:15px;min-width:0;width:100%;color:var(--text);line-height:1.65;font-size:14px;overflow-wrap:anywhere}
.proposal h3{line-height:1.55;font-size:16px;margin:0;align-items:baseline;text-wrap:pretty}.proposal h3>.anticon{flex:none}
.training,.units{display:flex;align-items:center;gap:6px 13px;flex-wrap:wrap;font-size:13px}
.role{display:flex;flex-wrap:wrap;gap:4px 12px;color:var(--muted);font-size:13px}
.role strong{color:var(--tint)}
.bundle{display:grid;grid-template-columns:34% 1fr;gap:6px;font-size:13px}
.training{font-variant-numeric:tabular-nums}
.units,.training strong,summary{color:var(--tint)}
.units .note{flex-basis:100%;font-size:12px}
.module-list{display:flex;flex-wrap:wrap;gap:4px;padding:7px;background:var(--canvas);border-radius:8px 8px 0 0}
.module-list button{color:var(--text);padding:4px 8px;border-radius:5px;font:13px/1.5 Consolas,monospace;overflow-wrap:anywhere}
.module-list button[aria-pressed=true],.module-list button:hover{background:white;color:var(--tint)}
.formula{background:var(--canvas);padding:12px 15px;border-radius:8px;min-width:0;max-width:100%;overflow:auto}
.proposal .formula details{margin-top:10px;font-size:12px}
.formula :deep(.kb-article){line-height:1.9}
.formula code{font:13px/1.65 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
.proposal b+.narrative{margin-top:5px}
.proposal details{margin-top:0;padding:10px 0 0}
summary{cursor:pointer}
details[open] summary{margin-bottom:10px}
details>div{margin-top:12px}
</style>
