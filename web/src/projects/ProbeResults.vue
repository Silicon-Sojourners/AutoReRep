<script setup lang="ts">
import {computed} from 'vue'
import {ApartmentOutlined,ArrowRightOutlined,PictureOutlined} from '@ant-design/icons-vue'
import {probeBatch} from './samples'
import EvidenceReadings from '../lab/EvidenceReadings.vue'
import {t} from '../i18n'
import {evidenceLabel,type Evidence,type Study} from './model'
import {panelReading} from './performance'
import PerformanceSignal from './PerformanceSignal.vue'
import Narrative from './Narrative.vue'
const props=defineProps<{study:Study,probes:Evidence[],selection?:string}>()
defineEmits<{open:[id:string],select:[id:string],samples:[id:string]}>()
const selected=computed(()=>props.probes.find(e=>e.id===props.selection)??props.probes.findLast(e=>e.checks?.length)??props.probes.at(-1))
const hypothesis=computed(()=>props.study.hypotheses?.find(h=>h.id===selected.value?.hypothesis))
const entries=computed(()=>props.probes.map(e=>({e,reading:panelReading(e)})))
</script>
<template>
 <section class="panel probe-results" v-if="selected&&!study.retired">
  <header class="box-head row">
   <h3><ApartmentOutlined/>{{t('假设检验','Hypothesis tests','Tests d’hypothèses')}} · {{probes.length}}</h3>
   <div class="grow"/>
   <button v-if="probeBatch(selected)" class="text-link" @click="$emit('samples',selected.id)"><PictureOutlined/> {{t('浏览样本','Browse samples','Voir les exemples')}}</button>
   <button class="text-link" @click="$emit('open',selected.id)">Evidence Hub <ArrowRightOutlined/></button>
  </header>
  <div class="split">
   <nav>
    <button v-for="{e,reading} in entries" :key="e.id" :aria-pressed="selected.id===e.id" @click="$emit('select',e.id)">
     <span class="row"><b>{{e.hypothesis}} · {{e.id}}</b><span v-if="reading" class="tag-state" :class="e.performance?.status">{{reading.status}}</span></span>
     <strong v-if="reading">{{reading.gainLabel}} · {{reading.effect}}{{reading.unit}}</strong>
     <span>{{evidenceLabel(e)}}</span>
     <span v-if="!reading" class="clip-two">{{e.summary}}</span>
    </button>
   </nav>
   <article :key="selected.id">
    <PerformanceSignal :evidence="selected"/>
    <details :open="!selected.performance">
     <summary>{{t('原假设与检验记录','Original hypothesis and test record','Hypothèse et test d’origine')}}</summary>
     <Narrative v-if="hypothesis" :content="hypothesis.claim"/>
     <p class="summary">{{selected.summary}}</p>
    </details>
    <EvidenceReadings :evidence="selected"/>
    <details v-if="selected.analysis">
     <summary>{{t('独立分析','Independent analysis','Analyse indépendante')}}</summary>
     <Narrative :content="selected.analysis"/>
    </details>
    <p class="note">{{t('这里衡量假设预测。干预效果由另一批样本独立评测。','This tests the hypothesis. Interventions are evaluated on separate samples.','Ce test porte sur l’hypothèse. Les interventions sont évaluées sur des échantillons distincts.')}}</p>
   </article>
  </div>
 </section>
</template>
<style scoped>
.split{display:grid;grid-template-columns:minmax(215px,26%) minmax(0,1fr);line-height:1.65;color:var(--text)}
nav{padding:10px;background:var(--canvas);border-right:1px solid var(--line);overflow:auto;max-height:610px}
nav button{display:grid;width:100%;border:1px solid transparent;gap:7px;padding:14px;border-radius:9px;overflow-wrap:anywhere;font-size:13px}
nav b{color:var(--accent);margin-right:auto}
nav button[aria-pressed=true]{background:white;border-color:var(--halo)}
nav button:hover{background:white}
article{padding:var(--gutter);min-width:0;font-size:14px;overflow-wrap:anywhere}
.summary{font-size:13px;margin-top:8px}
.readings{margin-block:18px;padding-top:14px;border-top:1px solid var(--line)}
summary{margin-block:9px}
.note{border-top:1px solid var(--line);margin-top:15px;padding-top:13px}
</style>
