<script setup lang="ts">
import {computed} from 'vue'
import type {Run} from '../api'
import {t} from '../i18n'
import Article from '../components/Article.vue'
import {goalLabel,type LabCard} from './model'
const props=defineProps<{run:Run}>()
const scale=computed(()=>props.run.lab?.initial_scale)
const card=computed(()=>props.run.card as LabCard|null)
</script>
<template>
 <section class="ol-brief">
  <h3>{{run.brief?goalLabel(run):t('研究问题','Question','Question')}}</h3>
  <Article :content="run.brief?.objective||run.question"/>
  <template v-if="run.brief">
   <h3>{{t('成功条件','Success criteria','Critères de réussite')}}</h3>
   <Article :content="run.brief.success"/>
   <h3>{{t('研究范围','Scope','Périmètre')}}</h3>
   <Article :content="run.brief.scope"/>
  </template>
  <template v-if="card?.materials?.length">
   <h3>{{t('导入材料','Imported materials','Documents importés')}}</h3>
   <ul><li v-for="(note,i) of card.materials" :key="i"><Article :content="note"/></li></ul>
  </template>
  <template v-if="scale">
   <h3>{{t('训练前 · 拟合区','Before training · fit split','Avant apprentissage · partition d’entraînement')}}</h3>
   <dl class="ol-initial">
    <div><dt>{{t('隐藏层标准差','Hidden std. dev.','Écart-type caché')}}</dt><dd>{{scale.hidden_std.toPrecision(4)}}</dd></div>
    <div><dt>{{t('隐藏层零值占比','Zero activations','Activations nulles')}}</dt><dd>{{(scale.hidden_zero_fraction*100).toFixed(2)}}%</dd></div>
    <div><dt>{{t('输出均方值','Mean square output','Carré moyen en sortie')}}</dt><dd>{{scale.output_mean_square.toPrecision(4)}}</dd></div>
    <div><dt>{{t('输出标准差','Output std. dev.','Écart-type en sortie')}}</dt><dd>{{scale.output_std.toPrecision(4)}}</dd></div>
   </dl>
  </template>
 </section>
</template>
<style scoped>
.ol-brief{font-size:14px;color:var(--text);line-height:1.75;min-width:0}
.ol-brief h3{font-size:14px;margin:16px 0 5px;color:var(--ink)}
.ol-brief h3:first-child{margin-top:0}
.ol-brief ul{margin:0;padding-left:18px}
.ol-brief li+li{margin-top:5px}
.ol-brief li::marker{color:var(--accent)}
.ol-initial{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:0;padding:14px 16px;background:var(--soft,#f3f6fb);border-radius:9px}
.ol-initial dt{font-size:12px;color:var(--muted);line-height:1.5}
.ol-initial dd{font-size:16px;font-weight:600;font-variant-numeric:tabular-nums;margin:2px 0 0;color:var(--ink)}
</style>
