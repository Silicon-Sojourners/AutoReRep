<script setup lang="ts">
import {computed} from 'vue'
import {DatabaseOutlined,DeploymentUnitOutlined,FundOutlined,TableOutlined} from '@ant-design/icons-vue'
import {locale,t} from '../i18n'
import {measure} from '../lab/model'
import type {Study} from './model'

const props=defineProps<{study:Study}>()
const result=computed(()=>props.study.study_results)
</script>

<template>
 <dl v-if="study.project.dataset||result" class="study-context">
  <template v-if="study.project.dataset">
   <dt><DatabaseOutlined/>{{t('数据集','Dataset','Données')}}</dt>
   <dd>{{study.project.dataset}}</dd>
  </template>
  <template v-if="result?.model">
   <dt><DeploymentUnitOutlined/>{{t('研究模型','Model under study','Modèle étudié')}}</dt>
   <dd>{{result.model}}</dd>
  </template>
  <template v-if="result">
   <dt><FundOutlined/>{{t('主指标','Primary metric','Indicateur principal')}}</dt>
   <dd>{{measure(result.metric)}} {{result.higher?'↑':'↓'}}</dd>
   <dt><TableOutlined/>{{t('样本规模','Samples','Échantillons')}}</dt>
   <dd>{{t('训练','Train','Entraînement')}} {{result.train_count.toLocaleString(locale())}} · {{t('测试','Test','Test')}} {{result.test_count.toLocaleString(locale())}}</dd>
  </template>
 </dl>
</template>

<style scoped>
.study-context{display:grid;grid-template-columns:minmax(98px,auto) minmax(54%,1fr);padding:17px 20px;gap:12px 20px;background:var(--canvas);border-radius:10px;margin:24px 0 0;font-size:14px;line-height:1.65}
.study-context dt{color:var(--muted);display:flex;align-items:baseline;gap:9px}
.study-context dd{color:var(--ink);line-height:inherit}
</style>
