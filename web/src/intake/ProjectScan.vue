<script setup lang="ts">
import {computed} from 'vue'
import {DeploymentUnitOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import type {ProjectFacts} from '../lab/model'

const props=defineProps<{facts:ProjectFacts}>()
const rows=computed(()=>[
  [t('算子','Operators','Opérateurs'),props.facts.operators],
  [t('训练线索','Training calls','Appels d’entraînement'),props.facts.training]
] as const)
</script>
<template>
 <div class="project-scan">
   <div><DeploymentUnitOutlined/> PyTorch
     <span>{{facts.files}} {{t('个 Python 文件','Python files','fichiers Python')}}</span>
     <span>{{facts.models}} {{t('个模型候选','model candidates','modèles candidats')}}</span>
     <span>{{facts.checkpoint?.toUpperCase()||t('未附权重','No checkpoint','Sans poids')}}</span>
   </div>
   <dl>
    <template v-for="[title,items] in rows" :key="title">
      <dt>{{title}}</dt>
      <dd v-if="items.length"><code v-for="item in items" :key="item">{{item}}</code></dd>
      <dd v-else>{{t('未识别','Not detected','Non détecté')}}</dd>
    </template>
   </dl>
 </div>
</template>
<style scoped>
.project-scan{font-size:13px;color:var(--text);margin:12px 0}
.project-scan>div,.project-scan dd{display:flex;align-items:center;flex-wrap:wrap;gap:5px 8px}
.project-scan>div{font-weight:600;color:var(--tint)}
.project-scan>div>span:not(.anticon){font-weight:400;color:var(--text);padding-left:9px;border-left:1px solid var(--line)}
dl{margin:10px 0 0;display:grid;grid-template-columns:minmax(4em,max-content) 1fr;gap:6px 10px;align-items:baseline}
dt,dd{margin:0;font-weight:400;font-size:12px;color:var(--muted)}
dt{max-width:9em}
code{font-size:12px;color:var(--text);background:var(--soft);border-radius:4px;padding:2px 5px;overflow-wrap:anywhere}
</style>
