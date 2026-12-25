<script setup lang="ts">
import MathLabel from '../components/MathLabel.vue'
import {computed} from 'vue'
import {AimOutlined,DatabaseOutlined,DeploymentUnitOutlined,ArrowRightOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {type Study} from './model'
import Narrative from './Narrative.vue'
const props=defineProps<{study:Study}>()
defineEmits<{visit:[tab:string,id?:string]}>()
const g=computed(()=>props.study.grounding)
const sections=computed(()=>{
 const task=g.value?.task,model=g.value?.model,data=g.value?.data
 return [
  {title:t('任务与判据','Task and criteria','Tâche et critères'),icon:AimOutlined,rows:[
   [t('研究目标','Objective','Objectif'),task?.objective],[t('估计目标','Estimand','Quantité cible'),task?.estimand],
   [t('证据要求','Evidence level','Niveau de preuve'),task?.evidence_level],[t('原始基线','Baseline','Référence'),task?.baseline],[t('适用范围','Scope','Portée'),task?.scope]]},
  {title:t('模型与入口','Model and entry point','Modèle et point d’entrée'),icon:DeploymentUnitOutlined,rows:[
   [t('结构','Architecture','Architecture'),model?.architecture],[t('执行入口','Entry point','Point d’entrée'),model?.entry],[t('权重','Checkpoint','Poids'),model?.checkpoint],[t('观测位置','Sites','Emplacements'),model?.sites?.join(' · ')],[t('允许修改','Editable','Modifiable'),model?.modifiable?.join(' · ')]]},
  {title:t('数据与评估','Data and evaluation','Données et évaluation'),icon:DatabaseOutlined,rows:[
   [t('独立单位','Independent unit','Unité indépendante'),data?.unit],[t('数据关系','Relations','Relations'),data?.relations?.join(' · ')],[t('分区','Splits','Partitions'),data?.splits],[t('评估流程','Protocol','Protocole'),data?.procedure]]}
 ].map(s=>({...s,rows:s.rows.filter(([,v])=>!!v)})).filter(s=>s.rows.length)
})
</script>
<template>
 <section v-if="sections.length||g?.observations?.length" class="panel alignment">
  <header class="box-head row">
   <h3><AimOutlined/>{{t('研究基础','Grounding','Fondements')}}</h3>
   <div class="grow"/>
   <button v-if="g?.observations?.length" class="text-link" @click="$emit('visit','visual')">{{g.observations.length}} {{t('项观测','observations','observations')}} <ArrowRightOutlined/></button>
  </header>
  <details v-for="s in sections" :key="s.title">
   <summary><component :is="s.icon"/><b>{{s.title}}</b><MathLabel class="clip" :text="s.rows[0][1]"/></summary>
   <dl><template v-for="[label,value] in s.rows" :key="label">
    <dt>{{label}}</dt><dd><Narrative :content="value!"/></dd>
   </template></dl>
  </details>
 </section>
</template>
<style scoped>
.alignment details{margin:0;padding:0;border:0}
.alignment details+details{border-top:1px solid var(--line)}
summary{padding:15px var(--gutter);display:flex;align-items:center;gap:10px}
summary:hover{background:var(--canvas)}
summary .anticon{color:var(--accent);font-size:15px}
summary b{min-width:20%;max-width:48%;flex-shrink:0}
summary::after{content:"";margin-left:auto;border:solid var(--muted);border-width:0 1.5px 1.5px 0;width:7px;height:7px;transform:rotate(45deg);flex-shrink:0}
details[open] summary::after{transform:rotate(225deg)}
details[open] summary .clip{visibility:hidden}
dl{display:grid;grid-template-columns:23% minmax(0,1fr);gap:14px;font-size:13px;padding:4px var(--gutter) 20px}
dt{color:var(--muted);overflow-wrap:anywhere}
</style>
