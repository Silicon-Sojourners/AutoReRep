<script setup lang="ts">
import Article from '../components/Article.vue'
import MathLabel from '../components/MathLabel.vue'
import {computed,ref} from 'vue'
import {Drawer} from 'ant-design-vue'
import {ClockCircleOutlined,CodeOutlined} from '@ant-design/icons-vue'
import type {Run,RunEvent} from '../api'
import {timestamp} from '../format'
import {t,locale} from '../i18n'
const props=defineProps<{run:Run}>()
const detail=ref<RunEvent>()
const events=computed(()=>props.run.events.slice().reverse())
const calls=computed(()=>props.run.interactions?.slice().reverse()??[])
const names=computed<Record<string,string>>(()=>({
 math:t('数学检验','Math check','Calcul'),observe:t('模型观测','Observation','Observation'),
 retrieve:t('研究单元检索','Unit search','Recherche'),probe:t('拟合探查','Probe','Sondage'),
 dynamics:t('训练分叉','Training forks','Trajectoires'),
 patch:t('表征替换','Activation patching','Substitution interne'),
 search_units:t('检索研究单元','Search units','Rechercher des unités'),
 read_units:t('阅读单元','Read units','Lire les unités'),
 read_methods:t('阅读方法','Read methods','Lire les méthodes'),
 compare_mechanisms:t('比较候选机制','Compare mechanisms','Comparer les mécanismes')
}))
const roles=computed<Record<string,string>>(() => ({
 counterexample:t('合成反例验算','Synthetic counterexample','Contre-exemple synthétique'),
 inspect_signal:t('初始观测','Initial measurement','Mesure initiale'),diagnose:t('提出病因假设','Hypotheses','Hypothèses'),inquire:t('自由探究','Open inquiry','Exploration'),
 forecast:t('预测与反证','Prediction & falsification','Prédiction et réfutation'),
 bind_project:t('工程接管','Project integration','Intégration du projet'),review_binding:t('接管复核','Integration review','Revue de l’intégration'),
 design:t('研究设计','Study design','Conception'),formalize:t('明确可检验条件','Formalization','Formalisation'),
 code:t('编写代码','Programming','Programmation'),review:t('独立审阅','Review','Relecture'),
 derive:t('数学推导','Derivation','Dérivation'),critique:t('推导复核','Critique','Relecture'),
 repair_design:t('修订设计','Revise design','Révision'),independent_code:t('独立实现','Independent implementation','Réalisation indépendante'),
 reflect:t('结果分析','Analysis','Analyse')
}))
</script>
<template>
 <div class="ol-layout ol-journal">
  <section class="panel ol-body">
   <h3><ClockCircleOutlined/>{{t('研究日志','Study activity','Journal')}}</h3>
   <p class="ol-help">{{t('最新记录在前，点击查看原始输出。','Newest first. Click to view details.','Événements récents en premier. Cliquez pour les détails.')}}</p>
   <button v-for="(event,i) of events" :key="event.time+i" class="ol-event" @click="detail=event">
    <time>{{timestamp(event.time)}}</time>
    <div><b><MathLabel :text="event.title"/></b><small v-if="event.round"> · {{t('第 '+event.round+' 轮','Round '+event.round,'Tour '+event.round)}}</small><p><MathLabel :text="event.summary"/></p></div>
   </button>
   <p v-if="!events.length"><MathLabel :text="run.summary"/></p>
  </section>
  <div class="ol-stack">
   <section class="panel ol-body">
    <h3><CodeOutlined/>{{t('模型与工具','Model & tools','Modèle et outils')}}</h3>
    <p class="ol-help">{{run.model}} · {{run.usage.requests}} {{t('次请求','requests','requêtes')}} · {{run.usage.tokens.toLocaleString(locale())}} tokens</p>
    <details v-for="(c,i) of calls" :key="calls.length-i">
     <summary>{{roles[c.role]||c.role}} · {{t('第 '+c.round+' 轮','Round '+c.round,'Tour '+c.round)}} · {{c.calls?.length||0}} {{t('次请求','requests','requêtes')}}</summary>
     <p v-if="c.issue">{{c.issue}}</p>
     <details v-if="c.selection">
      <summary>{{names.compare_mechanisms}}</summary><Article :content="c.selection.choice"/><pre>{{JSON.stringify(c.selection,null,2)}}</pre>
     </details>
     <details v-if="c.draft">
      <summary>{{t('原始方案草稿','Original draft','Projet initial')}}</summary><pre>{{JSON.stringify(c.draft,null,2)}}</pre>
     </details>
     <details v-for="(tool,j) in c.tools" :key="j">
      <summary>{{names[tool.name]||tool.name}}</summary><pre>{{JSON.stringify(tool,null,2)}}</pre>
     </details>
     <pre>{{JSON.stringify({calls:c.calls,response:c.response},null,2)}}</pre>
    </details>
    <div v-if="run.lab?.tools?.length">
     <h4>{{t('检索与机制选择','Retrieval and selection','Recherche et choix')}}</h4>
     <div v-for="(entry,i) of run.lab.tools.filter(tool=>names[tool.name]).reverse()" :key="i" class="journal-item"><b>{{entry.round}} · {{names[entry.name]||entry.name}}</b><Article :content="entry.summary"/></div>
    </div>
   </section>
  </div>
 </div>
 <Drawer :open="!!detail" :title="detail?.title" :width="560" @close="detail=undefined">
  <template v-if="detail">
   <small>{{timestamp(detail.time,true)}}</small><Article class="detail-lead" :content="detail.summary"/>
   <pre v-if="detail.details&&Object.keys(detail.details).length">{{JSON.stringify(detail.details,null,2)}}</pre>
  </template>
 </Drawer>
</template>
<style scoped>
.ol-journal .ol-event{width:100%;display:grid;grid-template-columns:85px minmax(0,1fr);gap:12px;padding:14px 6px;border-top:1px solid var(--line)}
.ol-event p{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.ol-event:hover{background:var(--soft)}
.ol-event time,.ol-event small{color:var(--muted);font-size:13px}
.ol-event time{font-family:Consolas,monospace;line-height:24px;font-weight:500}
.ol-journal p{font-size:13px;margin:5px 0}
.ol-journal details{padding-bottom:0}
.journal-item{font-size:13px;margin-top:11px}
</style>
