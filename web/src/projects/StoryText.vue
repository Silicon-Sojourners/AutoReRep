<script setup lang="ts">
import {EyeOutlined,BulbOutlined,FunctionOutlined,CompassOutlined,ArrowUpOutlined} from '@ant-design/icons-vue'
import {t,ui} from '../i18n'
import Article from '../components/Article.vue'
import {sectionLabel,articleLanguages,type Story} from './researchStory'

defineProps<{story:Story}>()
defineEmits<{cite:[id:string]}>()
const rows=[
 ['observation',EyeOutlined],['hypothesis',BulbOutlined],
 ['design',FunctionOutlined],['lesson',CompassOutlined]
] as const
function sourceName(ref:string){
 switch(ref[0]){
  case 'O':return t('原始观测','Observation','Observation')
  case 'H':return t('研究假设','Hypothesis','Hypothèse')
  case 'D':return t('实验设计','Experiment','Expérience')
  case 'E':return t('实验证据','Evidence','Preuve')
  case 'I':return t('目标集结果','Target result','Résultat cible')
  case 'J':return t('审计决策','Decision','Décision')
  default:return 'Evidence Hub'
 }
}
</script>
<template>
 <div class="story-text">
  <section v-for="[key,icon] in rows" :key="key" :class="key">
   <h4><component :is="icon"/>{{sectionLabel(key)}}</h4>
   <div class="passage">
    <div v-for="lang in articleLanguages()" :key="lang" :lang="lang" :class="{secondary:lang!==ui.primary}">
     <Article :content="story[key][lang]"/>
     <span v-if="lang===ui.primary" class="references">
      <button v-for="ref in story[key].refs" :key="ref" type="button"
       :aria-label="sectionLabel(key)+' · '+t('查看证据','Inspect evidence','Voir la preuve')+' '+ref"
       :title="'Evidence Hub · '+ref" @click="$emit('cite',ref)">{{ref}}<span class="source">{{sourceName(ref)}}<ArrowUpOutlined :rotate="45"/></span></button>
     </span>
    </div>
   </div>
  </section>
 </div>
</template>
<style scoped>
.story-text{display:grid;align-content:start;gap:clamp(14px,1.9vh,23px);min-width:0}
section{display:grid;grid-template-columns:minmax(6.2em,max-content) minmax(0,1fr);gap:14px;align-items:baseline}
section:has([lang=en]:first-child){grid-template-columns:7.2em minmax(0,1fr)}
h4{margin:0;display:flex;align-items:baseline;gap:8px;color:var(--ink);font-weight:600;font-size:.94em;line-height:1.55}
h4 .anticon{font-size:1.1em;align-self:flex-start;position:relative;top:.23em;color:var(--accent)}
.hypothesis .anticon{color:#7358b0}
.design .anticon{color:#406298}
.lesson .anticon{color:#087d79}
.passage{color:var(--text);font-size:inherit;line-height:1.77;overflow-wrap:anywhere;text-wrap:pretty;min-width:0}
.passage .kb-article,.passage :deep(.kb-article>p:only-child){display:inline;line-height:inherit}
.passage :deep(.katex){font-size:1.1em;display:inline-block;max-width:100%;margin:0 .12em;white-space:normal}
.lesson .passage{color:var(--ink)}
.references{display:inline;white-space:normal}
.references button{display:inline-block;vertical-align:1px;color:var(--tint);background:var(--soft);padding:1px 5px;border-radius:4px;margin-left:5px;font:600 12px/1.45 Consolas,monospace}
.references button:hover,.references button:focus-visible{color:white;background:var(--accent)}
.source{display:none}
.secondary{font-size:.95em;color:var(--muted);margin-top:6px}
section:has(.secondary){grid-template-columns:9.2em minmax(0,1fr)}
@media(min-height:821px) and (max-height:940px){.story-text{gap:13px}.passage{line-height:1.68}}
@media(max-height:820px){.story-text{gap:11px}.passage{line-height:1.62}}
@container journal (height >= 475px){
 .story-text:not(:has(.secondary)) .references{display:flex;gap:9px;flex-wrap:wrap;margin-top:9px}
 .story-text:not(:has(.secondary)) .references button{display:inline-flex;align-items:center;gap:7px;margin:0;padding:3px 8px;font-size:13px}
 .story-text:not(:has(.secondary)) .source{display:inline-flex;gap:4px;align-items:center;font:500 12px/1.6 "Segoe UI","Microsoft YaHei UI",sans-serif}
 .source .anticon{font-size:11px}
}
@container journal (height >= 590px){
 .story-text .passage{font-size:16px;line-height:1.9}
 .story-text h4{font-size:15px}
 .story-text .lesson{border-top:1px solid var(--line);padding-top:25px}
}
</style>
