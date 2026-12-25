<script setup lang="ts">
import {computed,ref,watch} from 'vue'
import {FileSearchOutlined,DownOutlined,UpOutlined} from '@ant-design/icons-vue'
import {t,ui} from '../i18n'
import {timestamp} from '../format'
import Article from '../components/Article.vue'
import type {ImplementationCheck} from './studyResults'

const props=defineProps<{review:ImplementationCheck,candidate?:string,compact?:boolean}>()
const expanded=ref(true)
watch(()=>[props.review.at,props.compact,props.review.verdict],()=>{
 expanded.value=!props.compact||props.review.verdict==='uncertain'
},{immediate:true})
const verdict=computed(()=>({
 aligned:t('说明与执行一致','Report matches execution','Compte rendu conforme à l’exécution'),
 discrepancy:t('已更正执行说明','Execution description corrected','Description de l’exécution corrigée'),
 uncertain:t('执行细节尚待确认','Execution details uncertain','Détails de l’exécution à confirmer')
}[props.review.verdict]))
const note=computed(()=>props.review.note[ui.primary]||props.review.note.en)
const original=computed(()=>props.review.original_summary[ui.primary]||props.review.original_summary.en)
</script>

<template>
 <section class="implementation-review" :data-compact="compact" :aria-label="t('执行复核','Implementation check','Vérification de l’exécution')">
  <header>
   <b><FileSearchOutlined/> {{t('执行复核','Implementation check','Vérification de l’exécution')}} <template v-if="candidate">· {{candidate}}</template></b>
   <span>{{verdict}}</span>
   <button v-if="compact" class="text-link" :aria-expanded="expanded" @click="expanded=!expanded">
    {{expanded?t('收起','Collapse','Réduire'):t('核对代码和初稿','Inspect code and draft','Voir le code et le brouillon')}}
    <UpOutlined v-if="expanded"/><DownOutlined v-else/>
   </button>
   <time v-if="review.at" :datetime="review.at">{{timestamp(review.at,true)}}</time>
  </header>
  <div v-show="expanded">
  <Article v-if="note" class="explanation" :content="note"/>
  <div class="entry">
   <span>{{t('实际入口','Entry point','Point d’entrée')}}</span>
   <code>{{review.entry}}</code>
   <code>{{review.signature}}</code>
  </div>
  <details v-if="original||review.original_review">
   <summary>{{t('查看复核前摘要','View the original summary','Voir le résumé avant vérification')}}</summary>
   <Article v-if="original" :content="original"/>
   <details v-if="review.original_review&&review.original_review!==original">
    <summary>{{t('复核前报告','Original report','Rapport initial')}}</summary>
    <Article :content="review.original_review"/>
   </details>
  </details>
  </div>
 </section>
</template>

<style scoped>
.implementation-review[data-compact=true]{padding:9px 12px;margin-bottom:12px}
.implementation-review{padding:12px 16px;margin:0 0 16px;border:1px solid var(--line);border-radius:9px;background:var(--canvas);color:var(--text);font-size:13px;line-height:1.6;overflow-wrap:anywhere}
header,.entry{display:flex;align-items:baseline;flex-wrap:wrap;gap:4px 12px}
header b{color:var(--ink);font-size:14px}
header time,.entry>span{font-size:12px;color:#506581}
header time{margin-left:auto;white-space:nowrap}
.explanation{margin:6px 0}
header .text-link{display:inline-flex;align-items:center;gap:6px;font-size:13px}
header .text-link .anticon{font-size:10px}
.entry{margin-top:6px;gap:4px 9px}
.entry code{white-space:pre-wrap;font:13px/1.6 Consolas,monospace;color:#163e83}
details{border:0;padding:0;margin:6px 0 0}
summary{cursor:pointer;color:var(--tint)}
details[open]>summary{margin-bottom:8px}
</style>
