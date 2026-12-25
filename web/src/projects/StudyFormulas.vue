<script setup lang="ts">
import {ArrowRightOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import Article from '../components/Article.vue'
import MathLabel from '../components/MathLabel.vue'
import {trialTitle,type StudyTrial} from './studyResults'

defineProps<{trials:StudyTrial[]}>()
defineEmits<{open:[id:string]}>()
</script>
<template>
 <section class="formulas">
  <p class="note">{{t('以下为实验设计中的公式，实际实现见对应方案的代码与复核。','Formulas from the design record. Check the code and review for implementation details.','Formules issues du protocole. Consultez le code et la vérification pour connaître leur mise en œuvre.')}}</p>
  <article v-for="trial in trials" :key="trial.id">
   <h3>
    <span class="trial-id">{{trial.id}}</span>
    <MathLabel :text="trialTitle(trial)"/>
    <button class="text-link" @click="$emit('open',trial.id)">{{t('查看方案','View trial','Voir l’essai')}} <ArrowRightOutlined/></button>
   </h3>
   <Article :content="trial.formula" formula/>
   <details>
    <summary>{{t('原始表达式','Original expression','Expression originale')}}</summary>
    <pre>{{trial.formula}}</pre>
   </details>
  </article>
 </section>
</template>
<style scoped>
.formulas{padding:16px var(--gutter) 20px}
.formulas>article{padding:18px 0}
.formulas>article+article{border-top:1px solid var(--line)}
.formulas h3{align-items:baseline;gap:12px;font-size:15px;line-height:1.6}
.trial-id{border-radius:5px;font:600 13px/1.6 Consolas,monospace;padding:1px 6px;background:var(--soft);color:var(--tint)}
.formulas button{margin-left:auto;flex:none;font-weight:400}
.formulas .kb-article{margin:12px 0;font-size:15px;line-height:1.9;color:var(--text)}
.formulas details{border:0;padding:0;color:var(--muted)}
.formulas pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:12px;background:var(--canvas);font:13px/1.6 Consolas,monospace;border-radius:6px}
</style>
