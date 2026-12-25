<script setup lang="ts">
import {t} from '../i18n'
import type {TaskStudy} from './research'
import Article from '../components/Article.vue'
import PatchEvidence from './PatchEvidence.vue'
defineProps<{probe:NonNullable<TaskStudy['localization']>}>()
</script>
<template>
 <div class="localization">
  <section>
   <h3>{{t('拟合区假设','Hypothesis on the fit split','Hypothèse sur l’entraînement')}}</h3>
   <Article :content="probe.claim"/>
   <h3>{{t('竞争解释','Alternative','Autre explication')}}</h3>
   <Article :content="probe.alternative"/>
   <h3>{{t('区分两种解释的预测','Discriminating prediction','Prédiction discriminante')}}</h3>
   <Article :content="probe.prediction"/>
   <details v-if="probe.code"><summary>{{t('查看扰动代码','Inspect code','Consulter le code')}}</summary><pre>{{probe.code}}</pre></details>
  </section>
  <section v-if="probe.result?.tests?.length">
   <PatchEvidence :result="probe.result"/>
   <p class="scope">{{t('这里仅比较拟合区的损失。预测中提到的其他任务指标需另行检验。','These contrasts measure fit loss only. Additional predicted metrics require separate tests.','Ces comparaisons mesurent uniquement la perte sur l’entraînement. Les autres mesures doivent être vérifiées séparément.')}}</p>
  </section>
  <section v-else>
   <h3>{{t('表征替换未得出结论','Inconclusive patch','Substitution non concluante')}}</h3>
   <p>{{probe.sites?.join(' · ')}}</p>
   <pre>{{probe.error||probe.status}}</pre>
  </section>
 </div>
</template>
<style scoped>
.localization{display:grid;grid-template-columns:minmax(0,0.92fr) minmax(0,1.08fr);gap:clamp(20px,3vw,46px);align-items:start;overflow-wrap:anywhere;container-type:normal}
h3{font-size:15px}
.kb-article{margin:8px 0 23px}
summary{cursor:pointer;color:var(--tint)}
.scope{font-size:13px;color:var(--text);line-height:1.65;padding:10px 12px;background:var(--canvas);margin-top:18px;border-radius:8px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:var(--canvas);font-size:13px;line-height:1.65;padding:14px;margin-top:8px;border-radius:8px}
@container lab (max-width:940px){.localization{grid-template-columns:1fr}}
</style>
