<script setup lang="ts">
import {computed} from 'vue'
import {Segmented} from 'ant-design-vue'
import {t} from '../i18n'
import {modeName,type ResearchMode} from './research'
const value=defineModel<ResearchMode>({required:true})
const options=computed(()=>(['autonomous','guided','quick'] as const).map(key=>({value:key,label:modeName(key)})))
const detail=computed(()=>({
 autonomous:t('在预算内自主推进。取得初步支持后，仍可检验其他解释和适用范围。','The agent can keep investigating explanations and scope after a positive result, within budget.','Dans le budget prévu, l’agent peut poursuivre les tests même après un premier résultat positif.'),
 guided:t('在阶段性结果处暂停，由你决定是否继续，或带着新问题另开分支。','Pause at a milestone. Decide whether to continue or ask a new question.','Pause à une étape clé. Décidez de poursuivre ou de poser une autre question.'),
 quick:t('尽快验证一个目标，保留完整结果供后续研究。','Assess one objective and keep the results for follow-up.','Vérifier un objectif et garder les résultats pour la suite.')
})[value.value])
</script>
<template>
 <section class="modes">
  <h4>{{t('推进方式','Research mode','Mode de recherche')}}</h4>
  <Segmented block v-model:value="value" :options="options"/>
  <p>{{detail}}</p>
 </section>
</template>
<style scoped>
.modes{margin:0 0 20px}
h4{margin:0 0 10px;font-size:14px;color:var(--ink);font-weight:600}
.modes p{margin:8px 0 0;font-size:13px;color:var(--muted);line-height:1.65}
.modes :deep(.ant-segmented-item-label){min-width:0;white-space:normal;line-height:1.5;padding:7px 6px;overflow-wrap:anywhere}
</style>
