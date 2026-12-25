<script setup lang="ts">
import {computed} from 'vue'
import {t} from '../i18n'
import {decimal,signed,type Notebook} from './model'
import Article from '../components/Article.vue'
const props=defineProps<{discovery:NonNullable<Notebook['discovery']>}>()
const selected=computed(()=>props.discovery.selection)
const change=computed(()=>selected.value&&selected.value.holdback.scale-selected.value.holdback.proposed)
const methods=computed(()=>[
 {key:'original',label:t('单视图','Single view','Vue unique')},
 {key:'control',label:t('未校准双视图','Raw two-view','Double vue brute')},
 {key:'scale',label:t('全局温度校正','Temperature scaling','Température globale')},
 {key:'proposed',label:t('Agent 扩展方案','Agent extension','Extension proposée')}
] as const)
</script>
<template>
 <div v-if="selected" class="fit-decision">
  <h4>{{t('只在拟合区选方案','Fit-only model selection','Sélection sur ajustement')}}</h4>
  <p v-if="discovery.fit?.fit_split">{{t('估计参数 / 比较方案','Estimate / compare','Estimer / comparer')}} · {{discovery.fit.fit_split.join(' / ')}}</p>
  <div v-for="m in methods" :key="m.key" :class="{used:selected.choice===m.key}" class="method">
   <span>{{m.label}}</span><small v-if="selected.choice===m.key">{{t('选用','Selected','Retenu')}}</small><b>{{decimal(selected.holdback[m.key])}}</b>
  </div>
  <p>{{t('扩展方案相对温度校正的拟合区损失优势','Fit loss gain over scaling','Gain sur la température globale')}} <strong>{{signed(change!)}}</strong> · {{t('标准误','SE','Erreur type')}} {{decimal(selected.extra_se)}}{{t('。优势超过一个标准误才选用扩展方案。','. Select the extension when gain exceeds one SE.','. Extension retenue si le gain dépasse une erreur type.')}}</p>
  <details>
   <summary>{{t('查看拟合观测与反例','Fit signals and failures','Observations et contre-exemples')}}</summary>
   <p>{{t('在拟合复查样本中，相对双视图对照损失增加的样本数','Fit rows with higher loss vs two-view control','Exemples avec perte accrue face au témoin')}} · {{selected.failed_examples}}</p>
   <p>{{t('选用系数','Coefficients','Coefficients')}} · {{selected.weights.map(decimal).join(' / ')}}</p>
   <Article v-for="fact in discovery.fit?.facts" :key="fact" :content="fact"/>
  </details>
 </div>
</template>
<style scoped>
.fit-decision{font-size:13px;color:var(--text);border-top:1px solid var(--line);margin-top:16px;padding-top:14px}
h4{margin:0;color:var(--ink);font-size:14px}
p{color:var(--muted);font-size:13px;line-height:1.65;margin:5px 0 9px}
.method{display:flex;align-items:center;gap:8px;padding:6px 9px}
.method b{margin-left:auto}
.method small{font-size:12px}
.used{background:var(--soft);border-radius:5px}
.used,.used b{color:var(--tint)}
</style>
