<script setup lang="ts">
import {computed,onMounted,ref,shallowRef,useId} from 'vue'
import {t} from '../i18n'
import {decimal} from '../lab/model'
import PythonSource from '../lab/PythonSource.vue'
import {projects} from './model'
import type {DiagnosticRecord,PredictionImpact} from './benchmark'

const props=defineProps<{runId?:string,diagnostic:string,impact?:PredictionImpact,initiallyOpen?:boolean}>()
const panel=useId()
const open=ref(false),loading=ref(false),unavailable=ref(false)
const record=shallowRef<DiagnosticRecord>()
const observed=computed(()=>record.value?.impact??props.impact)
async function load(){
 if(!props.runId||loading.value||record.value)return
 loading.value=true
 unavailable.value=false
 try{
  record.value=await projects.diagnostic(props.runId,props.diagnostic)
 }catch{unavailable.value=true}
 finally{loading.value=false}
}
function toggle(){
 open.value=!open.value
 if(open.value)void load()
}
onMounted(()=>{if(props.initiallyOpen)toggle()})
</script>
<template>
 <div class="trial-source" :data-diagnostic="diagnostic">
  <div v-if="observed" class="measured">
   <span>{{t('预测类别变化','Changed predictions','Prédictions modifiées')}} <b>{{observed.changed_labels}} / {{observed.n}}</b></span>
   <span>{{t('预测分布总变差均值','Mean total variation distance','Distance de variation totale moyenne')}} <b>{{decimal(observed.mean_tv)}}</b></span>
   <strong v-if="observed.near_identity">{{t('本轮预测与原模型几乎一致','Predictions nearly match the original model','Prédictions presque identiques au modèle initial')}}</strong>
  </div>
  <p>{{t('标题与理由为 Agent 自述。请对照本轮执行的代码和实测预测变化核实。','The agent supplied the title and rationale. Check them against the executed code and measured changes in predictions.','Le titre et la justification viennent de l’agent. Vérifiez-les à l’aide du code exécuté et des modifications mesurées des prédictions.')}}</p>
  <template v-if="runId">
   <button type="button" class="text-link source-toggle" :aria-expanded="open" :aria-controls="panel" @click="toggle">
    {{open?t('收起源码','Hide source','Masquer le code'):t('核对实际执行的源码','Inspect executed source','Voir le code exécuté')}} · {{diagnostic}} / candidate.py
   </button>
   <div v-show="open" :id="panel" :aria-busy="loading">
    <p v-if="loading" role="status">{{t('正在读取本轮源码…','Loading trial source…','Chargement du code de l’essai…')}}</p>
    <p v-else-if="unavailable" role="status">
     {{t('暂时无法读取源码，早期记录可能未保存此文件。','Source unavailable. Earlier runs may lack this file.','Code indisponible. Ce fichier peut manquer pour les études antérieures.')}}
     <button type="button" class="text-link" @click="load">{{t('重试','Retry','Réessayer')}}</button>
    </p>
    <template v-else-if="record">
     <section v-if="record.conditional_masks?.length" class="masks">
      <b>{{t('按原模型概率重算阈值','Cutoffs on baseline probabilities','Seuils sur les probabilités initiales')}}</b>
      <p>{{t('仅在设计意图为原置信度或前两类概率差时，才用此对照判断位移范围。数字相同不代表变量含义相同。','Apply this check only when the intended gate used baseline confidence or the top-two gap. Equal cutoffs can have different meanings.','Ce contrôle ne concerne que la confiance initiale ou l’écart entre les deux premières classes. Des seuils identiques peuvent avoir des sens différents.')}}</p>
      <div v-for="(m,i) in record.conditional_masks" :key="i">
       <code>L{{m.line}} · {{m.comparison}}</code>
       <code>{{m.reference}}</code>
       <span>{{t('满足','Eligible','Éligibles')}} <b>{{m.expected}}</b> · {{t('非零位移请求','Nonzero shifts requested','Déplacements non nuls demandés')}} <b>{{m.active}}</b></span>
       <span>{{t('多出','Extra','En plus')}} <b>{{m.extra}}</b> · {{t('遗漏','Missed','Manqués')}} <b>{{m.missing}}</b></span>
      </div>
     </section>
     <p v-if="observed">{{t('单个类别概率的最大变化','Largest change in a class probability','Variation maximale d’une probabilité de classe')}} <b>{{decimal(observed.max_probability_change)}}</b></p>
     <PythonSource v-if="record.source.length<100000" :text="record.source"/>
     <pre v-else tabindex="0">{{record.source}}</pre>
    </template>
   </div>
  </template>
 </div>
</template>
<style scoped>
.trial-source{margin:10px 0;padding:10px 14px;min-width:0;background:var(--canvas);border-radius:7px;font-size:13px;color:var(--text)}
.measured{display:flex;align-items:baseline;gap:4px 18px;flex-wrap:wrap;font-variant-numeric:tabular-nums;margin-bottom:5px}
.measured b{margin-left:3px}
.measured strong{color:#51438d}
p{line-height:1.65;color:var(--muted);margin:0}
.source-toggle{padding-top:5px}
.masks{padding-block:10px}
.masks>div{display:flex;gap:3px 15px;align-items:baseline;flex-wrap:wrap;border-top:1px solid var(--line);padding:6px 0;font-variant-numeric:tabular-nums}
.masks code{color:var(--tint);word-break:break-word;font-size:12px}
.source-toggle:before{content:'';display:inline-block;width:6px;height:6px;margin:0 9px 2px 1px;border:solid currentColor;border-width:0 1.5px 1.5px 0;transform:rotate(-45deg)}
.source-toggle[aria-expanded=true]:before{transform:rotate(45deg)}
.trial-source [aria-busy] p{margin-top:6px}
.trial-source pre{margin:8px 0 0;max-height:clamp(240px,45vh,570px);max-width:100%;overflow:auto;white-space:pre;overflow-wrap:normal;word-break:normal;background:#12203a;color:#e3edff;border-radius:7px}
</style>
