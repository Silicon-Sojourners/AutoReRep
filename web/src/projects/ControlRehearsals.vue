<script setup lang="ts">
import {computed,ref} from 'vue'
import {Select} from 'ant-design-vue'
import {t} from '../i18n'
import {decimal,measure,signed} from '../lab/model'
import {rehearsals} from './actions'
import {gain,type Study} from './model'
const props=defineProps<{study:Study,hypothesis:string,route?:string}>()
const rows=computed(()=>rehearsals(props.study.events,props.hypothesis,props.route))
const selected=ref<number>()
const cursor=computed(()=>selected.value??rows.value.length-1)
const peek=computed(()=>rows.value[cursor.value])
const review=computed(()=>peek.value?.control_review)
const decisions=computed(()=>({
 reroute:t('建议重设对照','Redesign advised','Révision conseillée'),
 inspect:t('建议复核','Inspect pairing','Vérifier les paires'),
 proceed:t('可继续检查','Proceed to checks','Poursuivre les contrôles')
}))
const patterns=computed<Record<string,string>>(()=>({
 negligible_variation:t('变化过小','Negligible variation','Variation négligeable'),
 too_few_groups:t('分组不足','Too few groups','Trop peu de groupes'),
 offset_beyond_noise:t('超出噪声范围','Beyond noise','Au-delà du bruit'),
 imprecise:t('精度不足','Low precision','Précision insuffisante'),
 within_band:t('落在容差内','Within tolerance','Dans la tolérance')
}))
const options=computed(()=>rows.value.map((r,i)=>({value:i,label:'#'+(i+1)+' · '+r.route+' · '+decisions.value[r.control_review.decision]})).reverse())
</script>
<template>
 <details class="review" v-if="review">
  <summary>{{t('对照预演','Control rehearsals','Essais des témoins')}} · {{rows.length}} <b>{{decisions[review.decision]}}</b></summary>
  <Select v-if="rows.length>1" :value="cursor" @change="value=>selected=Number(value)" :options="options" :aria-label="t('选择预演','Select rehearsal','Choisir un essai')"/>
  <p>{{peek.route}} · {{t('仅拟合数据，不计入正式证据。','Fit data only. Excluded from formal evidence.','Essai sur données d’ajustement, exclu des preuves formelles.')}}</p>
  <div v-for="(pair,i) in review.pairs" :key="pair.name" class="pair">
   <strong>{{t('对照','Control','Témoin')}} {{i+1}} · {{patterns[pair.fit_pattern]||pair.fit_pattern}}</strong>
   <div class="values">
    <span>{{t('差值','Difference','Différence')}} <b>{{signed(pair.difference)}}</b></span>
    <span>{{t('容差','Tolerance','Tolérance')}} ±{{decimal(pair.tolerance)}}</span>
    <span v-if="pair.noise_scale!=null">{{t('噪声尺度','Noise scale','Échelle de bruit')}} {{decimal(pair.noise_scale)}}</span>
   </div>
   <p v-if="pair.mechanism">{{pair.mechanism}}</p>
   <p v-if="pair.repair">{{pair.repair}}</p>
  </div>
  <div class="pair" v-if="peek.task_preview">
   <strong>{{t('相对竞争方法的预演增益','Fit gains over rival','Gains d’essai sur la concurrente')}}</strong>
   <div class="values">
    <span v-for="(value,metric) in peek.task_preview.gains" :key="metric">{{measure(metric)}} <b>{{gain(metric,value)}}</b></span>
   </div>
   <p v-if="peek.task_preview.guard_declines?.length">{{t('约束指标下降','Guard decline','Critère dégradé')}} · {{peek.task_preview.guard_declines.map(measure).join(' / ')}}</p>
  </div>
  <p>{{review.action}}</p>
 </details>
</template>
<style scoped>
.review{padding:12px 15px;font-size:13px;overflow-wrap:anywhere;border:1px solid var(--line);background:#f7faff;border-radius:9px;margin:12px 0}
summary{line-height:1.6;color:var(--tint)}
summary b{margin-left:12px;font-weight:500}
.ant-select{width:100%;margin-top:10px;max-width:400px}
.pair{border-top:1px solid var(--line);padding-top:10px;margin-top:10px}
p{margin-top:6px}
.values{display:flex;gap:4px 18px;flex-wrap:wrap;color:var(--text);font-size:12px;margin-top:4px}
</style>
