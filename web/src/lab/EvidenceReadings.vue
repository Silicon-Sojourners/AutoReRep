<script setup lang="ts">
import {computed} from 'vue'
import {t} from '../i18n'
import {decimal,signed} from './model'
import {arm,domain,primary,score,type Comparison,type Evidence,type Evaluation} from '../projects/model'
import {checkLabel} from '../projects/performance'
const props=defineProps<{evidence:Evidence,evaluation?:Evaluation}>()
const probe=computed(()=>props.evidence.kind==='hypothesis')
const n=computed(()=>props.evidence.n??props.evaluation?.n)
const groups=computed(()=>props.evidence.n_groups??props.evaluation?.n_groups)
const rows=computed<(Comparison&{passed?:boolean})[]>(()=>{
 const values=probe.value
  ?(props.evidence.checks??[]).map(({name,margin,low,high,passed})=>({against:name,delta:margin,low,high,passed}))
  :props.evaluation?.comparisons??[]
 return values.filter(r=>[r.low,r.delta,r.high].every(Number.isFinite))
})
const position=computed(()=>domain(rows.value))
</script>
<template>
 <section v-if="rows.length" class="readings">
  <div class="row">
   <b>{{probe?t('检验余量与区间','Test margins and intervals','Marges et intervalles'):t('候选相对各对照的改善','Candidate gains','Gains du candidat')}}</b>
   <div class="grow"/>
   <span v-if="n!=null">n = {{n}}</span>
   <span v-if="groups!=null">{{groups}} {{t('个独立组','groups','groupes')}}</span>
  </div>
  <p v-if="probe">{{t('以下数值已减去各项登记门槛。区间下界大于零表示该项通过。','Margins subtract each registered threshold. A positive lower bound passes the check.','Les marges déduisent les seuils enregistrés. Une borne basse positive satisfait le critère.')}}</p>
  <p v-else-if="evaluation">{{primary(evaluation.metric)}} · {{arm('candidate')}} {{score(evaluation.metric,evaluation.scores?.candidate)}} · {{t('正值为改善，区间使用原始尺度。','Positive values indicate improvement, in native units.','Un gain positif indique une amélioration, en unités originales.')}}</p>
  <div v-for="r in rows" :key="r.against" class="reading" :class="{passed:r.passed}">
   <div class="row">
    <span :title="r.against">{{probe?checkLabel(r.against):arm(r.against)}}</span>
    <div class="grow"/>
    <strong>{{signed(r.delta)}}</strong>
    <span>[{{decimal(r.low)}}, {{decimal(r.high)}}]</span>
   </div>
   <div class="range" aria-hidden="true">
    <i :style="{left:position(0)+'%'}"/>
    <div :style="{left:position(r.low)+'%',width:position(r.high)-position(r.low)+'%'}"/>
    <b :style="{left:position(r.delta)+'%'}"/>
   </div>
  </div>
 </section>
</template>
<style scoped>
.readings{font-size:12px;line-height:1.55;font-variant-numeric:tabular-nums;color:var(--text)}
.readings b{font-size:14px;color:var(--ink)}
.readings p{color:var(--muted);margin-block:6px 12px}
.reading{margin-top:7px;--tone:#4c66b7}
.reading.passed{--tone:#117d8c}
.reading .row,.readings>.row{gap:7px;flex-wrap:wrap}
.reading strong{color:var(--tone)}
.range{position:relative;margin-top:3px;height:14px;background:linear-gradient(transparent 6px,#e1e9f4 6px 8px,transparent 8px)}
.range>*{position:absolute}
.range i{top:0;bottom:0;width:1px;background:#758daf}
.range div{height:5px;min-width:1px;top:4.5px;background:color-mix(in srgb,var(--tone) 55%,white);border-radius:3px}
.range b{background:var(--tone);width:10px;height:10px;border-radius:50%;margin-left:-5px;top:2px;box-shadow:0 0 0 1px white}
</style>
