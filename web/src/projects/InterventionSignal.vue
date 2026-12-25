<script setup lang="ts">
import {computed} from 'vue'
import {t} from '../i18n'
import {decimal,measure} from '../lab/model'
import {arm,assessmentLabel,gain,lowerIsBetter,score,statusText,type Evaluation,type Study} from './model'
import {finiteComparison,interval,interventionReading} from './intervention'
const props=defineProps<{study:Study,evaluation:Evaluation}>()
const reading=computed(()=>interventionReading(props.evaluation))
const rows=computed(()=>props.evaluation.comparisons.filter(finiteComparison))
const guards=computed(()=>props.evaluation.guard_checks?.filter(finiteComparison)??[])
</script>
<template>
 <div v-if="reading" class="intervention">
  <div class="trial-gain" :class="{positive:reading.positive}">
   <header><b>{{reading.metric}} · {{t('相对原模型的增益','Gain over original','Gain sur l’original')}}</b><span>{{reading.status}}</span></header>
   <div><strong>{{reading.effect}}</strong> {{t('同时区间','Simultaneous interval','Intervalle simultané')}} {{reading.interval}}</div>
   <div>{{t('原模型','Original','Original')}} <b>{{reading.baseline}}</b> → {{arm('candidate')}} <b>{{reading.candidate}}</b> · n = {{evaluation.n}}</div>
  </div>
  <header><b>{{t('四臂评测','Four-arm evaluation','Évaluation à quatre bras')}}</b><span>{{evaluation.verdict==='supported'?assessmentLabel(study,evaluation):t('尚未满足全部条件','Not all conditions met','Conditions non réunies')}}</span></header>
  <p>{{t('正值代表改善。主指标须对三组比较都保持区间下界大于零。','Positive gains favor the candidate. All three lower bounds must exceed zero.','Un gain positif favorise le candidat. Les trois bornes basses doivent dépasser zéro.')}}</p>
  <div class="test" v-for="row in rows" :key="row.against">
   <header>
    <b>{{arm(row.against)}} · {{score(evaluation.metric,evaluation.scores[row.against])}}</b>
    <span :class="{issue:row.low<=0}">{{row.low>0?t('下界为正','Positive lower bound','Borne basse positive'):row.high<0?t('落后于对照','Below comparator','Sous le témoin'):t('区间含零','Includes zero','Inclut zéro')}}</span>
   </header>
   <div>{{gain(evaluation.metric,row.delta)}} · {{interval(evaluation.metric,row)}}</div>
  </div>
  <div v-for="g in guards" :key="g.metric+g.against" class="test">
   <header><b>{{t('保护指标','Guard','Contrainte')}} · {{measure(g.metric)}}</b>
    <span :class="{issue:!g.passed}">{{g.passed?t('满足','Met','Respectée'):t('低于保护要求','Below guard','Sous le seuil')}}</span>
   </header>
   <div v-if="Number.isFinite(evaluation.by_arm?.[g.against]?.[g.metric])&&Number.isFinite(evaluation.by_arm?.candidate?.[g.metric])" class="guard-values">
    {{arm(g.against)}} {{score(g.metric,evaluation.by_arm?.[g.against]?.[g.metric])}} → {{arm('candidate')}} {{score(g.metric,evaluation.by_arm?.candidate?.[g.metric])}} ·
    {{lowerIsBetter(g.metric)?t('越低越好','Lower is better','Plus bas est préférable'):t('越高越好','Higher is better','Plus haut est préférable')}}
   </div>
   <div>{{t('增益','Gain','Gain')}} {{gain(g.metric,g.delta)}} · {{interval(g.metric,g)}} · {{t('下界要求','Required lower bound','Borne requise')}} ≥ {{decimal(-(g.max_drop??evaluation.guards?.[g.metric]??0))}}</div>
  </div>
  <div v-if="evaluation.prediction_test" class="test">{{t('机制预测','Prediction','Prédiction')}} · {{statusText(evaluation.prediction_test.state)}}</div>
 </div>
</template>
<style scoped>
.intervention{font-size:13px;line-height:1.7;font-variant-numeric:tabular-nums}
.trial-gain{background:#f3f6fd;padding:12px 15px;border-radius:10px;margin-bottom:18px}
.trial-gain.positive{background:#eef9f8}
.trial-gain strong{display:block;font-size:23px;line-height:1.6;font-weight:600}
.positive strong,.positive header span{color:#087772}
header{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:4px 10px}
p{margin-top:6px;color:var(--muted)}
.test{border-top:1px solid var(--line);margin-top:8px;padding-top:8px}
.issue{background:#efedfb;color:#564697;border-radius:5px;padding:1px 7px}
</style>
