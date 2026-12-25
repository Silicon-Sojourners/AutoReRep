<script setup lang="ts">
import MathLabel from '../components/MathLabel.vue'
import {computed} from 'vue'
import {t} from '../i18n'
import {signed} from '../lab/model'
import {diagnosticWarning,fitAccuracy,fitGain,fitInterval,predictionLabel,trialMetric,trialValue,type Benchmark,type DiagnosticTrial} from './benchmark'
import Article from '../components/Article.vue'
import TrialSource from './TrialSource.vue'
import OperatorCheck from './OperatorCheck.vue'
import DerivationLedger from './DerivationLedger.vue'
import GainForecast from './GainForecast.vue'
import ImplementationChecks from './ImplementationChecks.vue'
import SeedReview from './SeedReview.vue'

const props=defineProps<{benchmark:Benchmark,trial:DiagnosticTrial,runId?:string}>()
defineEmits<{knowledge:[id:string]}>()
const stats=computed(()=>props.trial.stats)
const foldScope=computed(()=>t('折外对照 · 首种子','Out-of-fold · primary seed','Hors pli · graine principale')+' S'+props.benchmark.seed)
const forecast=computed(()=>props.benchmark.prospective?.forecasts?.[props.trial.id]??props.benchmark.inquiry?.forecasts?.[props.trial.id]??props.trial.forecast)
const search=computed(()=>props.benchmark.inquiry?.retrieval_history?.find(row=>row.hypothesis===props.trial.hypothesis))
const names=computed(()=>stats.value.classes?.map(id=>props.benchmark.classes?.[id]||'#'+id)||props.benchmark.classes||[])
const support=computed(()=>stats.value.class_support?.reduce((sum,n)=>sum+n,0)||0)
const share=(n:number)=>n>0&&n<.00005?'<0.005%':fitAccuracy(n)
const selected=computed(()=>{
 const {prospective,inquiry}=props.benchmark
 if(prospective&&prospective.choice!==props.trial.id)return
 return inquiry?.selection?.id===props.trial.id?inquiry.selection:undefined
})
const notes=computed(()=>[
 [t('诊断依据','Diagnosis','Diagnostic'),props.trial.diagnosis===props.trial.operator?.assumptions?'':props.trial.diagnosis],
 [t('预测','Prediction','Prévision'),props.trial.prediction===props.trial.operator?.expectation?'':props.trial.prediction],
 [t('竞争解释','Rival explanation','Explication concurrente'),props.trial.rival],
 [t('实测解读','Interpretation','Interprétation'),props.trial.interpretation],
 [t('修订','Revision','Révision'),props.trial.revision]
] as const)
const breakdown=computed(()=>[
 {title:t('分折增益','Gains by fold','Gains par pli'),data:stats.value.fold_delta,names:stats.value.fold_ids?.map(id=>'#'+id)||[]},
 {title:t('分类别增益','Gains by class','Gains par classe'),data:stats.value.class_delta,names:names.value}
].filter(part=>part.data?.length))
</script>
<template>
 <div class="trial-detail">
  <header>
   <b>{{trialMetric(trial.metric)}}</b>
   <span>{{t('事前预期','Prespecified','Prévu')}} {{trial.direction==='increase'?'>':'<'}} {{trialValue(trial.metric,trial.threshold)}}</span>
   <span>{{foldScope}} · {{t('实测','Observed','Mesuré')}} <b>{{trialValue(trial.metric,trial.observed)}}</b></span>
   <strong>{{predictionLabel(trial)}}</strong>
  </header>
  <p class="scope">{{t('各方案均在训练集内与原模型比较。达到阈值后仍需独立检验。','Each trial compares against the original model within training data. Meeting the threshold still requires independent confirmation.','Chaque essai sur les données d’entraînement est comparé au modèle initial. Une vérification indépendante reste nécessaire.')}} <span v-if="stats.n"> · n = {{stats.n}}</span></p>
  <SeedReview v-if="trial.seed_evidence" :training="trial.seed_evidence"/>
  <ImplementationChecks v-if="trial.consistency?.implementation" :record="trial.consistency.implementation" :trial="trial.id"/>
  <GainForecast v-if="forecast" :forecast="forecast" :trial="trial.id" :baseline="stats.baseline"/>
  <DerivationLedger v-if="trial.formal" :key="trial.id" :trial="trial" :search="search" :flow="benchmark.dependencies?.[trial.id]" @knowledge="$emit('knowledge',$event)"/>
  <OperatorCheck v-if="trial.operator" :operator="trial.operator" :trial-id="trial.id" :parent="trial.parent" :classes="benchmark.classes" @knowledge="$emit('knowledge',$event)"/>
  <dl class="facts">
   <div>
    <dt>{{foldScope}}<br>{{t('基线 → 候选','Baseline → candidate','Référence → candidat')}}</dt>
    <dd>{{fitAccuracy(stats.baseline)}} → {{fitAccuracy(stats.candidate)}}</dd>
   </div>
   <div><dt>{{trialMetric('delta')}}</dt><dd>{{fitGain(stats.delta)}}</dd></div>
   <div>
    <dt>{{t('95% 分组配对自助法区间','95% paired group bootstrap interval','Intervalle bootstrap apparié par groupe à 95 %')}}</dt>
    <dd>{{fitInterval(stats.low,stats.high)}} {{t('个百分点','pp','points')}}</dd>
   </div>
   <div>
    <dt>{{t('类别占比压力区间','Class mix stress bounds','Bornes sous variation des proportions')}}</dt>
    <dd>{{fitInterval(stats.stress_low,stats.stress_high)}} {{t('个百分点','pp','points')}}</dd>
   </div>
   <div><dt>{{t('对数损失（候选 − 基线）','Log loss (candidate − baseline)','Perte logarithmique (candidat − référence)')}}</dt><dd>{{Number.isFinite(stats.loss_delta)?signed(stats.loss_delta):'—'}}</dd></div>
   <div><dt>{{t('错转对 / 对转错','Corrected / new errors','Corrections / nouvelles erreurs')}}</dt><dd>{{stats.improved}} / {{stats.harmed}}</dd></div>
  </dl>
  <TrialSource :key="runId+'/'+trial.id" :run-id="runId" :diagnostic="trial.id" :impact="stats.impact"/>
  <p class="scope">{{t('压力区间固定各类表现，将每类占比限制在原训练占比的 0.5 至 1.5 倍，且合计为 100%。','Stress bounds hold class performance fixed and vary class shares from 0.5 to 1.5 times their training shares, totaling 100%.','Les performances par classe restent fixes. Chaque proportion varie de 0,5 à 1,5 fois sa valeur initiale, pour un total de 100 %.')}}</p>
  <div v-if="stats.break_even_tv!==undefined" class="break-even">
   <b>{{t('平均增益归零所需的最小占比调整','Minimum shift for zero average gain','Variation minimale pour un gain moyen nul')}}</b>
   <strong v-if="stats.break_even_tv===null">{{t('仅靠调整类别占比无法归零','No class mix yields zero gain','Aucune répartition ne donne un gain nul')}}</strong>
   <strong v-else>{{share(stats.break_even_tv)}}</strong>
   <p class="scope">{{t('从训练集的类别分布出发，固定各类增益，在类别间重新分配总占比。此处允许任意类别比例，不受上方倍数限制，仅用于分析敏感性，不能据此推断测试集分布。','Starting from training shares, move weight between classes while keeping each class gain fixed. Any class mix is allowed, beyond the stress bounds above. This sensitivity analysis cannot infer the test distribution.','Les poids initiaux sont ceux de l’entraînement. On les redistribue à gains par classe fixes, sans les limites ci-dessus. Cette analyse de sensibilité ne permet pas de déduire la répartition du test.')}}</p>
   <details v-if="stats.break_even_tv!==null&&stats.break_even_prior?.length">
    <summary>{{support?t('类别占比 · 训练集 → 假设增益归零时','Class shares · Training → hypothetical tie','Proportions · Entraînement → égalité hypothétique'):t('增益归零时的假设占比','Hypothetical class shares at zero gain','Proportions hypothétiques à gain nul')}}</summary>
    <div class="breakdown">
     <div v-for="(p,i) in stats.break_even_prior" :key="i">
      <span>{{names[i]||'#'+(i+1)}}</span>
      <strong><template v-if="support&&stats.class_support?.[i]!=null">{{share(stats.class_support[i]/support)}} → </template>{{share(p)}}</strong>
     </div>
    </div>
   </details>
  </div>
  <p v-if="stats.neighborhood_gap!=null" class="scope">{{t('近邻标签一致组增益 − 不一致组增益','Gain with matching neighbor labels − gain with different labels','Gain avec étiquettes voisines identiques − gain avec étiquettes différentes')}} <b>{{fitGain(stats.neighborhood_gap)}}</b></p>
  <p class="warning" v-for="w in stats.warnings" :key="w">{{diagnosticWarning(w)}}</p>
  <details v-if="breakdown.length">
   <summary>{{breakdown.map(part=>part.title).join(' · ')}}</summary>
   <div v-for="part in breakdown" :key="part.title" class="breakdown">
    <b>{{part.title}}</b>
    <div v-for="(delta,i) in part.data" :key="i"><span>{{part.names[i]||'#'+(i+1)}}</span> <strong>{{fitGain(delta)}}</strong></div>
   </div>
  </details>
  <section v-if="selected" class="choices">
   <b>{{t('实际选中记录','Recorded selection','Sélection enregistrée')}} · {{trial.id}} · <MathLabel :text="trial.title"/></b>
   <p class="scope">{{foldScope}}</p>
   <div v-for="row in benchmark.inquiry?.trials" :key="row.id">
    <strong>{{row.id}}</strong>
    <span v-if="row.stats.n">{{t('答对','Correct','Corrects')}} {{Math.round(row.stats.candidate*row.stats.n)}} / {{row.stats.n}}</span>
    <span>{{t('纠正','Fixed','Corrigés')}} {{row.stats.improved}}</span>
    <span>{{t('新增错误','New errors','Nouvelles erreurs')}} {{row.stats.harmed}}</span>
   </div>
   <details>
    <summary>{{t('Agent 选择依据与取舍 · 原文','Agent rationale and trade-off · original','Motif et compromis de l’agent · texte original')}}</summary>
    <p class="scope">{{t('文字可能误述数量或方案，以选中编号、运行代码及配对记录为准。','Verify narrative claims against the selected ID, executed code and paired records.','Vérifiez le commentaire à partir du code exécuté, de l’essai retenu et des relevés appariés.')}}</p>
    <Article :content="selected.reason"/>
    <Article :content="selected.tradeoff"/>
   </details>
  </section>
  <dl class="explanation">
   <template v-for="[name,value] in notes" :key="name">
    <template v-if="value"><dt>{{name}}</dt><dd><Article :content="value"/></dd></template>
   </template>
   <template v-if="trial.cards?.length&&!trial.operator">
    <dt>{{t('方法出处','Sources','Sources')}}</dt>
    <dd class="citations">
     <span v-for="card in trial.cards" :key="card">
      <template v-for="(id,i) in card.split('/')" :key="id"><span v-if="i"> / </span><button type="button" class="text-link" @click="$emit('knowledge',id)">{{id}}</button></template>
     </span>
    </dd>
   </template>
  </dl>
 </div>
</template>
<style scoped>
.trial-detail{container-type:inline-size;text-align:left;font-size:13px;color:var(--text);overflow-wrap:anywhere;line-height:1.65}
header,.citations{display:flex;flex-wrap:wrap;gap:5px 17px;align-items:baseline}
header{background:var(--canvas);padding:11px 15px;border-radius:6px}
header strong{margin-left:auto;color:var(--tint)}
.scope,.warning{margin:8px 0;color:var(--muted);font-size:13px;line-height:1.65}
.warning{color:#6252a4}
.break-even{margin:10px 0;padding:9px 13px;border-left:2px solid var(--accent);background:var(--canvas)}
.break-even>strong{color:var(--tint);margin-left:10px}
.break-even .scope,.break-even details{margin:5px 0 0}
.facts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px 18px;padding:13px 0;border-block:1px solid var(--line)}
dt{color:var(--muted)}
.facts dd{font-variant-numeric:tabular-nums;font-size:14px;font-weight:550;color:var(--ink)}
details{border:0;padding:0;margin:8px 0}
summary{color:var(--accent)}
.breakdown{display:grid;grid-template-columns:repeat(auto-fit,minmax(154px,1fr));gap:5px 18px;margin-top:9px;max-height:215px;overflow:auto}
.breakdown>b{grid-column:1/-1}
.breakdown>div{display:flex;gap:6px;justify-content:space-between;align-items:baseline;border-bottom:1px solid var(--line)}
.breakdown strong{white-space:nowrap;font-weight:500}
.explanation{display:grid;grid-template-columns:minmax(96px,14%) minmax(0,1fr);gap:10px 18px;margin-top:15px;padding-top:13px;border-top:1px solid var(--line)}
.explanation dt{padding-top:2px;font-weight:550}
.choices{padding:13px 0;border-top:1px solid var(--line);margin-top:12px}
.choices>div{display:flex;flex-wrap:wrap;gap:4px 20px;color:var(--text);padding-top:5px;font-variant-numeric:tabular-nums}
.choices>div strong{color:var(--accent)}
.explanation :deep(.kb-article){font-size:14px}
.explanation :deep(.kb-article p){margin:0}
@container(max-width:680px){.facts{grid-template-columns:repeat(2,minmax(0,1fr))}.explanation{grid-template-columns:minmax(0,1fr);gap:5px}.explanation dt:not(:first-child){margin-top:7px}}
</style>
