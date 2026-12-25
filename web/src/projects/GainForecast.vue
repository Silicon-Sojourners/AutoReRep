<script setup lang="ts">
import {computed} from 'vue'
import {t} from '../i18n'
import {fitChange,fitInterval,type Benchmark,type GainForecast} from './benchmark'
import {change,direction} from './insights'
import ForecastStress from './ForecastStress.vue'
const props=defineProps<{forecast:GainForecast,trial:string,review?:Benchmark['forecast_review'],baseline?:number}>()
const extent=computed(()=>Math.max(Math.abs(props.forecast.low),Math.abs(props.forecast.high),Math.abs(props.forecast.point),Math.abs(props.review?.actual??0),.001))
const x=(v:number)=>50+47*v/extent.value+'%'
const label=computed(()=>({
 fragile:t('方向敏感','Sensitive direction','Signe fragile'),
 limited:t('方向不确定','Direction uncertain','Signe incertain'),
 consistent:t('方向一致','Consistent direction','Signe cohérent')
})[props.forecast.confidence])
const comparisons=computed(()=>{
 const p=props.forecast
 return [
  [t('移除一折','Omit one fold','Retirer un pli'),fitInterval(p.leave_one_fold_low,p.leave_one_fold_high)],
  [t('移除一组','Omit one group','Retirer un groupe'),fitInterval(p.leave_one_group_low,p.leave_one_group_high)],
  [t('调整类别占比','Vary class shares','Varier les proportions'),fitInterval(p.mix_low,p.mix_high)]
 ]
})
</script>
<template>
 <section class="gain-forecast">
  <header>
   <strong>{{review?t('评分前预测与实测','Forecast vs. outcome','Prévision et résultat'):t('训练侧泛化预测','Training-only forecast','Prévision sur entraînement')}} · {{trial}}</strong>
   <span>{{review?direction(forecast.point,review.actual):label}}</span>
   <small>Top-1 · {{t('百分点','pp','points')}}</small>
  </header>
  <div class="values">
   <span>{{t('预计增益','Expected gain','Gain prévu')}} <b>{{change(forecast.point)}}</b></span>
   <span>{{t('敏感性范围','Sensitivity range','Plage de sensibilité')}} <b>{{fitInterval(forecast.low,forecast.high)}}</b></span>
   <template v-if="review">
    <span class="observed">{{t('测试实测','Observed','Mesuré')}} <b>{{change(review.actual)}}</b></span>
    <span>{{t('实测 − 预测','Observed − forecast','Mesure − prévision')}} <b>{{change(review.error)}}</b></span>
   </template>
  </div>
  <div class="scale" aria-hidden="true">
   <i :style="{left:x(forecast.low),right:x(-forecast.high)}"/><em/>
   <span :style="{left:x(forecast.point)}"/>
   <strong v-if="review" :style="{left:x(review.actual)}"/>
  </div>
  <div class="ticks" aria-hidden="true"><span>{{fitChange(-extent)}}</span><span>0</span><span>{{fitChange(extent)}}</span></div>
  <p class="ceiling" v-if="baseline===1">{{t('原模型已答对本次提供的全部训练样本。这组数据无法直接估计还能纠正多少新样本。零增益预测不能排除样本外改善或退化。','The original model solved every supplied training case. New corrections are unobserved. A zero estimate cannot rule out gains or harm on unseen cases.','Le modèle initial réussit tous les exemples d’entraînement fournis. Aucune correction supplémentaire n’y est observable. Une estimation nulle reste compatible avec un gain ou une perte sur de nouveaux exemples.')}}</p>
  <p>{{t('仅用训练折估计。范围反映样本量、候选数与分布变化，不能当作测试置信区间。','Estimated on training folds. The sensitivity range reflects sample size, search and class mix. It has no calibrated test coverage.','Estimation sur les plis d’entraînement. La plage tient compte de l’effectif, du nombre de candidats et des proportions. Sa couverture en test est inconnue.')}}</p>
  <ForecastStress v-if="forecast.generalization" :risk="forecast.generalization" :point="forecast.point" :raw="forecast.raw"/>
  <details>
   <summary>{{forecast.folds}} {{t('折','folds','plis')}} · {{forecast.groups}} {{t('组','groups','groupes')}} · {{forecast.tried}} {{t('个候选','candidates','candidats')}} · {{t('查看假设与压力测试','Assumptions and stress tests','Hypothèses et robustesse')}}</summary>
   <div class="values">
    <span v-if="forecast.generalization">{{t('调整前的平滑估计','Smoothed estimate before adjustment','Estimation lissée avant ajustement')}} <b>{{change(forecast.generalization.previous_point)}}</b></span>
    <span v-for="pair in comparisons" :key="pair[0]">{{pair[0]}} <b>{{pair[1]}}</b></span>
   </div>
   <p>{{t('假设同类样本的效应可迁移。按有效组数，对纠正、新错和其余情况各加半个计数。删组或删折时不重训。各类占比可在训练值的 0.5 至 1.5 倍内调整。无法排除原权重见过训练样本或反复选型的影响。','Assumes stable within-class effects. Add half a count per paired outcome using the effective group count. Block deletions use fixed predictions. Class shares vary from 0.5 to 1.5 times training shares. Checkpoint exposure and adaptive reuse remain possible.','Suppose des effets stables par classe. Un demi-cas est ajouté par issue appariée à l’effectif ajusté par groupe. Les retraits conservent les prédictions. Les proportions varient entre 0,5 et 1,5 fois celles d’entraînement. Une exposition préalable ou des choix adaptatifs restent possibles.')}}</p>
  </details>
 </section>
</template>
<style scoped>
.gain-forecast{font-size:13px;line-height:1.65;color:var(--text);padding:14px 16px;background:var(--canvas);border-radius:8px;margin-block:14px;font-variant-numeric:tabular-nums}
header,.values{display:flex;align-items:baseline;flex-wrap:wrap;gap:5px 24px}
header{gap:5px 12px}
header strong{color:var(--ink);font-size:14px}
header span{color:var(--tint)}
small{margin-left:auto;font-size:12px;color:var(--muted)}
.values{margin:9px 0}
.values b{color:var(--ink);font-size:15px;font-weight:560;margin-left:4px}
.values span:first-child b{color:var(--tint)}
.values .observed b{color:#7066c4}
.scale{height:3px;background:var(--line);position:relative;margin:17px 0}
.scale>*{position:absolute;top:50%;transform:translate(-50%,-50%)}
.scale i{transform:translateY(-50%);height:7px;border-radius:6px;background:color-mix(in srgb,var(--accent) 36%,var(--canvas))}
.scale em{left:50%;width:1px;height:20px;background:var(--muted)}
.scale span,.scale strong{width:12px;height:12px;background:var(--accent);border:2px solid var(--canvas);border-radius:100%}
.scale strong{transform:translate(-50%,-50%) rotate(45deg);background:#7066c4;border-radius:2px}
.ticks{display:flex;justify-content:space-between;margin:-9px 0 6px;padding-inline:1%;color:var(--muted);font-size:11px}
.ticks span{min-width:5ch}
.ticks span:nth-child(2){text-align:center}
.ticks span:last-child{text-align:right}
summary{cursor:pointer;color:var(--accent)}
details{margin-top:6px}
p{color:var(--muted);margin:5px 0 0}
.ceiling{color:var(--ink);border-inline-start:3px solid var(--accent);padding-left:10px;margin-bottom:8px}
</style>
