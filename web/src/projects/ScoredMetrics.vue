<script setup lang="ts">
import {computed} from 'vue'
import {ArrowRightOutlined,FilterOutlined,FundOutlined,TableOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {decimal,measure,signed} from '../lab/model'
import {fitAccuracy,fitChange,pairedInterval,type Benchmark,type BenchmarkResult,type comparisonRows} from './benchmark'
import {reviewedForecast} from './insights'
import GainForecast from './GainForecast.vue'

const props=defineProps<{
 test:Benchmark
 result:BenchmarkResult
 scores:ReturnType<typeof comparisonRows>
 hasSeeds:boolean
}>()
const classification=computed(()=>props.result.metric==='accuracy')
const transfer=computed(()=>classification.value?props.test.transfer:undefined)
const shift=computed(()=>transfer.value?.error_shift)
const snapshot=computed(()=>props.test.prospective)
const reviewed=computed(()=>reviewedForecast(props.test))
const trainingBaseline=computed(()=>props.test.inquiry?.trials.find(r=>r.id===snapshot.value?.choice)?.stats.baseline)
const byClass=computed(()=>props.result.per_class?.filter(row=>row.n>0).map(row=>({
 ...row,delta:row.candidate_correct-row.baseline_correct
}))??[])
const scale=computed(()=>Math.max(1,...byClass.value.map(c=>Math.abs(c.delta))))
</script>
<template>
 <section class="results">
  <h3><TableOutlined/>{{t('测试分区实测','Test split results','Mesures sur la partition de test')}} · F1 <span v-if="hasSeeds">{{t('开发种子','Development seed','Graine de développement')}} {{test.seed}}</span><span class="note">n = {{result.n}} <span v-if="result.groups&&result.groups<result.n"> · {{result.groups}} {{t('组','groups','groupes')}}</span></span></h3>
  <table>
   <thead><tr>
    <th scope="col">{{t('指标','Metric','Indicateur')}}</th>
    <th scope="col">{{t('原始基线','Original baseline','Modèle initial')}}</th>
    <th scope="col">{{t('候选方案','Candidate','Candidat')}}</th>
    <th scope="col">{{t('增益（正值为改善）','Gain (positive is better)','Gain (positif si amélioration)')}}</th>
   </tr></thead>
   <tbody>
    <tr v-for="row in scores" :key="row.metric">
     <th scope="row">{{row.label}}</th><td>{{row.baseline}}</td><td>{{row.candidate}}</td><td>{{row.delta}}</td>
    </tr>
   </tbody>
  </table>
  <div class="row paired-test">
   <span v-if="pairedInterval(result)">{{measure(result.metric)}} · {{result.groups&&result.groups<result.n?t('增益的 95% 分组配对自助法区间','95% paired group bootstrap interval for gain','Intervalle du gain par bootstrap apparié par groupe à 95 %'):t('增益的 95% 配对自助法区间','95% paired bootstrap interval for gain','Intervalle du gain par bootstrap apparié à 95 %')}} <b>{{pairedInterval(result)}}</b></span>
   <span v-if="classification&&Number.isFinite(result.p_value)">{{t('双侧精确 McNemar 检验','Two-sided exact McNemar test','Test exact bilatéral de McNemar')}} <b>p = {{decimal(result.p_value)}}</b></span>
   <span v-else-if="classification&&result.groups&&result.groups<result.n">{{t('组内样本相关，未计算逐例 McNemar 检验。','Within-group dependence precludes a row-level McNemar test.','La dépendance intragroupe exclut le test de McNemar par exemple.')}}</span>
  </div>
  <div class="row paired-test">
   <span>{{classification?t('错转对','Corrected','Erreurs corrigées'):t('改善样本','Improved samples','Exemples améliorés')}} <b>{{result.improved}}</b></span>
   <span>{{classification?t('对转错','New errors','Nouvelles erreurs'):t('退化样本','Worse samples','Exemples dégradés')}} <b>{{result.harmed}}</b></span>
   <span v-if="result.device">{{result.device}}</span>
   <span>{{t('耗时','Elapsed','Durée')}} <b>{{decimal(result.seconds)}} s</b></span>
   <span v-if="result.peak_mb">{{t('峰值显存','Peak VRAM','Pic de mémoire GPU')}} <b>{{decimal(result.peak_mb)}} MiB</b></span>
  </div>
  <GainForecast v-if="snapshot?.forecasts?.[snapshot.choice]&&reviewed" :forecast="snapshot.forecasts[snapshot.choice]" :trial="snapshot.choice" :review="reviewed" :baseline="trainingBaseline"/>
  <div v-if="transfer" class="transfer">
   <div class="row">
    <b><FundOutlined/> {{t('评分后回顾','After scoring','Après évaluation')}} · {{transfer.selected}} → F1</b>
    <span>{{t('准确率增益（百分点）','Accuracy gain (pp)','Gain d’exactitude (points)')}}</span>
    <span v-if="transfer.reversed" class="reversal">{{t('增益方向反转','Gain changed sign','Inversion du signe du gain')}}</span>
   </div>
   <div class="row sequence">
    <span>{{t('训练折','Training folds','Plis d’entraînement')}} <strong>{{fitChange(transfer.training_delta)}}</strong></span>
    <ArrowRightOutlined/>
    <span>{{t('仅换为测试类别占比','Test class mix only','Proportions du test uniquement')}} <strong>{{fitChange(transfer.reweighted_delta)}}</strong></span>
    <ArrowRightOutlined/>
    <span>{{t('测试分区实测','Observed on test split','Mesure sur la partition de test')}} <strong>{{fitChange(transfer.actual_delta)}}</strong></span>
   </div>
   <div class="row">
    <span>{{t('类别构成贡献','Class mix contribution','Contribution des proportions')}} <b>{{fitChange(transfer.mix_effect)}}</b></span>
    <span>{{t('剩余差异','Residual','Écart résiduel')}} <b>{{fitChange(transfer.residual)}}</b></span>
    <span>{{t('训练与测试类别占比的总变差距离','Total variation between train and test class shares','Distance de variation totale entre les proportions')}} <b>{{fitAccuracy(transfer.tv)}}</b></span>
   </div>
   <p class="note">{{t('推算固定训练折的各类增益。剩余差异可能来自类内表现、抽样或重新拟合。此回顾仅描述差异，不作因果归因，也未用于选择候选。','The estimate keeps training-fold gains for each class fixed. Residuals may reflect within-class performance, sampling or refitting. This retrospective comparison is descriptive and was excluded from selection.','Les gains par classe des plis restent fixes. L’écart résiduel peut refléter les performances par classe, l’échantillonnage ou le réajustement. Cette analyse descriptive après évaluation n’a pas servi à la sélection.')}}</p>
   <details v-if="shift" class="errors">
    <summary>{{t('纠错和误伤如何变化','Corrections and new mistakes','Corrections et nouvelles erreurs')}}</summary>
    <div class="row" v-for="(x,i) in [shift.fit,shift.test]" :key="i">
     <b>{{i?t('测试分区','Test','Test'):t('训练折','Training folds','Plis')}}</b>
     <span>{{t('原错中纠正','Fixed among errors','Erreurs corrigées')}} <strong>{{x.mistakes?x.fixed+' / '+x.mistakes:'—'}}</strong></span>
     <span>{{t('原对中误伤','Lost among correct','Bonnes réponses perdues')}} <strong>{{x.correct?x.harmed+' / '+x.correct:'—'}}</strong></span>
    </div>
    <p v-if="shift.reweighted!=null&&shift.remaining!=null" class="note">
     {{t('保持训练折纠错率与误伤率，只替换原模型错误占比，推算增益','Gain at the test error share with training correction and damage rates','Gain aux taux de correction et de perte fixes avec la part d’erreurs du test')}} <b>{{fitChange(shift.reweighted)}}</b> ·
     {{t('剩余差异','Residual','Écart résiduel')}} <b>{{fitChange(shift.remaining)}}</b> ·
     {{t('这项估计和类别占比分析从不同角度看同一差异，不能相加。','Do not add this estimate to the class-mix analysis.','Ne pas additionner cette estimation à celle par classe.')}}</p>
    <p v-else class="note">{{t('训练折缺少原错或原对样本，无法估计两类响应。','Training folds lack errors or correct predictions. Both rates cannot be estimated.','Les plis ne contiennent pas les deux types de réponse. Les deux taux ne sont pas estimables.')}}</p>
   </details>
  </div>
  <details v-if="classification&&byClass.length" class="class-details" :open="byClass.length<=12">
   <summary><FilterOutlined/> {{t('按类别核对正确数','Correct predictions by class','Prédictions correctes par classe')}} · {{byClass.length}}</summary>
   <div class="classes">
    <div class="class-row note">
     <span>{{t('类别','Class','Classe')}}</span>
     <span>{{t('样本','Samples','Exemples')}}</span>
     <span>{{t('基线 → 候选','Baseline → candidate','Référence → candidat')}}</span>
     <span>{{t('正确数变化','Change in correct count','Écart du nombre correct')}}</span>
     <span>Δ</span>
    </div>
    <div v-for="(c,i) in byClass" :key="i" class="class-row">
     <span>{{c.name}}</span><span>{{c.n}}</span>
     <span>{{c.baseline_correct}} → {{c.candidate_correct}}</span>
     <div class="axis"><i :class="{negative:c.delta<0}" :style="{left:50+Math.min(0,c.delta)*49/scale+'%',width:Math.abs(c.delta)*49/scale+'%'}"/></div>
     <b>{{signed(c.delta)}}</b>
    </div>
   </div>
  </details>
  <p class="note">{{t('本次对比只衡量两个预测器在相同测试样本上的表现。机制归因与干预验证仍需独立证据。','This test compares predictors on identical test examples. Mechanism attribution and intervention validation require separate evidence.','Ce test compare les prédicteurs sur les mêmes exemples. L’attribution du mécanisme et la validation de l’intervention exigent des preuves distinctes.')}}</p>
 </section>
</template>
<style scoped>
h3{font-size:15px;margin:0 0 9px}
summary{cursor:pointer}
.paired-test{margin-top:13px;font-size:13px;color:var(--muted);gap:7px 20px}
.results table{font-size:14px;border-collapse:collapse;table-layout:fixed;width:100%;margin:12px 0}
.results td,.results th{padding:10px 16px;text-align:right;border-bottom:1px solid var(--line);font-weight:400}
.results th:first-child{text-align:left}
.results thead th{font-size:13px;background:var(--canvas)}
.results tbody tr:first-child>*{color:var(--tint);font-weight:600}
.results details{padding:12px 0 0}
.results summary{color:var(--accent)}
.results p{margin:12px 0 0}
.transfer{margin-top:15px;padding:13px 16px;background:var(--canvas);border-radius:7px;color:var(--text);font-size:13px}
.transfer .row{gap:6px 18px;flex-wrap:wrap}
.transfer .sequence{margin-block:8px}
.transfer strong{font-size:16px;margin-left:4px;color:var(--tint)}
.transfer .reversal{color:#6252a4}
.transfer p{margin-top:7px}
.errors .row{margin-top:8px;font-variant-numeric:tabular-nums}
.errors .row>b{min-width:8em}
.classes{margin-top:12px;max-height:360px;overflow:auto}
.class-row{display:grid;grid-template-columns:1fr .55fr .9fr 1.3fr 52px;gap:12px;align-items:center;text-align:right;padding:7px 12px;font-size:13px}
.class-row>:first-child{text-align:left}
.class-row.note{background:var(--canvas);position:sticky;top:0;z-index:1}
.axis{position:relative;height:8px;background:var(--canvas);border-radius:3px}
.axis:before{position:absolute;content:'';left:50%;width:1px;top:-4px;bottom:-4px;background:#91a1ba}
.axis i{position:absolute;height:100%;border-radius:2px;background:#138577}
.axis i.negative{background:#7966ae}
@container(max-width:960px){.results td,.results th{padding-inline:9px}}
</style>
