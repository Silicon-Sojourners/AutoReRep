<script setup lang="ts">
import {computed,ref} from 'vue'
import {ArrowRightOutlined,DatabaseOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {decimal,signed} from '../lab/model'
import {fitAccuracy,fitChange,fitGain,trainingComparison,type DiagnosticTrial,type TrainingProbe} from './benchmark'

const props=defineProps<{trials:(DiagnosticTrial|TrainingProbe)[],chosen?:string,selection?:string,compact?:boolean}>()
defineEmits<{open:[id:string]}>()
const pick=ref('')
const options=computed(()=>props.trials.filter(row=>row.full_training?.rows.length))
const current=computed(()=>{
 const active=options.value.find(r=>r.id===(pick.value||props.selection))??options.value.find(r=>r.id===props.chosen)??options.value.at(-1)
 return active&&trainingComparison(active)
})
const conditions=computed(()=>{
 const data=current.value
 if(!data)return []
 const all=t('拟合集','Fit rows','Exemples fournis')
 const excluded=t('排除当前折','Other folds','Autres plis')
 const {full,folded,contrast}=data
 const refitted=full.rows.length>1
 return [
  {id:'A',readout:refitted?all:t('原读出','Original','Initial'),operator:all,values:full},
  ...(contrast?[{id:'B',readout:all,operator:excluded,values:contrast,gap:contrast.support_gap,pair:'A − B'}]:[]),
  ...(folded?[{id:refitted?'C':'B',readout:refitted?excluded:t('原读出','Original','Initial'),operator:excluded,values:folded,gap:contrast?.checkpoint_gap,pair:'B − C'}]:[])
 ]
})
</script>

<template>
 <section v-if="current" class="training-review" :class="{compact}">
  <header>
   <h3><DatabaseOutlined/> {{current.probe?t('拟合集探查','Fit-split probe','Sondage sur les exemples fournis'):t('拟合内与折外对照','In-sample and fold controls','Ajustement et contrôles hors pli')}}</h3>
   <span>n = {{current.full.n}} · {{t('种子','Seeds','Graines')}} {{current.full.rows.map(r=>r.seed).join(' / ')}}</span>
   <button v-if="!compact" type="button" class="text-link" @click="$emit('open',current.id)">{{current.id}} · Evidence Hub <ArrowRightOutlined/></button>
  </header>
  <div v-if="options.length>1" class="choices" role="group" :aria-label="t('选择训练记录','Choose a training record','Choisir un diagnostic')">
   <button v-for="trial of options" :key="trial.id" type="button" :title="trial.title" :aria-pressed="current.id===trial.id" @click="pick=trial.id">
    {{trial.id}} <span v-if="trial.id===chosen&&'stats' in trial">· {{t('已选','Selected','Retenu')}}</span>
   </button>
  </div>
  <p class="name" v-if="!compact">{{current.id}} · {{current.title}}</p>
  <div class="training-totals">
   <div><span>{{t('拟合内准确率 · 基线 → 干预','In-sample accuracy · baseline → edit','Exactitude sur les exemples fournis · avant → après')}}</span>
    <b>{{fitAccuracy(current.baseline)}} → {{fitAccuracy(current.candidate)}} <strong>{{fitGain(current.full.mean)}}</strong></b>
   </div>
   <div><span>{{current.full.rows.length>1?t('共同纠正 / 误伤','Shared fixes / harms','Corrections / erreurs induites communes'):t('纠正 / 误伤','Fixes / harms','Corrections / erreurs induites')}}</span>
    <b>{{current.full.shared_fixes}} / {{current.full.shared_harms}}</b>
   </div>
   <div v-if="current.full.checked"><span>{{t('位移不符 / 检查','Mismatches / checks','Écarts / contrôles')}}</span>
    <b>{{current.full.mismatch}} / {{current.full.checked}}</b>
   </div>
  </div>
  <p v-if="current.probe">{{t('仅在拟合样本上探查。未做折外对照，不参与候选选择或独立测试。','Training examples only. This probe has no fold controls and cannot enter selection or independent testing.','Sondage sur les exemples d’entraînement uniquement. Sans contrôle hors pli, il reste exclu de la sélection et du test indépendant.')}}</p>
  <p v-else>{{t('拟合内评测复用本次提供的训练样本。这里的变化用于定位问题，泛化收益仍须独立测试。','In-sample evaluation reuses the supplied training examples. These changes help diagnose the model. Generalization requires independent testing.','L’évaluation réutilise les exemples d’ajustement. Ces écarts aident au diagnostic. La généralisation exige un test indépendant.')}}</p>
  <div v-if="current.folded" class="scroll">
   <table>
    <thead><tr>
     <th scope="col">{{t('组','Arm','Bras')}}</th>
     <th scope="col">{{t('读出拟合','Readout fit','Ajustement de la sortie')}}</th>
     <th scope="col">{{t('算子拟合','Operator fit','Ajustement de l’opérateur')}}</th>
     <th scope="col">{{t('平均增益','Mean gain','Gain moyen')}}</th>
     <th scope="col" v-if="current.contrast">{{t('增益差','Gain gap','Écart')}}</th>
    </tr></thead>
    <tbody>
     <tr v-for="arm in conditions" :key="arm.id">
      <th scope="row">{{arm.id}}</th>
      <td>{{arm.readout}}</td><td>{{arm.operator}}</td>
      <td><b>{{fitGain(arm.values.mean)}}</b></td>
      <td v-if="current.contrast"><template v-if="arm.gap!=null"><span>{{arm.pair}}</span> {{fitGain(arm.gap)}}</template><template v-else>—</template></td>
     </tr>
    </tbody>
   </table>
  </div>
  <p v-if="current.contrast">{{t('B 保留拟合内读出。A − B 反映算子拟合样本变化，B − C 还包含重训读出的影响。两项差值都不能单独证明记忆效应。','B keeps the in-sample readout. A − B reflects a change in the operator’s fitting sample. B − C includes refitting the readout. Neither gap alone proves memorization.','B garde la sortie ajustée. A − B reflète le changement des données de l’opérateur. B − C inclut le réajustement de la sortie. Ces écarts ne prouvent pas la mémorisation.')}}</p>
  <p v-else-if="current.folded&&current.full.rows.length===1">{{t('B 只在拟合算子时排除本折，原读出可能已见过这些样本。','B excludes the fold only when fitting the operator. The original readout may have seen these rows.','B exclut le pli pour l’opérateur uniquement. La sortie initiale peut avoir vu ces lignes.')}}</p>
  <details :key="current.id">
   <summary>{{t('逐种子核对 · 纠正与误伤','Fixes and harms by seed','Corrections et erreurs induites par graine')}}</summary>
   <div class="scroll">
    <table>
     <caption>{{t('各组增益以百分点计，下方为纠正 / 误伤数。损失和间隔仅列拟合内结果。','Gains in pp with fixes / harms below. Loss and margin refer to the in-sample fit.','Gain en points et corrections / erreurs induites. Perte et marge pour l’ajustement sur les données fournies.')}}</caption>
     <thead><tr>
      <th scope="col">{{t('种子','Seed','Graine')}}</th>
      <th scope="col">{{t('拟合内准确率','In-sample accuracy','Exactitude sur les exemples fournis')}}</th>
      <th v-for="arm of conditions" :key="arm.id" scope="col">{{arm.id}}</th>
      <th scope="col">{{t('对数损失','Log loss','Perte log.')}}</th>
      <th scope="col">{{t('间隔变化','Δ margin','Δ marge')}}</th>
     </tr></thead>
     <tbody>
      <tr v-for="row of current.full.rows" :key="row.seed">
       <th scope="row">S{{row.seed}}</th>
       <td>{{fitAccuracy(row.baseline)}} → {{fitAccuracy(row.candidate)}}</td>
       <td v-for="arm of conditions" :key="arm.id">
        <template v-for="pair of arm.values.rows.filter(r=>r.seed===row.seed)" :key="pair.seed">
         <b>{{fitChange(pair.delta)}}</b>
         <small>{{pair.improved}} / {{pair.harmed}}</small>
        </template>
       </td>
       <td>{{decimal(row.loss_before)}} → {{decimal(row.loss_after)}}</td>
       <td>{{signed(row.margin_delta)}}</td>
      </tr>
     </tbody>
    </table>
   </div>
   <p>{{t('间隔为真实类别概率减去最高的其他类别概率。','Margin equals the true class probability minus the strongest rival probability.','La marge est la probabilité de la vraie classe moins celle de la classe rivale la plus probable.')}}</p>
   <div class="scroll" v-if="current.contrast?.rows.some(r=>r.baseline_errors)">
    <table>
     <caption>{{t('干预前，拟合内读出和折外读出错在相同样本上吗？','Before editing, did the in-sample and out-of-fold readouts miss the same examples?','Avant intervention, les deux sorties se trompent-elles sur les mêmes exemples ?')}}</caption>
     <thead><tr>
      <th scope="col">{{t('种子','Seed','Graine')}}</th>
      <th scope="col">{{t('两者都错','Both wrong','Deux erreurs')}}</th>
      <th scope="col">{{t('仅拟合内错','In-sample only','Ajustement seul')}}</th>
      <th scope="col">{{t('仅折外错','Out-of-fold only','Hors pli seul')}}</th>
      <th scope="col">{{t('两者都对','Both correct','Deux réponses correctes')}}</th>
     </tr></thead>
     <tbody>
      <tr v-for="{seed,baseline_errors} in current.contrast.rows" :key="seed">
       <th scope="row">S{{seed}}</th>
       <td>{{baseline_errors?.both_wrong??'—'}}</td><td>{{baseline_errors?.full_only??'—'}}</td>
       <td>{{baseline_errors?.fold_only??'—'}}</td><td>{{baseline_errors?.both_correct??'—'}}</td>
      </tr>
     </tbody>
    </table>
   </div>
  </details>
 </section>
</template>

<style scoped>
.training-review{min-width:0;color:var(--text);font:inherit;font-size:13px;line-height:1.55;font-variant-numeric:tabular-nums}
header,.training-totals,.choices{display:flex;flex-wrap:wrap;align-items:baseline;gap:8px 16px}
h3{font-size:15px;margin:0}
h3 .anticon,strong{color:var(--tint)}
header button{margin-left:auto}
.choices{gap:6px;max-height:80px;overflow:auto;margin-top:8px}
.choices button{border:1px solid var(--line);padding:4px 10px;border-radius:6px;color:var(--text);font-weight:550}
.choices button:is(:hover,[aria-pressed=true]){background:var(--soft);color:var(--tint);border-color:var(--accent)}
.name{font-weight:550;color:var(--ink);overflow-wrap:anywhere}
.training-totals{padding:12px 16px;background:var(--canvas);border-radius:8px;margin-top:10px}
.training-totals div{display:grid;gap:4px;flex:1 1 118px}
.training-totals div:first-child{flex:2 1 242px}
.training-totals b{font-size:16px}
strong{margin-left:6px;font-size:14px;white-space:nowrap}
.compact .training-totals{gap:8px 12px}
.compact .training-totals div:first-child{flex-basis:100%}
b{color:var(--ink);font-weight:550}
span,p,caption,small{color:var(--muted)}
p,caption{margin:8px 0;line-height:1.65}
.scroll{max-width:100%;overflow:auto}
table{border-collapse:collapse;text-align:right;width:100%}
td,th{padding:8px 9px;border-bottom:1px solid var(--line);font-weight:450}
th:first-child{text-align:left}
td{white-space:nowrap}
thead th,small{font-size:12px;color:var(--muted)}
tbody th{color:var(--tint);font-weight:600}
td span{display:inline-block;margin-right:6px;font-size:12px}
details{background:var(--canvas);padding:8px 12px;border-radius:6px;margin-top:10px}
summary{cursor:pointer;color:var(--accent)}
caption{text-align:left;caption-side:top}
small{display:block}
.compact :is(th,td){padding:7px 5px}
</style>
