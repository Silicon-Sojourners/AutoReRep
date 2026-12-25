<script setup lang="ts">
import {computed} from 'vue'
import {ExperimentOutlined,CheckCircleOutlined,ReadOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {signed} from '../lab/model'
import {fitAccuracy,fitInterval,type SeedReview,type TrainingSeeds} from './benchmark'
import {change} from './insights'

const props=defineProps<{review?:SeedReview,training?:TrainingSeeds,compact?:boolean}>()
const rep=computed(()=>props.review?.replication)
const trainingOnly=computed(()=>!props.review&&props.training)
const shared=computed(()=>rep.value??props.training)
const conflicts=computed(()=>rep.value?.conflicts??props.training?.conflicting)
const groups=computed(()=>{
 const data=props.review?.repair_cohorts
 return data?[
  {title:t('共同指向另一类','Both favor another class','Autre classe en commun'),...data.opposed},
  {title:t('其他样本','Remaining images','Autres images'),...data.other}
 ]:[]
})
const maximum=computed(()=>Math.max(.0001,...(props.review?.rows??props.training?.rows??[]).map(row=>Math.abs(row.delta))))
const changeBar=(v:number)=>({left:50+Math.min(v,0)/maximum.value*48+'%',width:Math.abs(v)/maximum.value*48+'%'})
const loss=(v:number|null)=>v!=null&&Number.isFinite(v)?signed(v):'—'
</script>
<template>
 <section v-if="rep||trainingOnly" class="seed-review" :class="{compact,validation:rep}">
  <header v-if="rep">
   <b><ReadOutlined/> {{t(rep.n+' 个验证种子的平均增益','Mean gain over '+rep.n+' held-out seeds','Gain moyen sur '+rep.n+' graines de validation')}}</b>
   <strong>{{change(rep.mean)}} {{t('个百分点','pp','points')}}</strong>
   <span>{{rep.positive}} / {{rep.n}} {{t('正增益','positive','positifs')}}</span>
   <span class="interval">{{t('95% 区间','95% interval','Intervalle à 95 %')}} {{fitInterval(rep.low,rep.high)}}</span>
   <span class="verdict" :class="{supported:rep.all_supported}">
    <CheckCircleOutlined v-if="rep.all_supported"/>
    {{rep.all_supported?t('均值与各验证区间均为正','All intervals positive, including the mean','Intervalles tous positifs, moyenne incluse'):t('验证区间未全部为正','Not all intervals positive','Intervalles non tous positifs')}}
   </span>
  </header>
  <header v-else-if="trainingOnly">
   <b><ExperimentOutlined/> {{t('跨种子训练诊断','Training across seeds','Diagnostic multi-graines')}}</b>
   <span>{{trainingOnly.positive}} / {{trainingOnly.rows.length}} {{t('正增益','positive','positifs')}}</span>
   <span>{{t('平均','Mean','Moyenne')}} <strong>{{change(trainingOnly.mean)}}</strong></span>
   <span>{{t('最低','Minimum','Minimum')}} <strong>{{change(trainingOnly.worst)}}</strong></span>
  </header>
  <template v-if="!compact">
   <p v-if="rep">{{t('固定同一算法与训练样本。仅汇总未参与选案的种子，同一测试样本先跨种子取均值，再按样本组重采样。区间只适用于这组种子，不能单独确认机制。','Algorithm and training examples are fixed. Effects are averaged per test example across held-out seeds before resampling example groups. Intervals apply to these seeds only and cannot establish a mechanism.','Algorithme et données fixes. Moyenne par exemple sur les graines de validation, puis rééchantillonnage des groupes. Ces intervalles dépendent des graines et ne confirment pas le mécanisme.')}}</p>
   <p v-else>{{t('仅使用训练折。增益和乱序、反向对照以百分点计。','Training folds only. Gains and both controls use percentage points.','Plis d’entraînement uniquement. Gains et témoins en points.')}}</p>
   <div class="table-wrap">
    <table>
     <thead><tr>
      <th>{{t('种子','Seed','Graine')}}</th>
      <template v-if="review">
       <th>{{t('基线 → 干预','Baseline → edit','Référence → essai')}}</th>
       <th>{{t('95% 区间','95% interval','Intervalle à 95 %')}}</th>
      </template>
      <template v-else>
       <th>{{t('反向','Reversed','Inversé')}}</th>
       <th>{{t('乱序','Shuffled','Permuté')}}</th>
      </template>
      <th>{{t('增益（百分点）','Gain (pp)','Gain (points)')}}</th>
      <th>{{t('纠正 / 误伤','Fixed / harmed','Corrigés / dégradés')}}</th>
      <th v-if="review">{{t('宏 F1 变化','Δ macro F1','Δ F1 macro')}}</th>
      <th>{{t('对数损失变化','Δ log loss','Δ perte log.')}}</th>
     </tr></thead>
     <tbody>
      <tr v-for="row in review?.rows??training?.rows" :key="row.seed" :class="{dev:'role' in row&&row.role==='development'}">
       <th scope="row">S{{row.seed}} <small v-if="'role' in row">{{row.role==='development'?t('开发','Development','Développement'):t('验证','Held out','Validation')}}</small></th>
       <template v-if="'baseline' in row">
        <td>{{fitAccuracy(row.baseline)}} → {{fitAccuracy(row.candidate)}}</td>
        <td>{{fitInterval(row.low,row.high)}}</td>
       </template>
       <template v-else><td>{{change(row.reverse)}}</td><td>{{change(row.null)}}</td></template>
       <td class="gain"><i><em :style="changeBar(row.delta)" :class="{negative:row.delta<0}"/></i> {{change(row.delta)}}</td>
       <td>{{row.improved}} / {{row.harmed}}</td>
       <td v-if="'macro_f1_delta' in row">{{change(row.macro_f1_delta)}}</td>
       <td>{{loss(row.loss_delta)}}</td>
      </tr>
     </tbody>
    </table>
   </div>
   <div v-if="shared" class="stability">
    <b>{{rep?t('仅验证种子','Held-out seeds only','Validation seule'):t('仅训练折','Training only','Entraînement seul')}}</b>
    <span v-if="rep">{{t('最低增益','Minimum gain','Gain minimal')}} <b>{{change(rep.minimum)}} {{t('个百分点','pp','points')}}</b></span>
    <span v-if="shared.shared_fixes!=null">{{t('共同纠正','Always fixed','Toujours corrigés')}} <b>{{shared.shared_fixes}}</b></span>
    <span v-if="shared.shared_harms!=null">{{t('共同误伤','Always harmed','Toujours dégradés')}} <b>{{shared.shared_harms}}</b></span>
    <span v-if="conflicts!=null">{{t('纠正与误伤冲突','Conflicting outcomes','Effets contradictoires')}} <b>{{conflicts}}</b></span>
    <span v-if="trainingOnly&&trainingOnly.beats_controls!=null">{{t('优于两项对照','Beats both controls','Dépasse les deux témoins')}} <b>{{trainingOnly.beats_controls}} / {{trainingOnly.rows.length}}</b></span>
   </div>
   <p v-if="review">{{t('区间和宏 F1 变化以百分点计。对数损失为候选减基线，越低越好。','Intervals and macro F1 changes use percentage points. Log loss is candidate minus baseline. Lower is better.','Intervalles et écart de F1 macro en points. Perte logarithmique en valeur brute, plus petite est préférable.')}}</p>
   <details v-if="groups.length" class="cohorts">
    <summary>{{t('几何线索与实际纠错','Geometric clues and observed corrections','Indices géométriques et corrections observées')}}</summary>
    <p>{{t('在主干切入点，最近类别中心与最近训练向量都指向同一类别，且所有验证种子的原模型都未选它。分组不读取测试标签。下表只用于解释已封存结果。','At the cached backbone input, the nearest class center and training vector agree on a class no baseline replication chose. Groups use no test labels. These results are descriptive.','Au point de reprise, centre et vecteur les plus proches indiquent une classe rejetée par toutes les références. Groupes définis sans étiquettes de test. Analyse descriptive.')}}</p>
    <div class="table-wrap"><table>
     <thead><tr><th>{{t('分组','Group','Groupe')}}</th><th>n</th><th>{{t('全部纠正 / 共同错误','Fixed by all / shared errors','Corrigés / erreurs communes')}}</th>
     <th>{{t('全部误伤 / 稳定正确','Harmed by all / always correct','Dégradés / toujours corrects')}}</th><th>{{t('增益','Gain','Gain')}}</th></tr></thead>
     <tbody><tr v-for="row in groups" :key="row.title">
      <th scope="row">{{row.title}}</th><td>{{row.n}}</td><td>{{row.shared_fixes}} / {{row.common_errors}}</td>
      <td>{{row.shared_harms}} / {{row.stable_correct}}</td><td>{{row.delta==null?'—':change(row.delta)}}</td>
     </tr></tbody>
    </table></div>
   </details>
  </template>
 </section>
</template>
<style scoped>
.cohorts{margin-top:12px;border-top:1px solid var(--line);padding-top:10px}
.cohorts summary{font-weight:600;cursor:pointer}
.cohorts summary:focus-visible{outline:2px solid var(--primary);outline-offset:3px}
.seed-review{font-size:13px;color:var(--text);min-width:0;max-width:100%;font-variant-numeric:tabular-nums;container-type:inline-size}
header{display:flex;align-items:center;flex-wrap:wrap;gap:6px 14px;border-radius:9px;background:var(--canvas);padding:12px 15px}
header b{font-size:14px}
header .anticon{color:var(--tint);margin-right:4px}
.validation header{background:linear-gradient(105deg,var(--soft),#f3f7fc);font-variant-numeric:tabular-nums}
.verdict{margin-left:auto;color:#604397}
header strong{font-size:17px;color:var(--tint)}
.supported,.supported .anticon{color:#067467}
.stability{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:12px;color:var(--muted);margin-top:12px}
.stability b{color:var(--text);font-weight:560}
.compact header{padding:8px 12px;gap:4px 12px;margin-top:9px}
.compact strong{font-size:15px}
.validation header strong{font-size:21px;line-height:1.25;letter-spacing:-.02em}
@container(min-width:590px){
 .validation header{display:grid;grid-template-columns:minmax(30%,1fr) auto minmax(20%,.9fr);align-items:center;gap:3px 19px;padding:12px 16px}
 .validation header b{font-size:13px}
 .validation header strong{grid-area:2/1}
 .validation header .verdict{grid-area:1/3/3;line-height:1.55;text-align:right}
}
p{font-size:13px;line-height:1.65;margin-top:9px;color:var(--muted)}
.table-wrap{margin-top:12px;overflow:auto;max-height:298px;border:1px solid var(--line);border-radius:8px}
table{width:100%;white-space:nowrap;border-collapse:collapse}
th,td{text-align:right;font-weight:400;padding:10px 12px}
th:first-child{text-align:left}
thead{position:sticky;top:0;z-index:1;background:var(--canvas);font-size:12px;color:var(--muted)}
tbody th{color:var(--ink);font-weight:600}
tbody th small{font-weight:400;margin-left:6px;font-size:12px}
tbody tr+tr{border-top:1px solid var(--line)}
tbody tr.dev{color:var(--muted)}
.gain{font-weight:600}
.gain i{width:66px;height:16px;position:relative;display:inline-block;float:left;margin-right:10px}
.gain i:before{content:'';position:absolute;inset:0 50%;border-left:1px solid #a5b4c5}
em{position:absolute;height:6px;top:5px;background:#168f89;border-radius:5px}
em.negative{background:#7857b8}
@container(max-width:850px){.gain i{display:none}th,td{padding:9px}}
</style>
