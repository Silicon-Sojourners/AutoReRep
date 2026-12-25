<script setup lang="ts">
import { ArrowRightOutlined, BranchesOutlined } from '@ant-design/icons-vue'
import { t } from '../i18n'
import { decimal } from '../lab/model'
import { fitChange, fitGain, type directionRows } from './benchmark'

defineProps<{rows:ReturnType<typeof directionRows>, compact?:boolean}>()
defineEmits<{open:[id:string]}>()
const effect=(value?:number)=>value==null||!Number.isFinite(value)?'—':fitGain(value)
const doses=[['reverse','−1'],['opposite_half','−0.5'],['minus','−0.1'],['plus','+0.1'],['half','+0.5'],['candidate','+1']] as const
</script>

<template>
 <section v-if="rows.length" class="direction-review" :class="{compact}">
  <h3><BranchesOutlined/> {{t('方向核对与跨种子预测','Direction checks and cross-seed forecast','Contrôle de direction et prévision multi-graines')}}</h3>
  <p>{{t('以下是训练集内的折外反证。位移核对按种子累计，共同错误按样本计。预测用于比较候选，最终效果见独立测试。','Out-of-fold checks on the training set. Displacement checks count rows across seeds. Shared errors count distinct samples. Use forecasts to compare candidates and independent tests to assess gains.','Contrôles hors pli sur le jeu d’entraînement. Les déplacements sont comptés par graine, les erreurs communes par exemple. Les prévisions guident le choix. Le test indépendant évalue le gain.')}}</p>
  <div class="trial-strip" v-for="{id,check,forecast,full} in rows" :key="id">
   <button v-if="!compact" type="button" class="text-link" :aria-label="id+' · Evidence Hub'" @click="$emit('open',id)">{{id}} <ArrowRightOutlined/></button>
   <dl v-if="check">
    <dt>{{t('公式与位移','Formula vs. displacement','Formule et déplacement')}}</dt>
    <dd :class="{flag:check.mismatch}">{{t('不符 / 核对','Mismatched / checked','Écarts / vérifications')}} <b>{{check.mismatch}} / {{check.checked}}</b></dd>
    <dd :class="{flag:check.reversed}">{{t('方向相反','Opposite direction','Direction opposée')}} <b>{{check.reversed}}</b></dd>
    <dd>{{t('共同错误','Shared errors','Erreurs communes')}} <b>{{check.shared_errors}}</b></dd>
    <dd>{{t('共同纠正 / 误伤','Shared fixes / harms','Corrections / dégâts communs')}} <b>{{check.shared_fixes}} / {{check.shared_harms}}</b></dd>
   </dl>
   <dl v-if="check">
    <dt>{{t('局部反事实','Local counterfactuals','Contrefactuels locaux')}}</dt>
    <dd>{{t('原强度','Full dose','Dose entière')}} <b>{{effect(full)}}</b></dd>
    <dd>{{t('半强度','Half dose','Demi-dose')}} <b>{{effect(check.half_mean)}}</b></dd>
    <dd>{{t('等强度反向','Equal reverse dose','Dose inverse égale')}} <b>{{effect(check.reverse_mean)}}</b></dd>
    <dd :class="{flag:check.reverse_wins}">{{t('反向更优的种子','Seeds favoring reversal','Graines favorisant l’inverse')}} <b>{{check.reverse_wins}} / {{check.seeds}}</b></dd>
   </dl>
   <dl v-if="forecast">
    <dt>{{t('跨种子预计增益','Cross-seed forecast','Gain prévu multi-graines')}} <strong>{{effect(forecast.point)}}</strong></dt>
    <dd>{{t('原始估计','Raw estimate','Estimation brute')}} <b>{{effect(forecast.raw)}}</b></dd>
    <dd>{{t('可靠性系数','Reliability factor','Facteur de fiabilité')}} <b>{{decimal(forecast.reliability)}}</b></dd>
    <dd>{{t('最差种子','Worst seed','Pire graine')}} <b>{{effect(forecast.worst_seed)}}</b></dd>
    <dd>{{t('最差折','Worst fold','Pire pli')}} <b>{{effect(forecast.worst_fold)}}</b></dd>
   </dl>
   <div v-if="check&&(check.observed===0||check.identical_expression||check.independent_fit===false)" class="scope">
    <strong v-if="check.observed===0">{{t('没有共同活跃的样本，无法判定方向是否吻合。','No rows were active in both implementations. Direction agreement cannot be assessed.','Aucun exemple actif dans les deux versions. Impossible de vérifier la concordance des directions.')}}</strong>
    <p v-if="check.identical_expression">{{t('核对表达式与实现相同，无法独立验证公式。','The witness repeats the implementation. It cannot check the formula independently.','La formule témoin reproduit le code et ne fournit pas de contrôle indépendant.')}}</p>
    <p v-if="check.independent_fit===false">{{t('两份实现共享拟合状态，仅核对查询时的位移，未独立核对拟合步骤。','Both implementations share fitted state. Only query-time displacements were compared. The fitting step was not independently checked.','Les deux versions partagent le même état ajusté. Seul le déplacement à la requête a été comparé. L’ajustement reste à vérifier.')}}</p>
   </div>
   <details v-if="check?.rows?.length">
    <summary>{{t('逐种子位移与反向对照','Displacements and reverse controls by seed','Déplacements et témoins inverses par graine')}}</summary>
    <p v-if="check.observed!=null">{{t('两份实现同时产生位移','Both implementations active','Deux implémentations actives')}} <b>{{check.observed}} / {{check.checked}}</b>
     <template v-if="check.active_disagreements!=null"> · {{t('仅一份产生位移','Only one active','Une seule active')}} <b>{{check.active_disagreements}}</b></template>
    </p>
    <div class="dose-grid">
     <table>
      <caption>{{t('按位移倍数列出准确率变化（百分点），下方为纠正 / 误伤数','Accuracy change (pp) by displacement multiplier, with fixes / harms below','Écart de précision (points) par multiplicateur, avec corrections / erreurs induites')}}</caption>
      <thead><tr>
       <th scope="col">{{t('种子','Seed','Graine')}}</th>
       <th v-for="[name,label] of doses" :key="name" scope="col">{{label}}</th>
      </tr></thead>
      <tbody>
       <tr v-for="row of check.rows" :key="row.seed">
        <th scope="row">S{{row.seed}}</th>
        <td v-for="[name] of doses" :key="name">
         <template v-if="row.curve[name]">
          <b>{{fitChange(row.curve[name].delta)}}</b>
          <small>{{row.curve[name].fixes}} / {{row.curve[name].harms}}</small>
         </template>
         <template v-else>—</template>
        </td>
       </tr>
      </tbody>
     </table>
    </div>
   </details>
  </div>
  <p v-if="rows.some(row=>row.forecast)" class="caption">{{t('预测目标是未参与选案的新种子平均增益。可靠性系数用于收缩原始估计，不代表成功概率。','The target is the mean gain on unseen seeds. Reliability scales the estimate and does not measure success probability.','La cible est le gain moyen sur de nouvelles graines. Le facteur ajuste l’estimation et ne mesure pas la probabilité de réussite.')}}</p>
 </section>
</template>

<style scoped>
.direction-review{font-size:13px;line-height:1.55;color:var(--text);font-variant-numeric:tabular-nums}
h3{font-size:15px}
h3 .anticon,strong{color:var(--tint)}
p,dd{color:var(--muted)}
.trial-strip{border-top:1px solid var(--line);display:flex;flex-wrap:wrap;gap:12px 16px;margin-top:13px;padding-top:13px;align-items:start}
.trial-strip>button{flex:0 0 40px;display:inline-flex;align-items:center;gap:3px;font-weight:550}
.compact{padding:14px 0}
dl{flex:1 1 208px;margin:0;min-width:0}
dl+dl{border-left:1px solid var(--line);padding-left:12px}
dt,dd{margin:0;display:flex;align-items:baseline;flex-wrap:wrap;gap:2px 8px;justify-content:space-between}
dt{margin-bottom:6px;font-weight:600}
dd{padding:2px 0}
dd b{margin-left:auto}
b,strong{white-space:nowrap}
b{font-weight:500;color:var(--ink)}
.flag b{color:#654caa;font-weight:650}
.scope{flex:1 1 100%;border-left:3px solid #b9c8f4;padding-left:10px}
.scope strong{color:#654caa;white-space:normal}
details{flex:1 1 100%;min-width:0;padding:7px 12px;background:var(--canvas);border-radius:6px}
summary{cursor:pointer;color:var(--accent)}
details p,.caption{margin-top:8px}
.dose-grid{overflow:auto}
table{width:100%;border-collapse:collapse;text-align:right}
caption{caption-side:top;text-align:left;color:var(--muted);padding-block:8px}
td,th{white-space:nowrap;padding:6px 10px;border-bottom:1px solid var(--line)}
td:last-child{background:var(--soft)}
th:first-child{text-align:left}
small{display:block;font-size:12px;color:var(--muted)}
</style>
