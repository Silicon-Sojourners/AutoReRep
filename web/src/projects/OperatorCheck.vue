<script setup lang="ts">
import {computed,ref} from 'vue'
import {Segmented} from 'ant-design-vue'
import {t} from '../i18n'
import {decimal,signed} from '../lab/model'
import Article from '../components/Article.vue'
import {diagnosticWarning,type OperatorTrial} from './benchmark'

const props=defineProps<{operator:OperatorTrial,classes?:string[],trialId:string,parent:string}>()
defineEmits<{knowledge:[id:string]}>()
const effect=computed(()=>props.operator.effect)
const band=computed(()=>props.operator.prediction.shift_band)
const offScale=computed(()=>{
 const v=effect.value.displacement_ratio
 return band.value && v!=null && (v<band.value[0]||v>band.value[1])
})
const priorIds=computed(()=>Object.keys(effect.value.comparisons??{}).sort((a,b)=>Number(b.slice(1))-Number(a.slice(1))))
const prior=ref(priorIds.value.includes(props.parent)?props.parent:priorIds.value[0])
const overlap=computed(()=>effect.value.comparisons?.[prior.value])
const name=(id:number)=>props.classes?.[id]??'#'+id
const points=(v:number|null)=>v==null?'—':signed(Number((100*v).toPrecision(4)))
const targets=computed(()=>{
 const {prediction:p,checks:c,effect:{actual:a},specificity}=props.operator
 return [
  [t('纠正','Corrections','Corrections'),'≥ '+p.min_fixes,a.improved,c.fixes],
  [t('新增错误','New errors','Nouvelles erreurs'),'≤ '+p.max_harms,a.harmed,c.harms],
  [t('相对打乱增益','Gain over shuffle','Gain sur le mélange'),'≥ '+points(p.min_specificity),points(specificity),c.specificity]
 ] as const
})
const arms=computed(()=>[
 {label:t('原方向','Forward','Sens initial'),arm:effect.value.actual},
 {label:t('反方向','Reverse','Sens inverse'),arm:effect.value.reverse},
 {label:t('等长打乱通道','Shuffled channels, same norm','Canaux mélangés à norme égale'),arm:effect.value.null}
])
const scale=computed(()=>Math.max(...arms.value.map(({arm})=>Math.abs(arm.delta??0)))||1)
const local=computed(()=>[
 {label:t('局部外推','Local extrapolation','Extrapolation locale'),arm:effect.value.predicted},
 {label:t('相同行实测','Same rows, measured','Mesure sur les mêmes lignes'),arm:effect.value.observed}
])
</script>

<template>
 <section class="operator-check">
  <header><b>{{t('算子预测与反证','Operator predictions and controls','Prédictions et contrôles de l’opérateur')}}</b><code>{{operator.site}}</code></header>
  <div class="pair">
   <table>
    <thead><tr>
     <th scope="col">{{t('指标','Metric','Indicateur')}}</th>
     <th scope="col">{{t('事前预测','Predicted','Prévu')}}</th>
     <th scope="col">{{t('实测','Measured','Mesuré')}}</th>
     <th scope="col">{{t('核对','Check','Bilan')}}</th>
    </tr></thead>
    <tbody><tr v-for="[label,threshold,value,met] in targets" :key="label">
     <th scope="row">{{label}}</th><td>{{threshold}}</td><td><b>{{value}}</b></td>
     <td :class="{met,missed:!met}">{{met?t('达标','Met','Atteint'):t('未达标','Missed','Non atteint')}}</td>
    </tr></tbody>
   </table>
   <div>
    <b>{{t('相对原模型的准确率增益','Accuracy gain over baseline','Gain d’exactitude sur la référence')}}</b> · n = {{effect.n}}
    <div class="contrast" v-for="{arm,label} in arms" :key="label">
     <span>{{label}}</span>
     <div class="track" aria-hidden="true">
      <i v-if="arm.delta!=null" :style="{left:50+Math.min(arm.delta,0)*50/scale+'%',width:Math.abs(arm.delta)*50/scale+'%'}"/>
     </div>
     <b>{{points(arm.delta)}}</b>
    </div>
   </div>
  </div>
  <p>{{t('增益以百分点计。反向与通道打乱对照用于检验位移方向的作用，单次对照不能确认机制。','Gains in percentage points. Reversal and channel shuffling probe direction. A single control cannot establish the mechanism.','Gains en points. L’inversion et le mélange des canaux testent la direction. Un seul contrôle ne suffit pas pour établir le mécanisme.')}}</p>
  <p v-if="band" class="shift-check">
   <b>{{t('请求位移比中位数','Median requested shift ratio','Rapport médian du déplacement demandé')}}</b>
   · {{t('预期','Expected','Prévu')}} [{{decimal(band[0])}}, {{decimal(band[1])}}] · {{t('实测','Measured','Mesuré')}} {{decimal(effect.displacement_ratio)}}
   <b v-if="offScale">　{{t('超出预期，先检查算子实现','Outside forecast, check the implementation','Hors prévision, vérifier le code')}}</b>
  </p>
  <details class="comparison" v-if="overlap">
   <summary>
    {{prior}} → {{trialId}} · {{t('逐样本对比','Paired examples','Exemples appariés')}} ·
    <template v-if="overlap.retained_harms+overlap.recovered_harms">
     {{t('重复误伤','Repeated harms','Erreurs répétées')}} {{overlap.retained_harms}} / {{overlap.retained_harms+overlap.recovered_harms}}
    </template>
    <template v-else>{{t('此前方案无误伤','No prior harms','Aucune erreur induite auparavant')}}</template>
   </summary>
   <div class="compare-from" v-if="priorIds.length>1">
    <span>{{t('与哪项比较','Compare with','Comparer avec')}}</span>
    <Segmented v-model:value="prior" size="small" :options="priorIds"/>
   </div>
   <p>{{t('在相同训练折中逐个核对。原模型答错后被改对算纠正，原本答对后被改错算误伤。','Matched on the same training folds. A correction fixes a baseline error. A harm breaks a correct baseline decision.','Comparaison par exemple sur les mêmes plis. Une correction répare une erreur initiale. Une erreur induite remplace une décision initialement correcte.')}}</p>
   <p v-if="overlap.same_code!=null">
    <b>{{overlap.same_code?t('源码相同','Identical source','Code identique'):t('源码不同','Different source','Code différent')}}</b>
    · {{t('概率变化','Probability changes','Probabilités modifiées')}} {{overlap.changed_probabilities}} / {{effect.n}}
    · {{t('最大概率差','Largest probability difference','Écart maximal')}} {{decimal(overlap.max_probability_difference)}}
    · {{t('类别变化','Decision changes','Décisions modifiées')}} {{overlap.changed_decisions}} / {{effect.n}}
   </p>
   <div class="overlap-grid">
    <div>{{t('保留纠正','Fixes kept','Corrections conservées')}} <b>{{overlap.retained_fixes}}</b></div>
    <div>{{t('失去纠正','Fixes lost','Corrections perdues')}} <b>{{overlap.lost_fixes}}</b></div>
    <div>{{t('新增纠正','New fixes','Nouvelles corrections')}} <b>{{overlap.new_fixes}}</b></div>
    <div>{{t('重复误伤','Repeated harms','Erreurs répétées')}} <b>{{overlap.retained_harms}}</b></div>
    <div>{{t('挽回误伤','Harms reversed','Erreurs réparées')}} <b>{{overlap.recovered_harms}}</b></div>
    <div>{{t('新增误伤','New harms','Erreurs induites en plus')}} <b>{{overlap.new_harms}}</b></div>
   </div>
  </details>
  <details class="derivation">
   <summary>{{t('数学推导与研究单元','Derivation and research units','Dérivation et unités de recherche')}} · {{Object.keys(operator.unit_links).length}}</summary>
   <Article :content="operator.equation"/>
   <b>{{t('成立条件','Assumptions','Hypothèses')}}</b><Article :content="operator.assumptions"/>
   <b>{{t('预期作用','Expected effect','Effet attendu')}}</b><Article :content="operator.expectation"/>
   <div v-for="(mapping,key) in operator.unit_links" :key="key">
    <template v-for="(id,i) in key.split('/')" :key="id"><span v-if="i"> / </span><button type="button" class="text-link" @click="$emit('knowledge',id)">{{id}}</button></template>
    <Article :content="mapping"/>
   </div>
  </details>
  <details class="boundary">
   <summary>{{t('局部外推与决策边界','Local extrapolation and decision boundaries','Extrapolation locale et frontières de décision')}} · {{effect.resolved}} / {{effect.n}}</summary>
   <p>{{t('在可计算的样本上，用正反小步的中心化对数概率差分预测完整位移的效果。','On eligible examples, a central difference in centered log probabilities predicts the full step.','Sur les exemples exploitables, la différence centrée des log-probabilités centrées prédit le pas complet.')}} ε = {{decimal(effect.epsilon)}}</p>
   <table v-if="effect.resolved">
    <thead><tr>
     <th scope="col">n = {{effect.resolved}}</th>
     <th scope="col">{{t('改判','Changes','Changements')}}</th>
     <th scope="col">{{t('纠正','Corrections','Corrections')}}</th>
     <th scope="col">{{t('新增错误','New errors','Nouvelles erreurs')}}</th>
    </tr></thead>
    <tbody><tr v-for="{arm,label} in local" :key="label">
     <th scope="row">{{label}}</th><td>{{arm.changed}}</td><td>{{arm.improved}}</td><td>{{arm.harmed}}</td>
    </tr></tbody>
   </table>
   <p v-if="effect.resolved">{{t('外推与实测均改判且新类别相同','Changes to the same class in both','Changements vers la même classe dans les deux cas')}} <b>{{effect.matched_changes}}</b></p>
   <p>{{t('样本中位数','Sample medians','Médianes des exemples')}}</p>
   <dl>
    <div><dt>{{t('请求位移与表征的范数比','Requested shift / feature norm','Rapport des normes du déplacement demandé et de la représentation')}}</dt><dd>{{decimal(effect.displacement_ratio)}}</dd></div>
    <div><dt>{{t('中心化分数相对位移 · 外推 → 实测','Relative centered score shift · predicted → observed','Déplacement relatif des scores centrés · prévu → mesuré')}}</dt><dd>{{decimal(effect.predicted_score_ratio)}} → {{decimal(effect.score_ratio)}}</dd></div>
    <div><dt>{{t('方向余弦','Direction cosine','Cosinus des directions')}} · n = {{effect.direction_n}}</dt><dd>{{decimal(effect.cosine)}}</dd></div>
    <div><dt>{{t('外推相对误差','Relative extrapolation error','Erreur relative d’extrapolation')}}</dt><dd>{{decimal(effect.relative_error)}}</dd></div>
    <div><dt>{{t('预测改判样本的首次越界步长','First crossing step for predicted switches','Premier seuil des changements prévus')}}</dt><dd>{{decimal(effect.first_crossing)}}</dd></div>
    <div><dt>{{t('新增错误 · 原间隔 / 实际推力','New errors · gap / actual push','Nouvelles erreurs · écart / poussée réelle')}}</dt><dd>{{decimal(effect.harm_gap)}} / {{decimal(effect.harm_push)}}</dd></div>
   </dl>
   <template v-if="effect.examples.length">
    <p>{{t('改判示例。新类别相对原类别的推力达到原间隔时，预测可能越过边界。单位为对数概率。','Example switches. When the new class gains at least the initial gap, a boundary crossing is possible. Values in log probability units.','Exemples de changements. Le franchissement devient possible si la nouvelle classe gagne au moins l’écart initial. Valeurs en log-probabilité.')}}</p>
    <table>
     <thead><tr>
      <th scope="col">{{t('原预测 → 外推 → 实测','Original → predicted → observed','Avant → prévu → mesuré')}}</th>
      <th scope="col">{{t('真实类别','Truth','Classe réelle')}}</th>
      <th scope="col">{{t('原间隔','Gap','Écart')}}</th>
      <th scope="col">{{t('外推推力','Predicted push','Poussée prévue')}}</th>
      <th scope="col">{{t('实际推力','Actual push','Poussée mesurée')}}</th>
     </tr></thead>
     <tbody><tr v-for="(row,i) in effect.examples" :key="i">
      <th scope="row">{{name(row.from)}} → {{name(row.predicted)}} → {{name(row.to)}}</th><td>{{name(row.truth)}}</td>
      <td>{{decimal(row.gap)}}</td><td>{{decimal(row.predicted_push)}}</td><td>{{decimal(row.push)}}</td>
     </tr></tbody>
    </table>
   </template>
  </details>
  <details v-if="effect.resolved&&effect.dose_path?.length" class="forecast">
   <summary>{{t('调整强度后的预期影响','Predicted effects at other step sizes','Effets prévus selon l’amplitude')}}</summary>
   <p>{{t('按位移倍数线性外推，仅供提出下一项实验。表中数值均为预测。','Linear extrapolation by step size, for planning the next experiment. All values are predictions.','Extrapolation linéaire selon l’amplitude pour préparer le prochain essai. Toutes les valeurs sont prédites.')}}</p>
   <table>
    <thead><tr>
     <th scope="col">{{t('位移倍数','Step size','Amplitude')}}</th>
     <th scope="col">{{t('纠正','Corrections','Corrections')}}</th>
     <th scope="col">{{t('新增错误','New errors','Nouvelles erreurs')}}</th>
     <th scope="col">{{t('增益（百分点）','Gain (pp)','Gain (points)')}}</th>
    </tr></thead>
    <tbody><tr v-for="row in effect.dose_path" :key="row.dose">
     <th scope="row">{{row.dose}}×</th><td>{{row.improved}}</td><td>{{row.harmed}}</td><td>{{points(row.delta)}}</td>
    </tr></tbody>
   </table>
   <template v-if="effect.predicted_by_class?.length">
    <p>{{t('原定强度下预期出现纠正或新增错误的类别','Classes with predicted corrections or new errors at the planned step','Classes avec corrections ou erreurs prévues à l’amplitude initiale')}}</p>
    <dl>
     <div v-for="row in effect.predicted_by_class" :key="row.label">
      <dt>{{name(row.label)}} · n = {{row.n}}</dt>
      <dd>{{t('纠正','Corrected','Corrigés')}} {{row.improved}} · {{t('新增错误','New errors','Nouvelles erreurs')}} {{row.harmed}}</dd>
     </div>
    </dl>
   </template>
  </details>
  <p v-for="w in effect.warnings" :key="w" class="missed">{{diagnosticWarning(w)}}</p>
 </section>
</template>

<style scoped>
.operator-check{padding:12px 14px;border:1px solid var(--line);border-radius:8px;margin:10px 0;font-variant-numeric:tabular-nums}
header{display:flex;flex-wrap:wrap;gap:4px 12px;align-items:baseline}
header b{font-size:14px;color:var(--ink)}
code{color:var(--tint);font:12px Consolas,monospace}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:14px 26px;align-items:center;margin:8px 0}
table{border-collapse:collapse;width:100%}
th,td{padding:5px 4px;text-align:right;font-size:13px}
th{font-weight:500}
th:first-child{text-align:left;padding-left:0}
tr>:last-child{padding-right:0}
thead{color:var(--muted)}
tbody tr{border-top:1px solid var(--line)}
.met{color:#116966}.missed{color:#5e4c99}
.contrast{display:grid;grid-template-columns:32% 1fr 60px;align-items:center;gap:8px;margin-top:6px}
.contrast b{text-align:right;font-weight:550}
.track{height:8px;background:var(--canvas);position:relative}
.track:after{position:absolute;content:"";left:50%;top:-4px;height:16px;width:1px;background:#9aaac0}
.track i{position:absolute;height:100%;border-radius:2px;background:#909fbd}
.contrast:first-of-type .track i{background:var(--accent)}
p,dt{color:var(--muted);margin:7px 0}
details{border:0;margin:5px 0 0;padding:0}
summary{color:var(--accent)}
.compare-from{display:flex;align-items:center;gap:10px;margin-top:8px;overflow:auto}
.compare-from>*{flex-shrink:0}
.overlap-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1px;background:var(--line);margin-bottom:9px}
.overlap-grid>div{display:flex;gap:6px;align-items:baseline;justify-content:space-between;background:var(--canvas);padding:6px 8px}
.overlap-grid b{font-size:14px;color:#116966}
.overlap-grid>div:nth-child(2) b,.overlap-grid>div:nth-child(4) b,.overlap-grid>div:nth-child(6) b{color:#5e4c99}
.derivation .kb-article{margin:6px 0 10px}
.derivation>div{border-top:1px solid var(--line);padding-top:7px}
dl{display:grid;gap:4px 18px;grid-template-columns:repeat(2,minmax(0,1fr))}
dt{margin:0}
dd,p b{color:var(--ink);font-size:14px;font-weight:550}
</style>
