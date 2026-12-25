<script setup lang="ts">
import MathLabel from '../components/MathLabel.vue'
import {computed} from 'vue'
import {ArrowRightOutlined,FunctionOutlined,SwapOutlined,ToolOutlined} from '@ant-design/icons-vue'
import Article from '../components/Article.vue'
import {t} from '../i18n'
import {decimal} from '../lab/model'
import {fitChange,fitGain} from './benchmark'
import {checkLabel,type MathReviewView} from './mathReview'

const props=defineProps<{review:MathReviewView,trial?:string}>()
defineEmits<{open:[id:string]}>()
const directions=computed(()=>({
 increase:t('增大势函数','Increase potential','Augmenter le potentiel'),decrease:t('减小势函数','Decrease potential','Réduire le potentiel'),
 control:t('对照','Control','Témoin'),custom:t('自定义','Custom','Personnalisée')
}))
const step=computed(()=>({
 constant:t('固定步长','Fixed step','Pas fixe'),adaptive:t('自适应步长','Adaptive step','Pas adaptatif'),
 none:t('无步长','No step','Sans pas')
}))
const gate=computed(()=>({
 fit:t('仅筛选拟合样本','Fit filter only','Filtre à l’ajustement'),query:t('仅筛选查询样本','Query filter only','Filtre à la requête'),
 both:t('拟合与查询均筛选','Fit and query filters','Filtres à l’ajustement et à la requête'),none:t('不筛选','No filter','Sans filtre')
}))
const parts=computed(()=>({
 potential:t('势函数','Potential','Potentiel'),step:t('步长表达式','Step expression','Expression du pas'),
 when:t('查询筛选条件','Query filter','Filtre de requête'),field:t('向量场','Vector field','Champ vectoriel')
}))
const statuses=computed(()=>({
 pending:t('待探索','Pending','À explorer'),tested:t('已探索','Explored','Explorée'),refuted:t('已反驳','Refuted','Réfutée')
}))
const laws=computed(()=>({
 constant:t('常量','Constant','Constante'),affine:t('仿射','Affine','Affine'),
 quadratic:t('至多二次','At most quadratic','Au plus quadratique'),
 max_affine:t('仿射函数最大值','Maximum of affine scores','Maximum de fonctions affines'),
 unknown:t('未识别','Unknown','Inconnue')
}))
const firstConflict=computed(()=>props.review.checks.find(r=>r.correction)?.id??props.review.checks.find(r=>r.mismatches||r.coverage?.failures||r.errors?.length||r.status==='rejected')?.id)
const verdict=(text:string)=>text==='No inference about the intended dose is valid from this execution.'
 ?t('本次执行无法说明预定干预强度的效果。',text,'Cette exécution ne permet pas de conclure sur l’effet de la dose prévue.')
 :text
const gains=(xs?:number[])=>xs?.length?xs.map(fitChange).join(' / '):'—'
const isTrace=(text:string)=>text.length>460||text.includes('Traceback (most recent call last)')||text.split('\n').length>5
</script>
<template>
 <section class="math-review" :class="{compact:trial}">
  <header>
   <h3><FunctionOutlined/> {{t('推导与反证','Derivation checks','Vérification des dérivations')}}</h3>
   <span v-if="!trial&&review.checks.length">{{t('核对','Checks','Contrôles')}} {{review.checks.length}}</span>
   <span v-if="!trial&&review.leads.length">{{t('方向线索','Direction leads','Pistes')}} {{review.leads.length}}</span>
  </header>
  <p class="note">{{t('局部核对只检验推导与实现是否一致。反事实增益用于选择方向，泛化效果见独立测试。','Local checks compare the derivation with the code. Counterfactual gains guide exploration. Independent tests assess generalization.','Les contrôles locaux comparent la dérivation au code. Les gains contrefactuels guident l’exploration. Le test indépendant évalue la généralisation.')}}</p>
  <div v-for="check in review.checks" :key="check.id" class="check" :data-check="check.id">
   <details :open="!!trial||firstConflict===check.id">
    <summary>
     <b>{{check.id}}</b>
     <strong :class="{flag:check.status==='rejected'}">{{check.status==='passed'&&check.coverage?.checked===0?t('数值核对通过','Numerical check passed','Contrôle numérique réussi'):checkLabel(check.status)}}</strong>
     <span>{{t('位移不符 / 核对','Shift mismatches / checks','Écarts de déplacement / contrôles')}} <b>{{check.mismatches}} / {{check.checked}}</b></span>
     <span v-if="check.coverage">{{t('解析核对 / 活跃','Analytic checks / active','Contrôles analytiques / actifs')}} <b>{{check.coverage.checked}} / {{check.active}}</b></span>
     <span v-else>{{t('活跃','Active','Actifs')}} <b>{{check.active}}</b></span>
     <span>{{t('方向相反','Opposite','Inversés')}} <b>{{check.reversed}}</b></span>
     <span v-if="check.correction" class="correction">
      <strong>{{t('解读更正','Corrected interpretation','Interprétation corrigée')}}</strong>
      {{verdict(check.correction.verdict)}}
      <span v-if="check.correction.checked!==check.checked||check.correction.mismatches!==check.mismatches">{{t('位移不符','Shift mismatches','Écarts de déplacement')}} {{check.correction.mismatches}} / {{check.correction.checked}}</span>
     </span>
    </summary>
    <details v-if="check.correction?.reading?.trim()" class="rationale">
     <summary>{{t('模型更正说明','Model explanation','Explication du modèle')}}</summary>
     <Article :content="check.correction.reading"/>
    </details>
    <div v-if="check.coverage" class="coverage">
     <header>
      <b>{{t('干预位置','Intervention site','Site d’intervention')}} <code v-if="check.site">{{check.site}}</code></b>
      <template v-if="check.coverage.checked">
       <span>{{check.coverage.kinds.map(k=>laws[k]).join(' · ')}}</span>
       <span>{{t('超出容差','Outside tolerance','Hors tolérance')}} <b :class="{flag:check.coverage.failures}">{{check.coverage.failures}} / {{check.coverage.checked}}</b></span>
       <span v-if="check.coverage.kinds.includes('quadratic')">{{t('整步前达峰','Peaks before full step','Pics avant le pas entier')}} <b>{{check.coverage.peaks}}</b></span>
      </template>
      <strong v-else>{{t('无解析覆盖','No analytic coverage','Aucune couverture analytique')}}</strong>
     </header>
     <p v-if="check.coverage.checked">{{t('固定拟合状态，沿实测位移核对有符号势函数。行数按种子及拟合内、折外分别累计。势函数达峰不代表准确率最高。','Checks evaluate the signed potential along the measured displacement at a fixed fitted state. Counts include in-sample and out-of-fold rows for each seed. A peak in the potential need not maximize accuracy.','À état ajusté fixe, le contrôle suit le potentiel signé le long du déplacement mesuré. Les lignes sont cumulées par graine et évaluation. Un pic du potentiel ne garantit pas la meilleure précision.')}}</p>
     <p v-if="!check.coverage.checked||check.coverage.checked<check.active" class="flag">{{t('未覆盖的位移只能参考数值核对，不能据此认定解析关系成立。','Uncovered displacements have numerical checks only. No analytic relation is established for them.','Les déplacements non couverts ne disposent que de contrôles numériques. Aucune relation analytique n’est établie pour eux.')}}</p>
    </div>
    <div class="spec">
     <b>{{directions[check.direction]}}</b>
     <span>{{step[check.step_rule]}} <code v-if="check.equations?.step">{{check.equations.step}}</code></span>
     <span>{{gate[check.gate_scope]}}</span>
     <span v-if="check.parent">{{t('修订自','Revises','Révision de')}} {{check.parent}}</span>
     <span v-if="check.projection">{{t('实测位移沿声明方向的投影比','Measured / declared shift along reference','Rapport projeté du déplacement mesuré au déplacement déclaré')}} <b>{{check.projection}}</b></span>
    </div>
    <div class="observations">
     <details v-if="check.equations?.groups.length">
      <summary>{{t('登记公式','Registered equations','Équations déclarées')}}</summary>
      <div class="equations">
       <div v-for="group in check.equations.groups" :key="group.key">
        <b>{{parts[group.key]}}</b>
        <pre><code v-for="(line,i) in group.lines" :key="i">{{line}}</code></pre>
       </div>
      </div>
     </details>
     <details v-else-if="!check.equations&&check.potential&&!check.potential.trimStart().startsWith('[')">
      <summary>{{parts.potential}}</summary>
      <Article :content="check.potential" formula/>
     </details>
     <template v-for="[label,items] in [
      [t('偏差与反例','Discrepancies and counterexamples','Écarts et contre-exemples'),check.errors],
      [t('适用限制','Limitations','Limites'),check.warnings],
      [t('观测依据','Observations','Observations'),check.facts]
     ] as const" :key="label">
      <details v-if="items?.length">
       <summary>{{label}} · {{items.length}}</summary>
       <div class="notes">
        <template v-for="(text,i) in items" :key="i">
         <details v-if="isTrace(text)" class="trace">
          <summary class="clip">{{text.trim().split('\n').at(-1)}}</summary>
          <pre>{{text}}</pre>
         </details>
         <Article v-else :content="text"/>
        </template>
       </div>
      </details>
     </template>
    </div>
   </details>
   <button type="button" v-if="!trial&&check.linked" class="text-link" @click="$emit('open',check.id)">{{check.id}} · Evidence Hub <ArrowRightOutlined/></button>
  </div>
  <div v-if="review.leads.length" class="leads">
   <header>
    <b><SwapOutlined/> {{t('方向探索','Direction exploration','Exploration des directions')}}</b>
    <span>{{t('准确率增益 · 百分点','Accuracy gain · pp','Gain de précision · points')}}</span>
   </header>
   <article v-for="lead in review.leads" :key="lead.id" :data-lead="lead.id">
    <header>
     <strong>{{lead.id}} · {{lead.dose<0?t('反向倍率','Reverse multiplier','Facteur inverse'):t('位移倍率','Displacement multiplier','Facteur de déplacement')}} {{lead.dose}}</strong>
     <span class="tag" :class="{flag:lead.status==='refuted'}">{{statuses[lead.status]}}</span>
     <span v-if="lead.site">{{lead.site}}</span>
     <span v-if="lead.minCosine!=null">{{t('概率变化最小余弦','Min. cosine of probability changes','Cosinus min. des variations de probabilité')}} <b>{{decimal(lead.minCosine)}}</b></span>
     <span v-if="lead.responseRange" :title="t('修订实测与原线索的概率变化向量范数之比','Norm of measured probability change divided by the norm for the original lead','Norme de la variation mesurée des probabilités divisée par celle de la piste initiale')">{{t('响应幅度比','Response norm ratio','Rapport des normes de réponse')}} <b>{{lead.responseRange.map(decimal).join(' – ')}}</b></span>
     <span>{{t('来源','Source','Source')}}
      <button v-if="lead.origin&&trial!==lead.source" type="button" class="text-link" @click="$emit('open',lead.source)">{{lead.source}} <ArrowRightOutlined/></button>
      <b v-else>{{lead.source}}</b>
     </span>
    </header>
    <div class="gains">
     <div class="labels">
      <span>{{t('记录','Record','Relevé')}}</span>
      <span>{{t('拟合内','In-sample','En ajustement')}}</span>
      <span>{{t('折外','Out-of-fold','Hors pli')}}</span>
     </div>
     <div>
      <span>{{t('反事实 · 逐种子','Counterfactual · by seed','Contrefactuel · par graine')}}</span>
      <b>{{gains(lead.full)}}</b><b>{{gains(lead.folds)}}</b>
     </div>
     <div v-if="lead.result" class="measured">
      <span>
       <button type="button" v-if="lead.result.id!==trial" class="text-link" @click="$emit('open',lead.result.id)">{{lead.result.id}} <ArrowRightOutlined/></button>
       <b v-else>{{lead.result.id}}</b>
       {{t('实测均值','Measured mean','Moyenne mesurée')}}
      </span>
      <b>{{lead.result.full_training?fitChange(lead.result.full_training.mean):'—'}}</b>
      <b>{{lead.result.seed_evidence?fitChange(lead.result.seed_evidence.mean):'—'}}</b>
     </div>
    </div>
    <p v-if="lead.result&&!lead.result.seed_evidence&&Number.isFinite(lead.result.stats?.delta)" class="note">{{t('首种子折外实测','Primary seed out-of-fold result','Mesure hors pli de la graine initiale')}} {{fitGain(lead.result.stats.delta)}}</p>
    <p v-if="lead.status!=='pending'&&!lead.result" class="note">{{lead.trial}} {{t('未关联本轮实测记录','No linked measurement in this run','Aucune mesure associée dans cette étude')}}</p>
    <Article v-if="lead.reason" class="reason" :content="lead.reason"/>
   </article>
  </div>
  <details v-if="review.repairs.length" class="repairs">
   <summary><ToolOutlined/> {{t('修订记录','Repair history','Historique des corrections')}} · {{review.repairs.length}}</summary>
   <p class="note">{{t('以下草稿未完成测量，按最新修订在前排列。','These drafts have no completed measurement. Latest revision first.','Ces brouillons ne comportent pas de mesure complète. Les plus récents figurent en premier.')}}</p>
   <div class="drafts">
    <details v-for="repair in [...review.repairs].reverse()" :key="repair.id" class="trace">
     <summary class="clip" :title="repair.title"><b>{{repair.id}}</b> · <MathLabel :text="repair.title"/></summary>
     <pre v-for="(text,i) in repair.errors" :key="i">{{text}}</pre>
    </details>
   </div>
  </details>
 </section>
</template>
<style scoped>
.math-review{font-size:13px;line-height:1.6;color:var(--text);min-width:0;font-variant-numeric:tabular-nums;overflow-wrap:anywhere;container-type:inline-size}
header,.spec{display:flex;flex-wrap:wrap;gap:4px 14px;align-items:baseline}
header span,.spec span,summary span,.labels,.reason{color:var(--muted)}
h3{font-size:15px;margin:0}
h3 .anticon,header .anticon,strong,.spec b,.observations b,summary::marker{color:var(--tint)}
.note{margin:6px 0 10px;font-size:13px}
.check{display:flex;align-items:baseline;gap:8px 18px;border-top:1px solid var(--line)}
.compact .check{display:block}
.check>button{flex:none}
details{padding:9px 0;margin:0;border:0;flex:1;min-width:0}
summary{color:var(--text);cursor:pointer}
summary>*{display:inline-block;margin-right:14px}
summary b,.gains b{color:var(--ink);font-weight:550}
.correction{display:block;margin:7px 0 0;padding:7px 12px;border-left:3px solid #8573bf;background:#f5f4fc;color:var(--ink);border-radius:0 6px 6px 0}
.correction strong{color:#58449b;margin-right:7px}
.rationale{padding:5px 0 0 12px}
.rationale summary{color:var(--tint)}
.rationale .kb-article{max-height:13em;overflow:auto;margin-top:6px}
.spec{padding:7px 12px;border-radius:6px;background:var(--canvas);margin:8px 0}
.coverage{margin-top:9px}
.coverage p{margin-top:4px;color:var(--muted)}
.coverage .flag{color:#6551a8}
.coverage code{font-weight:500;color:var(--tint);margin-left:5px}
.spec code{font:600 13px Consolas,monospace;color:var(--ink)}
.observations{display:flex;gap:4px 17px;flex-wrap:wrap}
.observations>details{padding:0;flex:0 1 auto}
.observations>details[open]{flex-basis:100%}
.observations>details>summary{color:var(--tint)}
.notes,.equations{overflow:auto;max-height:216px;margin-block:6px;padding:5px 12px;border-left:2px solid #c5d4f2}
.notes>:not(:first-child){margin-top:7px}
.equations pre{margin:4px 0 8px;white-space:pre-wrap;overflow-wrap:anywhere}
.equations code{font:13px/1.65 Consolas,monospace;display:block;color:var(--ink)}
.leads{margin:10px 0}
.leads>article{border:1px solid var(--line);border-radius:9px;padding:11px 14px;margin-top:8px}
.tag{font-size:12px;padding:1px 8px;background:var(--soft);border-radius:5px;color:var(--tint)}
.flag{color:#6551a8}
.gains{margin:8px 0 0}
.gains>div{display:grid;grid-template-columns:minmax(128px,.85fr) 1fr 1fr;gap:12px;text-align:right;align-items:baseline;padding:6px 10px}
.gains>div:first-child{font-size:12px;padding-block:2px;background:var(--canvas)}
.gains span:first-child{text-align:left}
.gains .measured{border-top:1px solid var(--line)}
.measured button{margin-right:5px}
.reason{margin-top:5px}
.repairs{border-top:1px solid var(--line)}
.repairs summary{color:var(--tint)}
.repairs .anticon{margin-right:3px}
.drafts{max-height:min(344px,44vh);overflow:auto;scrollbar-gutter:stable}
.trace{border-top:1px solid var(--line);padding:6px 0}
.trace summary{color:var(--text)}
.trace[open] summary{white-space:normal}
.trace pre{max-height:180px;overflow:auto;margin:7px 0 0;background:var(--canvas);border-radius:5px;padding:9px 12px;white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.65 Consolas,monospace}
@container(max-width:580px){
 .leads>article{padding:9px 11px}
 .gains>div{grid-template-columns:1.1fr 1fr 1fr;gap:8px;padding:5px}
 .check{flex-direction:column;gap:0}
 .check>button{margin-bottom:9px}
}
</style>
