<script setup lang="ts">
import {computed} from 'vue'
import {CodeOutlined,RetweetOutlined,ExperimentOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {findingsLabel} from './insights'
import type {Implementation,ImplementationCheck} from './benchmark'

const props=defineProps<{record:Implementation,trial:string}>()
const mismatches=computed(()=>props.record.checks.filter(r=>r.verdict==='contradicted'))
const flagged=computed(()=>mismatches.value.length||props.record.findings.length)
const replay=computed(()=>props.record.retest)
function rule(value:string){
 if(value==='active_scale')return t('非零位移的相对长度','Relative nonzero shift','Amplitude relative du déplacement')
 if(value==='activity_rule')return t('激活条件','Activation condition','Condition d’activation')
 return value
}
function equation(row:ImplementationCheck){
 const a=row.assertion
 if(a.length===2)return a[0]+' ≤ ‖d‖ / ‖h‖ ≤ '+a[1]
 return a.join(' ')+' ⇔ ‖d‖ > 0'
}
function label(state:ImplementationCheck['verdict']|'changed_or_dropped'){
 return {
  observed:t('本批未发现偏差','No mismatch in this batch','Aucun écart dans ce lot'),
  contradicted:t('发现偏差','Mismatch observed','Écart observé'),
  unobserved:t('无法判定','Not observable','Non observable'),
  changed_or_dropped:t('断言已改动或撤回','Assertion changed or withdrawn','Assertion modifiée ou retirée')
 }[state]
}
</script>
<template>
 <details class="implementation" :open="!!flagged||!!replay">
  <summary>
   <CodeOutlined/> {{t('推导与执行核对','Derivation and execution','Dérivation et exécution')}} · {{trial}}
   <span v-if="record.findings.length">{{t('代码疑点','Code findings','Indices statiques')}} {{record.findings.length}}</span>
   <span v-if="record.checks.length">{{t('与实测冲突的断言','Contradicted assertions','Assertions contredites')}} {{mismatches.length}} / {{record.checks.length}}</span>
   <span v-if="replay"><RetweetOutlined/> {{replay.parent}} → {{trial}}</span>
  </summary>
  <p>{{t('静态疑点用于定位代码。断言逐行对照训练折中的实测结果，未见偏差仍不能证明公式恒成立。','Static findings locate code to inspect. Assertions are checked on training-fold rows. Agreement here does not prove an identity.','Les indices statiques guident la lecture du code. La concordance sur les plis d’entraînement ne prouve pas une identité.')}}</p>
  <section v-for="finding in record.findings" :key="finding.kind+finding.step">
   <b>{{finding.step}} · {{findingsLabel(finding.kind)}}</b>
   <code>{{finding.expression}}</code>
   <p>{{finding.detail}}</p>
   <small v-if="finding.cards?.length">{{finding.cards.join(' · ')}}</small>
  </section>
  <section v-for="check in record.checks" :key="check.rule">
   <b><ExperimentOutlined/> {{rule(check.rule)}}</b>
   <span :class="{alert:check.verdict==='contradicted'}">{{label(check.verdict)}}</span>
   <code>{{equation(check)}}</code>
   <p>{{t('偏差行数','Mismatched rows','Lignes en écart')}} <b>{{check.violations}} / {{check.n}}</b>
    <span v-if="check.missing!=null">{{t('漏触发','Missed','Manquées')}} {{check.missing}}</span>
    <span v-if="check.extra!=null">{{t('额外触发','Extra','Supplémentaires')}} {{check.extra}}</span>
    <span v-if="check.undefined">{{t('未定义','Undefined','Indéfinies')}} {{check.undefined}}</span>
   </p>
   <details v-if="check.examples?.length">
    <summary>{{t('查看样本反例','Inspect counterexamples','Voir les contre-exemples')}}</summary>
    <code v-for="example in check.examples" :key="example.row">#{{example.row}} · {{example.value}} · {{example.active?t('发生位移','Shifted','Déplacé'):t('没有位移','No shift','Sans déplacement')}}</code>
   </details>
  </section>
  <section v-if="replay">
   <b><RetweetOutlined/> {{replay.parent}} → {{trial}} · {{t('修订复测','Revision retest','Nouvel essai')}}</b>
   <p v-if="replay.prior_patterns?.length">{{t('代码疑点类型','Flagged patterns','Motifs signalés')}} {{replay.prior_patterns.map(findingsLabel).join(' / ')}} → {{replay.remaining_patterns.map(findingsLabel).join(' / ')||t('本次未发现','None observed','Aucun relevé')}}</p>
   <div v-for="row in replay.checks" :key="row.rule" class="retest">
    <p>{{rule(row.rule)}} · {{label(row.verdict)}}</p>
    <p v-if="row.original_replay">{{t('沿用原断言复算','Original assertion replay','Recalcul avec l’assertion initiale')}} <b>{{row.original_replay.violations}} / {{row.original_replay.n}}</b> · {{label(row.original_replay.verdict)}}</p>
    <p v-else-if="row.verdict!=='changed_or_dropped'&&row.after!=null">{{t('偏差行数','Mismatched rows','Lignes en écart')}} <b>{{row.before}} → {{row.after}}</b></p>
   </div>
  </section>
  <p v-if="record.advice">{{record.advice}}</p>
 </details>
</template>
<style scoped>
.implementation{border:1px solid var(--line);border-radius:10px;padding:12px 15px;margin:13px 0;background:#f9fbfe;color:var(--text);font-size:13px;line-height:1.65;overflow-wrap:anywhere}
summary{color:var(--tint);font-weight:600}
span{margin-left:12px;font-size:12px;color:var(--muted);font-weight:400}
section{border-top:1px solid var(--line);margin-top:10px;padding-top:10px}
p{margin-top:6px;font-size:13px}
code{display:block;white-space:pre-wrap;overflow-wrap:anywhere;background:#ecf2fc;border-radius:6px;padding:7px 10px;color:#294972;margin:6px 0;font:13px/1.6 Consolas,monospace}
small,.alert{font-size:12px;color:#5c4b9a}
details details{margin:8px 0 0;padding:8px 0 0}
</style>
