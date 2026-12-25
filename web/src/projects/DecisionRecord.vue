<script setup lang="ts">
import MathLabel from '../components/MathLabel.vue'
import {computed} from 'vue'
import {ArrowRightOutlined,BranchesOutlined,SafetyCertificateOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import Article from '../components/Article.vue'
import {chosenStep,decisionText,verdictCode,verdictText,type HubDecision} from './hub'
import {change,measured} from './studyResults'
const props=defineProps<{decision:HubDecision,unit:string,compact?:boolean}>()
defineEmits<{open:[id:string]}>()
const auditRows=computed(()=>{
 const d=props.decision
 const primary=d.audit&&(d.audit.scope||d.audit.baseline!=null)?[{...d.audit,reference:t('原始基线','Baseline','Référence')}]:[]
 return [...primary,...d.controls??[]]
})
const number=(v?:number)=>Number.isFinite(v)?measured(v!,props.unit):'—'
const delta=(v?:number)=>Number.isFinite(v)?change(v!,props.unit):'—'
const label=(value?:boolean|null)=>value==null?'—':value?t('通过','Pass','Oui'):t('未通过','Fail','Non')
</script>

<template>
 <div class="decision-record" :class="{compact}">
  <button class="summary" type="button" v-if="compact" @click="$emit('open',decision.id)">
   <b><BranchesOutlined/> {{decision.trial}} → {{decision.id}}</b>
   <span>{{verdictText(decision)}}</span>
   <strong>{{chosenStep(decision)}} <ArrowRightOutlined/></strong>
  </button>
  <template v-else>
   <div class="verdict">
    <header>
     <SafetyCertificateOutlined/>
     <b>{{verdictText(decision)}}</b>
     <code>{{verdictCode(decision)}}</code>
    </header>
    <p v-if="decision.auxiliary">{{t('辅助方案单独计量，不能确证主假设。','Auxiliary comparisons do not establish the main hypothesis.','Les comparaisons auxiliaires ne valident pas l’hypothèse principale.')}}</p>
    <Article v-if="decision.reason" :content="decision.reason"/>
    <span v-if="decision.audit?.prediction_match!=null" class="gate">{{decision.audit.prediction_match?t('符合事前预测方向','Predicted direction observed','Sens prédit observé'):t('与事前预测方向不符','Predicted direction missed','Sens prédit non observé')}}</span>
    <span v-if="decision.level!=='A'&&decision.audit?.scope!=='target'" class="gate">{{decision.gate?t('满足干预设计条件','Eligible for intervention design','Conception d’une intervention permise'):t('未满足干预设计条件','Not eligible for intervention design','Conditions d’intervention non remplies')}}</span>
   </div>
   <section v-if="auditRows.length">
    <h3>{{decision.audit?.scope==='target'?t('目标集配对测量','Target split pairs','Paires du jeu cible'):t('训练侧配对测量','Training pairs','Paires d’entraînement')}} · {{decision.trial}} <span v-if="decision.audit?.n!=null" class="note">n = {{decision.audit.n}}</span></h3>
    <p v-if="decision.controls?.length" class="comparison-note">{{t('其余候选使用相同训练分组复算，未作独立确认。','Other candidates were compared on the same fit groups. Confirmation requires independent data.','Comparaisons sur les mêmes groupes d’entraînement. La confirmation exige des données indépendantes.')}}</p>
    <table>
     <thead><tr>
      <th>{{t('对照','Reference','Référence')}}</th>
      <th>{{t('对照值','Control','Témoin')}}</th>
      <th>{{t('候选值','Candidate','Candidat')}}</th>
      <th>{{t('改善量','Gain','Gain')}}</th>
     </tr></thead>
     <tbody v-for="(r,i) in auditRows" :key="i">
      <tr><th>{{r.reference}}</th><td>{{number(r.baseline)}}</td><td>{{number(r.candidate)}}</td><td>{{delta(r.gain)}}</td></tr>
      <tr><td colspan="4"><div class="checks">
       <span v-if="r.validity">{{t('配对判定','Pair verdict','Décision appariée')}} · {{r.validity}}</span>
       <span v-if="r.interval?.length===2">{{t('区间','Interval','Intervalle')}} [{{delta(r.interval[0])}}, {{delta(r.interval[1])}}]</span>
       <span v-if="r.wins!=null&&r.losses!=null">{{t('改善 / 退化','Better / worse','Mieux / moins bien')}} · {{r.wins}} / {{r.losses}}</span>
       <span v-if="r.n_groups!=null&&r.n_groups!==r.n">{{t('分组','Groups','Groupes')}} · {{r.n_groups}}</span>
       <span v-if="r.guard_ok!=null">{{t('保护指标','Guard','Garde-fou')}} · {{label(r.guard_ok)}}</span>
       <span v-if="r.validity==='V'&&r.direction&&r.stable!=null">{{t('稳定性','Stability','Stabilité')}} · {{label(r.stable)}}</span>
       <span v-if="r.validity==='X'||(i&&r.validity==='U')"><MathLabel :text="r.reason"/></span>
       <span v-if="r.fold_gains?.length">{{t('各折改善','Fold gains','Gains par pli')}} · {{r.fold_gains.map(delta).join(' / ')}}</span>
      </div></td></tr>
     </tbody>
    </table>
   </section>
   <section class="step">
    <h3><BranchesOutlined/> {{t('研究分支','Research branch','Branche')}} · {{decision.hypothesis}}</h3>
    <div class="choices">
     <div class="choice"><span>{{t('审计建议','Recommendation','Recommandation')}}</span><b>{{decisionText(decision.action)}}</b></div>
     <div class="choice" v-if="decision.choice"><span>{{t('实际决策','Decision taken','Décision prise')}}</span><b>{{chosenStep(decision)}}</b></div>
    </div>
    <Article v-if="decision.rationale" :content="decision.rationale"/>
    <details v-if="decision.allowed?.length">
     <summary>{{t('当时可选操作','Available choices at the time','Choix alors possibles')}}</summary>
     <p>{{decision.allowed.map(decisionText).join(' · ')}}</p>
    </details>
   </section>
  </template>
 </div>
</template>

<style scoped>
.decision-record{display:grid;grid-template-columns:minmax(0,1fr);gap:19px;color:var(--text);font-size:14px;overflow-wrap:anywhere}
.summary,.verdict header,.checks{display:flex;align-items:center;gap:8px 14px;flex-wrap:wrap}
.summary,.verdict{width:100%;border-radius:9px;background:#f1f6ff}
.summary{padding:10px 13px;color:var(--text);font-size:13px;text-align:left;border:1px solid transparent;line-height:1.55}
.summary:hover,.summary:focus-visible{border-color:#aac9fa}
.summary b,.summary strong,.verdict .anticon,.step .anticon{color:var(--tint)}
.summary b{min-width:6.3em;font-weight:600;font-variant-numeric:tabular-nums}
.summary strong{font-weight:550;margin-left:auto}
.verdict{padding:14px 16px;line-height:1.65;background:color-mix(in srgb,var(--soft) 72%,white)}
.verdict header{margin-bottom:9px;font-size:15px;color:var(--ink);gap:8px}
.verdict code{margin-left:auto;font:600 13px/1.5 Consolas,monospace;color:var(--tint);border-radius:5px;padding:2px 7px;background:#ffffffd9}
.verdict p{margin-bottom:6px}
.gate{display:inline-block;margin:9px 12px 0 0;font-size:13px;font-weight:500;color:#435b7f}
.gate::before{content:"";display:inline-block;background:#6a88ba;border-radius:100%;width:5px;height:5px;margin:0 6px 2px 0}
.comparison-note{font-size:13px;line-height:1.6;margin-bottom:10px;color:var(--muted)}
table{width:100%;font-variant-numeric:tabular-nums;font-size:13px;line-height:1.55;border-collapse:collapse}
td,th{padding:9px 10px;text-align:right}
th{font-weight:550}
th:first-child,td[colspan]{text-align:left}
thead{background:var(--canvas);color:var(--muted)}
tbody{border-bottom:1px solid var(--line)}
tbody tr:first-child td:last-child{font-weight:600;color:var(--ink)}
tbody tr:first-child td:nth-child(2){color:var(--muted)}
.checks{color:var(--muted);font-size:12px;gap:3px 16px}
.checks span{min-width:0}
.checks span:first-child{color:var(--text);font-weight:550}
td[colspan]{padding-top:0;padding-bottom:12px}
.decision-record h3{font-size:14px;margin-bottom:10px;display:flex;align-items:center;gap:7px}
.decision-record h3 .note{margin-left:auto;font-variant-numeric:tabular-nums;color:var(--muted);font-weight:400}
.choices{display:flex;gap:20px;margin-bottom:10px;background:var(--canvas);padding:10px 13px;border-radius:7px}
.choice{display:grid;align-content:start;gap:4px;flex:1;min-width:0;font-size:13px}
.choice+.choice{border-left:1px solid var(--line);padding-left:18px}
.choice+.choice b{color:var(--tint)}
.choice span{color:var(--muted)}
.choice b{color:var(--ink);font-weight:600}
details{margin-top:12px;font-size:13px}
summary{cursor:pointer;color:var(--tint)}
details p{margin-top:7px;line-height:1.6}
</style>
