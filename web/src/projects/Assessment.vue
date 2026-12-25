<script setup lang="ts">
import {computed} from 'vue'
import {BarChartOutlined,CheckCircleOutlined,ArrowRightOutlined,BranchesOutlined,BookOutlined} from '@ant-design/icons-vue'
import {Button,Empty,Select} from 'ant-design-vue'
import Article from '../components/Article.vue'
import ModelReview from './ModelReview.vue'
import SampleViewer from './SampleViewer.vue'
import GroupBreakdown from './GroupBreakdown.vue'
import {canInspect} from './samples'
import {t} from '../i18n'
import {decimal,measure,signed} from '../lab/model'
import {arm,assessmentLabel,closestControl,domain,gain,latestEvidence,primary,score,stage,statusText,type Study} from './model'
const props=defineProps<{study:Study,selection?:string,compact?:boolean}>()
const emit=defineEmits<{select:[id:string],pick:[id:string],knowledge:[id:string]}>()
const current=computed(()=>props.study.retired?undefined:props.study.evaluations.find(e=>e.id===props.selection)??latestEvidence(props.study.evaluations))
const options=computed(()=>props.study.evaluations.map(e=>({value:e.id,label:e.id+' · '+stage(e)+' · '+assessmentLabel(props.study,e)})))
const rows=computed(()=>{
  const result=current.value
  if(!result)return []
  return Object.entries(result.scores||{}).filter(([,v])=>Number.isFinite(v)).map(([key,value])=>({key,value}))
})
const compare=computed(()=>current.value?.comparisons?.filter(row=>[row.low,row.high,row.delta].every(Number.isFinite))??[])
const pos=computed(()=>domain(compare.value))
const closest=computed(()=>current.value&&closestControl(current.value))
const additional=computed(()=>{
 const e=current.value
 return [...new Set(Object.values(e?.by_arm??{}).flatMap(group=>Object.keys(group)))]
   .filter(key=>key!==e?.metric&&!Object.hasOwn(e?.guards||{},key))
})
const details=computed(()=>[
  [t('机制预测','Prediction','Prédiction'),current.value?.prediction],
  [t('竞争解释','Alternative explanation','Autre explication'),current.value?.alternative],
  [t('对照设计','Control design','Témoin'),current.value?.control],
  [t('独立参照','Reference','Référence'),current.value?.reference],
  [t('数学前提与反证','Assumptions and falsification','Hypothèses et réfutation'),current.value?.rationale],
  [t('机制观测与限制','Observations and limits','Observations et limites'),current.value?.prediction_test?.summary??(current.value?.mechanism?statusText(current.value.mechanism):'')],
].filter(([,text])=>!!text))
</script>
<template>
 <section class="panel assessment" :class="{compact}">
  <header class="row box-head">
   <h3><BarChartOutlined/>{{compact?t('最近评测','Latest evaluation','Dernière évaluation'):study.evidence?t('干预评测','Intervention assessments','Évaluations des interventions'):t('评测结果','Results','Résultats')}}</h3>
   <div class="grow"/>
   <button v-if="compact&&current" class="text-link" @click="emit('select',current.id)">{{t('查看详情','Details','Détails')}} <ArrowRightOutlined/></button>
   <Select v-if="current&&!compact" :value="current.id" :options="options" :aria-label="t('选择评测','Select evaluation','Choisir une évaluation')" @change="value=>emit('select',String(value))"/>
  </header>
  <div v-if="current" class="paper">
   <div class="row stage">
    <b>{{current.id}} · {{stage(current)}}</b>
    <span class="tag-state" :class="current.verdict">{{assessmentLabel(study,current)}}</span>
    <span v-if="current.n" class="note">n = {{current.n}}</span>
    <span v-if="!compact&&current.n_groups" class="note">{{current.n_groups}} {{t('个分组','groups','groupes')}}</span>
    <div class="grow"/>
    <Button v-if="!compact&&current.from" size="small" @click="emit('select',current.from)">{{t('来源','From','Origine')}} {{current.from}}</Button>
    <Button v-if="!compact&&current.node&&study.directions?.some(d=>d.id===current!.node)" type="text" size="small" @click="emit('pick',current.node)"><BranchesOutlined/> {{current.node}}</Button>
    <Button v-if="!compact&&current.node&&study.route.some(node=>node.id===current!.node)" type="text" size="small" @click="emit('pick',current.node)"><BranchesOutlined/> {{current.node}}</Button>
   </div>
   <div v-if="!compact&&current.claim" class="claim"><Article :content="current.claim"/></div>
   <div class="metrics" v-if="rows.length">
    <div class="row">
     <b>{{primary(current.metric)}}</b>
     <div class="grow"/>
     <span v-if="current.reviewed" class="note"><CheckCircleOutlined/> {{t('已独立复算','Recomputed','Recalculé')}}</span>
     <span v-else class="note">{{t('复算未确认','Recheck unconfirmed','Recalcul non confirmé')}}</span>
     <SampleViewer v-if="!compact&&canInspect(current)" :key="study.id+':'+current.id" :study="study" :evaluation="current"/>
    </div>
    <div class="values">
     <div v-for="row in rows" :key="row.key" :class="{'focus-arm':row.key==='candidate'}">
      <div class="note">{{arm(row.key)}}</div><b>{{score(current.metric,row.value)}}</b>
     </div>
    </div>
   </div>
   <div v-if="closest" class="nearest">
    <div class="row"><span>{{t('相对最强对照','Gain vs. strongest control','Gain sur le meilleur témoin')}} · {{arm(closest.against)}}</span>
     <div class="grow"/><b>{{gain(current.metric,closest.delta)}}</b>
    </div>
    <span class="note">{{t('同时区间','Simultaneous interval','Intervalle simultané')}} [{{decimal(closest.low)}}, {{decimal(closest.high)}}]{{['accuracy','miou'].includes(current.metric)?' · 0–1':''}}</span>
   </div>
   <div v-if="current.reason" class="reason"><Article :content="current.reason"/></div>
   <div v-if="compact&&current.stage!=='target'" class="note">{{t('仅反映诊断批次。独立留出需单独验证。','These are diagnostic results only. Holdout evaluation is separate.','Le diagnostic et la validation indépendante sont distincts.')}}</div>
   <template v-if="!compact">
    <section class="group" v-if="compare.length">
     <h3>{{t('与各对照的配对差异','Paired comparisons','Comparaisons appariées')}}</h3>
     <p class="note">{{t('正值为候选改善。竖线表示无变化，圆点为优势估计，横线为区间。','Positive values favor the candidate. The vertical line marks zero, points show the gain and bars show intervals.','Une valeur positive favorise le candidat. Le trait vertical indique zéro, les points le gain et les barres les intervalles.')}} {{['accuracy','miou'].includes(current.metric)?t('差值以 0–1 比例计。','Differences use the 0–1 scale.','Écarts exprimés sur une échelle de 0 à 1.'):''}}</p>
     <div class="interval" v-for="row in compare" :key="row.against">
       <span>{{arm(row.against)}}</span>
       <div class="plot" aria-hidden="true" :class="{positive:row.low>0,negative:row.high<0}">
         <i :style="{left:pos(0)+'%'}"/>
         <i :style="{left:pos(row.low)+'%',width:(pos(row.high)-pos(row.low))+'%'}"/>
         <i :style="{left:pos(row.delta)+'%'}"/>
       </div>
       <strong>{{signed(row.delta)}}</strong>
       <span>[{{decimal(row.low)}}, {{decimal(row.high)}}]</span>
     </div>
    </section>
    <GroupBreakdown v-if="current.descriptive&&current.reviewed&&current.verdict!=='invalid'" :metric="current.metric" :data="current.descriptive"/>
    <section class="group" v-if="current.guards&&Object.keys(current.guards).length">
      <h3>{{t('附加指标约束','Guard metrics','Contraintes supplémentaires')}}</h3>
      <div class="table-wrap">
       <table><thead><tr><th>{{t('指标','Metric','Indicateur')}}</th><th v-for="r in rows" :key="r.key">{{arm(r.key)}}</th><th>{{t('容许退化','Tolerance','Tolérance')}}</th></tr></thead>
        <tbody><tr v-for="(threshold,key) in current.guards" :key="key">
         <th>{{primary(String(key))}}</th>
         <td v-for="r in rows" :key="r.key">{{score(String(key),current.by_arm?.[r.key]?.[key])}}</td>
         <td>{{decimal(threshold)}}</td>
        </tr></tbody>
       </table>
      </div>
      <details v-if="current.guard_checks?.length">
       <summary>{{t('查看约束区间','See guard intervals','Voir les intervalles')}}</summary>
       <div class="row check" v-for="guard in current.guard_checks" :key="guard.metric+guard.against">
        <b>{{measure(guard.metric)}} · {{arm(guard.against)}}</b><div class="grow"/>
        <span>{{signed(guard.delta)}} [{{decimal(guard.low)}}, {{decimal(guard.high)}}]</span>
        <span class="tag-state" :class="guard.passed?'supported':'unresolved'">{{guard.passed?t('满足','Met','Respectée'):t('未满足','Not met','Non satisfaite')}}</span>
       </div>
      </details>
      <details v-if="additional.length">
       <summary>{{t('其他观测指标','Additional readings','Autres indicateurs')}}</summary>
       <div class="table-wrap">
        <table><thead><tr><th>{{t('指标','Metric','Indicateur')}}</th><th v-for="r in rows" :key="r.key">{{arm(r.key)}}</th></tr></thead>
         <tbody><tr v-for="key in additional" :key="key">
          <th>{{measure(key)}}</th>
          <td v-for="r in rows" :key="r.key">{{score(key,current.by_arm?.[r.key]?.[key])}}</td>
         </tr></tbody>
        </table>
       </div>
      </details>
    </section>
    <ModelReview v-if="current.analysis" :key="current.id" class="group" :content="current.analysis"/>
    <section v-if="details.length" class="group rationale">
     <h3>{{t('假设与观测','Hypothesis and observations','Hypothèse et observations')}} <span v-if="current.prediction_test&&current.verdict!=='invalid'" class="tag-state">{{statusText(current.prediction_test.state)}}</span></h3>
     <dl><template v-for="[label,value] in details" :key="label"><dt>{{label}}</dt><dd><Article :content="value"/></dd></template></dl>
    </section>
    <section v-if="current.units?.length" class="row group">
     <h3><BookOutlined/>{{t('来源单元','Research units','Unités de recherche')}}</h3>
     <Button v-for="unit in current.units" :key="unit" size="small" @click="emit('knowledge',unit)">{{unit}}</Button>
    </section>
    <details v-if="current.command||current.review">
     <summary>{{t('执行命令与复算记录','Command and independent review','Commande et vérification')}}</summary>
     <pre v-if="current.command">{{current.command}}</pre>
     <div v-for="(run,i) in current.telemetry" :key="i">
      <div class="row check">
      <b>{{run.stage}}</b><span>{{run.device}}</span>
      <span v-if="run.peak_mb!=null">{{t('峰值显存','Peak VRAM','Pic VRAM')}} {{decimal(run.peak_mb)}} MiB</span>
      <div class="grow"/>{{decimal(run.seconds)}} s · exit {{run.returncode}}
      </div>
      <p class="note" v-if="run.executed_files?.length">{{t('执行文件','Executed files','Fichiers exécutés')}} · {{run.executed_files.join(' · ')}}</p>
     </div>
     <Article v-if="current.review" :content="current.review"/>
    </details>
   </template>
  </div>
  <Empty v-else-if="study.retired" :description="t('本次研究已撤回，无正式证据。','Withdrawn. No formal evidence.','Étude retirée. Aucune preuve formelle.')"/>
  <Empty v-else-if="!compact&&study.evidence" :description="t('尚无干预评测。假设检验与干预评测使用独立数据。','No intervention evaluations yet. Hypothesis tests and interventions use separate data.','Aucune évaluation d’intervention. Les tests d’hypothèses et les interventions utilisent des données distinctes.')"/>
  <Empty v-else-if="!compact" :description="t('暂无正式评测。工程调试和先导实验记录在运行轨迹中。','No evaluations yet. Debugging and pilot logs are in Activity.','Aucune évaluation. Consultez le journal pour les essais pilotes.')"/>
 </section>
</template>
<style scoped>
.assessment .ant-select{width:clamp(235px,24vw,360px)}
.paper{padding:var(--gutter)}
.stage{gap:12px}
.claim{margin-top:14px;color:var(--text)}
.metrics{border-block:1px solid var(--line);margin:18px 0;padding:16px 0 22px}
.metrics .anticon{color:#1c8b70}
.values{margin-top:16px;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:15px}
.values b{font-size:clamp(18px,1.5vw,25px);font-weight:550;letter-spacing:-.025em;overflow-wrap:anywhere}
.values>div{display:flex;flex-direction:column;justify-content:space-between}
.values .focus-arm b{color:var(--accent)}
.reason{margin:16px 0;color:var(--text)}
.nearest{display:flex;gap:12px 25px;align-items:center;flex-wrap:wrap;font-size:13px;color:var(--text)}
.compact .nearest{display:block;line-height:1.7}
.compact .nearest .row{margin-bottom:3px}
.compact .values{grid-template-columns:repeat(2,minmax(0,1fr))}
.compact .reason{font-size:13px}
.compact .paper{padding-block:18px}
.compact .values b{font-size:19px}
.group{margin-top:23px;border-top:1px solid var(--line);padding-top:20px}
.group h3{font-size:15px;flex-wrap:wrap}
.group p{margin:7px 0 16px}
.interval{display:grid;grid-template-columns:clamp(82px,10vw,145px) minmax(104px,1fr) 105px minmax(175px,21%);align-items:center;gap:15px;padding:8px 0;font-size:13px;color:var(--text)}
.interval strong{text-align:right}
.interval>span:last-child{color:var(--muted)}
.plot{position:relative;height:22px;color:#7189ac}
.plot i{position:absolute;top:50%;transform:translateY(-50%)}
.plot i:nth-child(1){height:calc(100% + 16px);width:2px;background:#d5dfed}
.plot i:nth-child(2){height:6px;border-radius:4px;background:currentColor;opacity:.68}
.plot i:nth-child(3){width:12px;height:12px;border-radius:50%;background:currentColor;margin-left:-6px;box-shadow:0 0 0 2px white}
.plot.positive{color:#088d71}
.plot.negative{color:#605096}
.rationale dl{display:grid;grid-template-columns:minmax(95px,14%) minmax(0,1fr);gap:16px 30px;margin-top:17px}
.rationale dt{color:var(--muted);overflow-wrap:anywhere}
.table-wrap{overflow:auto}
table{font-size:13px;margin:15px 0 0;text-align:right;width:100%}
th,td{font-weight:500;padding:11px 12px;overflow-wrap:anywhere}
tr>*:first-child{text-align:left}
thead{color:var(--muted);background:var(--canvas)}
tbody tr{border-bottom:1px solid var(--line)}
details :deep(article){margin-top:14px}
.check{margin-top:10px;font-size:13px;color:var(--text)}
</style>
