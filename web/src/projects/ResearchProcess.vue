<script setup lang="ts">
import Article from '../components/Article.vue'
import MathLabel from '../components/MathLabel.vue'
import {computed,ref,watch} from 'vue'
import {ArrowRightOutlined,BranchesOutlined,ApartmentOutlined,AimOutlined,ExperimentOutlined,FunctionOutlined,AuditOutlined,CodeOutlined} from '@ant-design/icons-vue'
import {Button} from 'ant-design-vue'
import {t} from '../i18n'
import {statusText,evidenceLabel,hypothesisLabel,type Study} from './model'
import {testLabel,trialTitle} from './studyResults'
import {signalLabel} from './performance'
import Narrative from './Narrative.vue'
import RouteMap from './RouteMap.vue'
import Grounding from './Grounding.vue'
import Activity from './Activity.vue'
import ControlRehearsals from './ControlRehearsals.vue'
import DecisionRecord from './DecisionRecord.vue'
import {revisionSource,verdictText} from './hub'
const props=defineProps<{study:Study,selection?:string}>()
const emit=defineEmits<{visit:[tab:string,id?:string]}>()
const rows=computed(()=>props.study.retired?[]:(props.study.hypotheses??[]).map(h=>({
 h,routes:props.study.routes?.filter(r=>r.hypothesis===h.id),evidence:props.study.evidence?.filter(e=>e.hypothesis===h.id),
 directions:props.study.directions?.filter(d=>d.hypothesis===h.id),requirements:props.study.prerequisites?.filter(p=>p.hypothesis===h.id)
})))
const selected=computed(()=>rows.value.find(row=>row.h.id===props.selection||row.directions?.some(d=>d.id===props.selection)||row.evidence?.some(e=>e.id===props.selection)||
 props.study.hub?.decisions.some(d=>d.id===props.selection&&d.hypothesis===row.h.id))
 ??rows.value.find(row=>row.h.id===props.study.active_hypothesis)
 ??rows.value.findLast(row=>row.h.status==='active')??rows.value.at(-1))
const routeOpen=ref(false)
const diagnostics=computed(()=>(props.study.study_results?.trials??props.study.benchmark?.inquiry?.trials)?.filter(d=>d.hypothesis===selected.value?.h.id)??[])
const decisions=computed(()=>props.study.hub?.decisions.filter(d=>d.hypothesis===selected.value?.h.id)??[])
watch(()=>props.selection,id=>{
 routeOpen.value=!!id&&props.study.route.some(r=>r.id===id)&&!rows.value.some(r=>r.h.id===id)
},{immediate:true})
const showMap=computed(()=>!!props.study.route.length&&(!rows.value.length||routeOpen.value))
const parents=computed(()=>{
 const h=selected.value?.h
 const ids=h?.parents?.filter(id=>
  props.study.hypotheses?.some(h=>h.id===id)||props.study.evidence?.some(e=>e.id===id)||props.study.directions?.some(d=>d.id===id)||props.study.hub?.decisions.some(j=>j.id===id))??[]
 const revision=h&&revisionSource(props.study,h)
 if(revision&&!ids.includes(revision.id))ids.push(revision.id)
 return ids
})
const judgments=computed(()=>new Map(decisions.value.map(j=>[j.evidence,verdictText(j)])))
const context=computed(()=>selected.value?.h.context_ids?.map(id=>({
 id,title:props.study.route.find(n=>n.id===id)?.title??props.study.prerequisites?.find(k=>k.id===id)?.condition
}))??[])
</script>
<template>
 <section v-if="rows.length&&selected&&!showMap" class="panel process">
  <header class="box-head row">
   <h3><img src="/icons/icon_hypothesis.png" alt=""/>{{t('竞争假设','Competing hypotheses','Hypothèses concurrentes')}} <span class="count">{{rows.length}}</span></h3>
   <div class="grow"/>
   <Button v-if="study.route.length" size="small" @click="routeOpen=true"><ApartmentOutlined/>{{t('研究路线图','Roadmap','Plan de recherche')}} · {{study.route.length}}</Button>
   <button class="text-link" @click="emit('visit','hub',selected.h.id)">Evidence Hub <ArrowRightOutlined/></button>
  </header>
  <div class="split">
   <nav :aria-label="t('竞争假设','Competing hypotheses','Hypothèses concurrentes')">
    <button v-for="{h} in rows" :key="h.id" :aria-pressed="h.id===selected.h.id" @click="emit('visit','design',h.id)">
     <span class="row"><b>{{h.id}}</b> {{hypothesisLabel(h,study.active_hypothesis)}}</span>
     <span v-if="h.performance&&h.performance.status!=='unavailable'" class="tag-state" :class="h.performance.status">{{signalLabel(h.performance.status)}}</span>
     <MathLabel class="clip-two" :title="h.claim" :text="h.claim"/>
    </button>
   </nav>
   <article :key="selected.h.id">
    <div class="claim row">
     <h3><b>{{selected.h.id}}</b> {{hypothesisLabel(selected.h,study.active_hypothesis)}}</h3>
     <code v-if="selected.h.site" :title="t('观测位置','Observation site','Emplacement')"><CodeOutlined/> {{selected.h.site}}</code>
    </div>
    <Narrative :content="selected.h.claim"/>
    <div v-if="selected.h.observations?.length||parents.length||context.length" class="sources row">
     <div class="row origin" v-if="selected.h.observations?.length">
      <span>{{t('观测记录','Observations','Observations')}}</span>
      <Button size="small" v-for="id in selected.h.observations" :key="id" @click="emit('visit','hub',id)">{{id}}</Button>
     </div>
     <div v-if="parents.length||context.length" class="row lineage">
      <span v-if="parents.length">{{t('修订来源','Based on','Sources')}}</span>
      <Button size="small" v-for="id in parents" :key="id" @click="emit('visit','hub',id)">{{id}}</Button>
      <span v-if="context.length">{{t('仅作参考','Context only','Contexte seul')}}</span>
      <code v-for="note in context" :key="note.id" :title="note.title">{{note.id}}</code>
     </div>
    </div>
    <dl class="criteria">
     <div><dt><AimOutlined/> {{t('预测','Prediction','Prédiction')}}</dt><dd><Article :content="selected.h.prediction"/></dd></div>
     <div><dt><ExperimentOutlined/> {{t('反证条件','Falsifier','Critère de réfutation')}}</dt><dd><Article :content="selected.h.falsifier"/></dd></div>
    </dl>
    <section v-if="decisions.length" class="branch">
     <h3><BranchesOutlined/> {{t('证据如何改变计划','Decisions on this branch','Décisions de la branche')}}</h3>
     <DecisionRecord v-for="d in decisions" :key="d.id" :decision="d" :unit="study.study_results?.unit??''" compact @open="emit('visit','hub',$event)"/>
    </section>
    <section v-if="diagnostics.length" class="diagnostics">
     <h3><FunctionOutlined/> {{study.study_results?t('已测候选','Measured candidates','Candidats mesurés'):t('关联诊断','Linked diagnostics','Diagnostics associés')}}</h3>
     <button v-for="d in diagnostics" :key="d.id" type="button" @click="emit('visit','hub',d.id)">
      <b>{{d.id}}</b><MathLabel :text="trialTitle(d)"/><ArrowRightOutlined/>
     </button>
    </section>
    <ControlRehearsals :study="study" :hypothesis="selected.h.id"/>
    <section class="requirements" v-if="selected.requirements?.length">
     <h3><AuditOutlined/> {{t('前提检查','Prerequisite checks','Vérification des prérequis')}}</h3>
     <details v-for="p in selected.requirements" :key="p.id">
      <summary><b>{{p.id}}</b> <code>{{p.method}}</code> <span>{{statusText(p.status)}}</span></summary>
      <Article :content="p.condition"/><code>{{t('实测','Measured','Mesure')}} {{p.value??'—'}} · {{t('登记范围','Registered range','Intervalle enregistré')}} [{{p.minimum}}, {{p.maximum}}]</code>
     </details>
    </section>
    <section v-for="route in selected.routes" :key="route.id">
     <h3>{{route.id}} · {{t('方法选择','Method selection','Choix des méthodes')}}</h3>
     <Narrative :content="route.rationale"/>
     <dl>
      <dt>{{t('主方法','Specialist','Spécialiste')}}</dt><dd>{{route.specialist}}</dd>
      <dt>{{t('基线','Baseline','Référence')}}</dt><dd>{{route.baseline}}</dd>
      <dt>{{t('复核','Confirmation','Confirmation')}}</dt><dd>{{route.confirmation}}</dd>
     </dl>
    </section>
    <div class="row evidence">
     <Button v-for="e in selected.evidence" :key="e.id" @click="emit('visit','hub',e.id)">{{e.id}} · <template v-if="e.performance">{{signalLabel(e.performance.status)}} · </template>{{study.study_results&&study.evaluations.some(v=>v.id===e.id&&v.stage==='target')?testLabel():judgments.get(e.id)??evidenceLabel(e)}}</Button>
     <Button v-for="d in selected.directions?.filter(d=>!diagnostics.some(t=>t.id===d.id))" :key="d.id" @click="emit('visit','hub',d.id)">{{d.id}} · {{statusText(d.status)}}</Button>
     <div class="grow"/>
     <button class="text-link" @click="emit('visit','trace',selected.h.id)">{{t('相关操作','Related activity','Activité associée')}} <ArrowRightOutlined/></button>
    </div>
   </article>
  </div>
 </section>
 <RouteMap v-if="showMap" :study="study" :selection="selection" @pick="emit('visit','design',$event)" @activity="emit('visit','trace',$event)" @result="emit('visit','evidence',$event)">
  <Button v-if="rows.length" size="small" @click="routeOpen=false"><BranchesOutlined/>{{t('竞争假设','Hypotheses','Hypothèses')}} · {{rows.length}}</Button>
 </RouteMap>
 <template v-else-if="!rows.length">
  <Grounding v-if="study.grounding&&!study.retired" :study="study" @visit="(tab,id)=>emit('visit',tab,id)"/>
  <Activity :study="study" :limit="6" @all="emit('visit','trace')" @pick="emit('visit','trace',$event)"/>
 </template>
</template>
<style scoped>
.process{height:100%;display:flex;min-height:392px;flex-direction:column}
.process>header{flex:none}
.process h3 img{height:26px;width:26px}
.count{font-size:12px;font-weight:600;padding:2px 8px;border-radius:6px;color:var(--muted);background:var(--canvas)}
.split{display:grid;grid-template-columns:clamp(250px,21vw,332px) minmax(0,1fr);font-size:14px;line-height:1.65;flex:1;min-height:0;grid-template-rows:minmax(0,1fr)}
nav{padding:10px;background:var(--canvas);border-right:1px solid var(--line);overflow:auto}
nav button{display:grid;width:100%;border:1px solid transparent;gap:7px;padding:12px 13px;border-radius:9px;color:var(--text);overflow-wrap:anywhere;font-size:13px;line-height:1.55}
nav button+button{margin-top:4px}
nav .row{font-size:13px;color:var(--muted)}
nav b,.claim b{color:var(--tint);padding:1px 7px;border-radius:5px;background:var(--soft);font-size:12px;font-variant-numeric:tabular-nums}
nav .tag-state{justify-self:start}
nav button[aria-pressed=true]{background:white;border-color:var(--halo);box-shadow:inset 3px 0 var(--accent),0 2px 5px #23395d08;color:var(--ink)}
nav button[aria-pressed=true] .row{color:var(--tint);font-weight:550}
nav button[aria-pressed=true] b{background:var(--tint);color:white}
nav button:hover{background:white}
.split>article{padding:var(--gutter) clamp(18px,2vw,36px);overflow-wrap:anywhere;overflow:auto;scrollbar-gutter:stable;container-type:inline-size}
.claim{justify-content:space-between;flex-wrap:wrap;margin-bottom:10px}
.claim h3{font-size:15px;margin:0}
.claim b{font-size:13px}
.claim code{font-size:12px;color:var(--muted);line-height:1.5}
.sources{gap:9px 20px;margin-top:13px;font-size:13px;color:var(--muted);flex-wrap:wrap}
.sources>div,.evidence{flex-wrap:wrap;gap:7px}
.sources .ant-btn{font-size:12px;color:var(--tint);font-weight:550;min-width:34px;box-shadow:none}
.lineage span:not(:first-child){margin-left:9px}
article dl{display:grid;grid-template-columns:20% minmax(0,1fr);gap:13px;margin:18px 0;font-size:13px}
article dt{color:var(--muted)}
article dl{padding:16px 18px;background:var(--canvas);border-radius:9px}
article dl dd{min-width:0;line-height:1.7}
article .criteria{grid-template-columns:repeat(2,minmax(0,1fr));padding:0;background:none;gap:14px}
.criteria>div{--tone:var(--tint);padding:14px 17px;background:color-mix(in srgb,var(--tone) 5%,white);border-radius:9px;color:var(--text)}
.criteria>div:last-child{--tone:#6554a5}
.criteria dt{color:var(--tone);font-size:14px;font-weight:600;margin-bottom:6px}
.criteria dt .anticon{margin-right:4px}
.diagnostics button{display:grid;grid-template-columns:auto 1fr auto;gap:14px;align-items:center;width:100%;font-size:13px;padding:9px 7px;border-radius:7px;color:var(--text)}
.diagnostics button b,.requirements summary b{border-radius:5px;padding:1px 7px;font-size:12px;font-variant-numeric:tabular-nums;color:#6554b8;background:#f2f1fc}
.diagnostics button>.anticon{color:var(--muted)}
.diagnostics button:hover{background:var(--soft);color:var(--tint)}
.requirements details{font-size:13px;border:0;padding:0 8px;margin:0;color:var(--text)}
.requirements details:hover,.requirements details[open]{background:var(--canvas)}
.requirements details[open]{padding-bottom:10px}
.requirements summary{padding:9px 0;cursor:pointer;color:var(--muted)}
.requirements summary b{color:#08716d;background:#e9f6f5;margin-inline:6px 12px}
.requirements summary span{float:right;font-size:13px}
.requirements details>code{font-size:12px;color:var(--muted)}
.requirements details .kb-article{margin-bottom:5px}
.branch{display:grid;grid-template-columns:minmax(0,1fr)}
.branch .decision-record+.decision-record,.requirements details+details{border-top:1px solid var(--line)}
.branch h3 .anticon{color:var(--tint)}
.diagnostics h3 .anticon{color:#6554b8}
.requirements h3 .anticon{color:#08716d}
@container(max-width:580px){article .criteria{grid-template-columns:minmax(0,1fr)}}
article section,.evidence{border-top:1px solid var(--line);padding-top:18px;margin-top:18px}
article h3{font-size:15px;margin-bottom:8px}
.branch :deep(.summary){background:transparent;padding:9px 7px}
.branch :deep(.summary:hover){background:var(--soft)}
.evidence .ant-btn{white-space:normal;height:auto;min-height:32px;text-align:left;max-width:100%}
</style>
