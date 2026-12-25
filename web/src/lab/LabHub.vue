<script setup lang="ts">
import ProjectLink from './ProjectLink.vue'
import {computed,ref,reactive,onMounted,watch} from 'vue'
import {Button,Drawer,Tooltip} from 'ant-design-vue'
import {AimOutlined,ArrowLeftOutlined,ArrowRightOutlined,ApartmentOutlined,BarChartOutlined,BookOutlined,
 CodeOutlined,CloseOutlined,DatabaseOutlined,ExperimentOutlined,FullscreenExitOutlined,FullscreenOutlined,
 FunctionOutlined,LeftOutlined,MinusOutlined,PlusOutlined,ReadOutlined,RightOutlined,SafetyOutlined,
 PartitionOutlined,CheckCircleFilled,InfoCircleOutlined,CloseCircleFilled,BranchesOutlined,FundOutlined,
 DotChartOutlined,QuestionCircleOutlined,ForkOutlined,NodeIndexOutlined} from '@ant-design/icons-vue'
import type {Run} from '../api'
import {t} from '../i18n'
import {colors} from '../evidence/graph'
import {focusAt,scaleFor} from '../evidence/canvas'
import {useGraphNavigation,useHubFrame} from '../evidence/viewport'
import FlowLinks from '../components/FlowLinks.vue'
import Article from '../components/Article.vue'
import MathLabel from '../components/MathLabel.vue'
import {graphOf,neighbors,type LabNode} from './hub'
import {citations,fitSignals,formalLinks,hasInquiry,signalFacts,sourceOf} from './inquiry'
import ProbeTransfer from './ProbeTransfer.vue'
import ForkChart from './ForkChart.vue'
import ScienceDesk from './ScienceDesk.vue'
import EvidencePair from './EvidencePair.vue'
import PatchEvidence from './PatchEvidence.vue'
import {patchResult} from './inquiry'
import Localization from './Localization.vue'
import {localizationOf} from './research'
import {trialEvidence,evidenceLabel} from './research'
import FitSignals from './FitSignals.vue'
import ProbeReport from './ProbeReport.vue'
import {chooseTrial,decimal,verdict,tone,measure,grade} from './model'
import StudyBrief from './StudyBrief.vue'
import Scores from './Scores.vue'
const props=defineProps<{run:Run,origin?:string}>()
const emit=defineEmits<{visit:[view:string,id?:string,mode?:string],knowledge:[id:string]}>()
const host=ref<HTMLElement>()
const canvas=reactive({width:0,height:0})
const view=reactive({x:0,y:0,k:1})
const graph=computed(()=>graphOf(props.run,hasInquiry(props.run)?undefined:{top:-view.y/view.k,bottom:(canvas.height-view.y)/view.k}))
const many=computed(()=>!!graph.value.rows||(props.run.lab?.trials.length??0)>2)
const index=computed(()=>new Map(graph.value.nodes.map(n=>[n.id,n])))
const trials=computed(()=>[...props.run.lab?.trials||[],...(props.run.lab?.target?[props.run.lab.target]:[])])
const selected=ref(''),branch=ref(''),hover=ref(''),tour=ref(-1)
const full=ref(false),compare=ref(false)
const detail=computed(()=>index.value.get(selected.value))
const decision=computed(()=>trialEvidence(props.run,detail.value?.trial?.id))
const current=computed(()=>graph.value.nodes[tour.value])
const relation=computed(()=>neighbors(graph.value,selected.value))
const focusId=computed(()=>selected.value||current.value?.id||hover.value)
const active=computed(()=>current.value?.trial?.id||branch.value)
const focus=computed(()=>chooseTrial(props.run,branch.value))
const focusedInquiry=computed(()=>sourceOf(props.run,focus.value)?.inquiry)
const facts=computed(()=>signalFacts(props.run.lab?.takeover))
const signals=computed(()=>fitSignals(props.run.lab?.takeover))
const links=computed(()=>graph.value.links.map(e=>{
  const highlight=focusId.value?e.from===focusId.value||e.to===focusId.value:!!e.branch&&active.value===e.branch
  return {...e,active:highlight,dim:!!((focusId.value||active.value&&e.branch)&&!highlight),
    color:highlight&&e.to==='hub'?colors[index.value.get(e.from)?.tone||'gray']:e.color}
}))
const lit=computed(()=>new Set(links.value.filter(e=>e.active).flatMap(e=>[e.to,e.from])))
function openNeighbor(n:LabNode){
 selected.value=n.id
 if(tour.value>=0)tour.value=graph.value.nodes.findIndex(a=>a.id===n.id)
 center(n)
}
const icon=(n:LabNode)=>{
  if(n.kind==='result'||n.kind==='audit')return n.tone==='green'?CheckCircleFilled:n.tone==='red'?CloseCircleFilled:InfoCircleOutlined
  return {task:DatabaseOutlined,hypothesis:ExperimentOutlined,method:FunctionOutlined,unit:BookOutlined,
   decision:NodeIndexOutlined,workspace:ReadOutlined,memory:BookOutlined,dynamics:BranchesOutlined,patch:ForkOutlined,hypotheses:QuestionCircleOutlined,
   observation:FundOutlined,cause:QuestionCircleOutlined,rival:ForkOutlined,fusion:BranchesOutlined,
   probe:DotChartOutlined,forecast:AimOutlined,control:NodeIndexOutlined,reflection:ReadOutlined,
   hub:ApartmentOutlined,revision:ArrowLeftOutlined,experiment:CodeOutlined,trial:SafetyOutlined,direction:PartitionOutlined}[n.kind]
}
function describe(n:LabNode){
 if(n.body!==undefined)return n.body
 const s=n.trial
 if(n.kind==='task')return props.run.brief?.objective||props.run.question
 if(n.kind==='revision'){
   const i=trials.value.findIndex(r=>r.id===s?.id)
   return trials.value[i-1]?.next_question||s?.plan.reason
 }
 if(n.kind==='hub')return props.run.lab?.review_note||props.run.conclusion||props.run.summary
 if(!s)return ''
 if(n.kind==='unit')return s.plan.source
 if(n.kind==='method')return s.plan.math
 if(n.kind==='hypothesis')return s.plan.claim
 if(n.kind==='experiment')return s.pilot||s.attempts.at(-1)?.review||s.state
 if(n.kind==='direction')return s.plan.adaptation
 return s.audit?.summary||s.state
}
const {dragging,zoom,gestures}=useGraphNavigation({
 host,canvas,view,graph,many,blocked:compare,minZoom:()=>.4,maxZoom:2.6,speed:.0015
})
function center(force?:LabNode){
 if(!canvas.width||!canvas.height)return
 const n=force||index.value.get('hypothesis-'+branch.value)||index.value.get('trial-'+branch.value)
 const rows=graph.value.rows
 const row=rows?.find(r=>r.id===branch.value)
 // Rich studies keep a complete reasoning branch legible; scroll for other rounds.
 const k=rows?Math.min(1.24,(canvas.width-32)/graph.value.width,
    Math.max(.79,(canvas.height-22)/Math.max(...rows.map(r=>r.bottom-r.top)))):
    scaleFor(canvas,graph.value,many.value,!!n)
 Object.assign(view,focusAt(canvas,graph.value,force?Math.max(.98,k):k,{x:force?force.x+force.width/2:undefined,
     y:row&&!force?(row.top+row.bottom)/2:n?n.y+n.height/2:rows?0:many.value?graph.value.height:undefined}))
}
function reset(id=''){
 tour.value=-1;hover.value='';compare.value=false
 branch.value=branch.value===id?'':id
 center()
}
function guide(i:number){
 if(i<0||i>=graph.value.nodes.length){reset();return}
 branch.value='';hover.value='';tour.value=i
 center(current.value)
}
function reveal(n:LabNode,e:FocusEvent){
 if((e.currentTarget as HTMLElement).matches(':focus-visible')){
   host.value?.scrollTo(0,0)
   center(n)
 }
}
function keyboard(e:KeyboardEvent){
 if(detail.value||e.defaultPrevented)return
 if(e.key==='Escape'){
   if(compare.value||tour.value>=0)reset()
   else full.value=false
 }
 if(tour.value>=0&&e.key==='ArrowRight')guide(Math.min(graph.value.nodes.length-1,tour.value+1))
 if(tour.value>=0&&e.key==='ArrowLeft')guide(Math.max(0,tour.value-1))
}
watch(()=>graph.value.height,()=>{if(tour.value<0)center()})
onMounted(()=>{
 if((many.value||props.run.torch_project)&&trials.value.some(r=>r.id===props.origin))branch.value=props.origin!
})
useHubFrame(host,size=>{
 Object.assign(canvas,{width:size.width,height:size.height})
 center(current.value)
},keyboard)
const primary=(value:string)=>value.split(' (')[0]
const verdictTitle=(n:LabNode)=>n.kind==='audit'?primary(n.title):n.title
</script>
<template>
 <section class="ev-board ol-hub" :class="{'ev-full':full,'ev-long':many&&!compare,'lh-rich':graph.rows}">
  <header class="ev-tools">
   <div class="ev-heading">
    <h3><img width="30" height="30" src="/icons/icon_evidence_audit.png" alt="">Evidence Hub</h3>
    <MathLabel :title="run.question" :text="run.brief?.objective||run.question"/>
   </div>
   <Button class="ev-compare" v-if="trials.length>1&&tour<0" :aria-pressed="compare" @click="compare?reset():compare=true">
    <ApartmentOutlined v-if="compare"/><BarChartOutlined v-else/>
    {{compare?t('返回图谱','Graph','Graphe'):t('轮次对比','Compare','Comparer')}}
   </Button>
   <template v-if="!compare">
    <Button class="tour-start" v-if="tour<0&&trials.length" @click="guide(0)"><ReadOutlined/>{{t('逐步读图','Walkthrough','Parcours')}}</Button>
    <div class="ev-scale">
     <Button type="text" :aria-label="t('缩小','Zoom out','Réduire')" @click="zoom(.83)"><MinusOutlined/></Button>
     <button class="ev-value" :aria-label="t('适应画布','Fit','Ajuster')" @click="reset()">{{Math.round(view.k*100)}}%</button>
     <Button type="text" :aria-label="t('放大','Zoom in','Agrandir')" @click="zoom(1/.83)"><PlusOutlined/></Button>
    </div>
    <Tooltip :title="t('重新居中','Fit to window','Recentrer')"><Button type="text" @click="reset()" :aria-label="t('重新居中','Recenter','Recentrer')"><AimOutlined/></Button></Tooltip>
   </template>
   <Button type="text" :aria-label="full?t('退出全屏','Exit full screen','Quitter le plein écran'):t('全屏查看','Full screen','Plein écran')" @click="full=!full">
     <FullscreenExitOutlined v-if="full"/><FullscreenOutlined v-else/>
   </Button>
  </header>
  <nav class="ev-index" v-if="!compare&&tour<0&&trials.length>1">
   <button @click="reset()" :aria-pressed="!branch">{{t('全部路径','All paths','Tous les chemins')}}</button>
   <div class="ev-rounds" :class="{packed:trials.length>12}">
    <button v-for="s in trials" :key="s.id" :title="s.plan.title" :aria-pressed="s.id===branch" @click="reset(s.id)"
     :style="{'--tone':colors[index.get('audit-'+s.id)?.tone||index.get('result-'+s.id)?.tone||'gray']}">
     {{s.id}}<template v-if="trials.length<=5"> · {{verdict(s.audit)}}</template>
    </button>
   </div>
   <span class="ev-tip">{{t('点选节点查看依据','Open a node for details','Cliquez pour examiner')}}</span>
  </nav>
  <div class="ev-map" ref="host" :class="{'ev-overview':compare,'ev-compact':graph.height<260,'ev-drag':dragging}" v-on="gestures" @dblclick.self="reset()">
   <section v-if="compare" class="lh-compare">
    <p>{{t('效果只在各轮内配对比较，机制判断单独列出。','Compare within rows. Mechanism and performance are assessed separately.','Comparer au sein des tours. Les mécanismes sont évalués séparément.')}}</p>
    <table><thead><tr>
     <th>{{t('试验','Trial','Essai')}}</th><th>{{t('方法','Method','Méthode')}}</th><th>{{t('主指标','Metric','Indicateur')}}</th>
     <th>{{t('候选','Candidate','Candidat')}}</th><th>{{t('基线','Baseline','Base')}}</th><th>{{t('对照','Control','Témoin')}}</th>
     <th>{{t('参照','Reference','Référence')}}</th><th>{{t('复算','Audit','Vérification')}}</th>
    </tr></thead><tbody>
     <tr v-for="s in trials" :key="s.id">
      <td><button class="text-link" @click="branch='';reset(s.id)">{{s.id}} <ApartmentOutlined/></button></td>
      <td><div v-for="u in formalLinks(run,s)" :key="u.unit_id+'-'+u.method_id"><b>{{u.method_title}}</b><br/><small>{{u.unit_id}}</small></div><small v-if="s.plan.site">{{s.plan.site}}</small>
       <ProbeTransfer v-if="s.inquiry" :inquiry="s.inquiry" :plan="s.plan"/>
      </td>
      <td>{{measure(s.plan.metric)}}<br/><small v-if="s.audit?.n">n = {{s.audit.n}}</small></td>
      <td v-for="k in (['candidate','baseline','control','reference'] as const)" :key="k">{{decimal(s.audit?.scores?.[k])}}</td>
      <td><button class="ol-verdict" :class="tone(s.audit)" @click="emit('visit','evidence',s.id)">{{verdict(s.audit)}} <ArrowRightOutlined/></button>
       <small v-if="trialEvidence(run,s.id)">{{t('机制','Mechanism','Mécanisme')}} · {{evidenceLabel(trialEvidence(run,s.id)?.mechanism)}}</small>
      </td>
     </tr>
    </tbody></table>
   </section>
   <div v-else class="ev-world" :style="{width:graph.width+'px',height:graph.height+'px',transform:'translate('+view.x+'px,'+view.y+'px) scale('+view.k+')'}">
    <div v-for="(row,i) in graph.rows||[]" :key="row.id" class="lh-band" :class="{odd:i%2}" :style="{top:row.top+'px',height:row.bottom-row.top+'px'}"/>
    <FlowLinks :links="links" :width="graph.width" :height="graph.height"/>
    <button v-for="n in graph.nodes" :key="n.id" class="ev-node" :class="['ev-'+n.kind,'t-'+n.tone,{dim:focusId?!lit.has(n.id)&&focusId!==n.id:active&&n.trial&&active!==n.trial.id,spot:n.id===current?.id||n.id===selected}]"
       :data-id="n.id" :style="{'--tone':colors[n.tone],left:n.x+'px',top:n.y+'px',width:n.width+'px',height:n.height+'px'}"
       :title="n.title" :aria-label="[n.label,n.title,n.caption].filter(Boolean).join(' · ')" @mouseenter="hover=n.id" @mouseleave="hover=''" @focus="reveal(n,$event)" @click="selected=n.id">
     <template v-if="n.kind==='hub'">
      <ApartmentOutlined class="lh-mark"/><strong>Evidence Hub</strong><b>{{primary(n.title)}}</b><small>{{primary(n.caption)}}</small>
     </template>
     <template v-else-if="n.kind==='revision'"><ArrowLeftOutlined/>{{primary(n.title)}}</template>
     <template v-else-if="n.kind==='observation'&&facts.length">
      <span class="ev-kicker"><FundOutlined/>{{primary(n.label)}}</span>
      <span v-for="fact in facts" :key="fact.label" class="fact"><span class="clip">{{primary(fact.label)}}</span><b>{{fact.value}}</b></span>
     </template>
     <template v-else>
      <span class="ev-kicker"><component :is="icon(n)"/>{{primary(n.label)}}</span>
      <strong :class="{prose:!!graph.rows&&!n.caption}"><MathLabel :text="verdictTitle(n)"/></strong>
      <small v-if="n.kind==='probe'&&n.trial?.inquiry?.site" class="probe-site">{{n.trial.inquiry.site}}</small>
      <small v-if="n.caption">{{primary(n.caption)}}</small>
      <span v-if="n.kind==='audit'&&n.trial?.audit?.checks?.length" class="ev-checks"><i v-for="c of n.trial.audit.checks" :key="c.name" :class="{pass:c.passed}" :title="c.name+' · '+c.detail"/></span>
      <span v-if="n.kind==='audit'&&n.trial?.id===run.lab?.selected" class="lh-selected">{{primary(t('选中','Chosen','Retenu'))}}</span>
     </template>
    </button>
    <div class="ev-wait" v-if="!trials.length"><InfoCircleOutlined class="ev-prep"/><MathLabel :text="run.summary"/></div>
   </div>
  </div>
  <footer v-if="current" class="story">
   <div class="row">
    <Button :disabled="tour===0" @click="guide(tour-1)" :aria-label="t('上一步','Previous','Précédent')"><LeftOutlined/></Button>
    <span>{{tour+1}} / {{graph.nodes.length}}</span>
    <Button :disabled="tour===graph.nodes.length-1" @click="guide(tour+1)" :aria-label="t('下一步','Next','Suivant')"><RightOutlined/></Button>
   </div>
   <button class="read-note" @click="selected=current.id"><b><MathLabel :text="current.title"/> <ArrowRightOutlined/></b><MathLabel :text="describe(current)"/></button>
   <Button type="text" @click="guide(-1)" :aria-label="t('结束读图','Finish','Quitter')"><CloseOutlined/></Button>
  </footer>
  <footer v-else class="ev-key">
   <span v-for="[c,label] in [[colors.blue,t('研究路径','Research','Recherche')],[colors.violet,t('迁移与修订','Adaptation','Adaptation')],[colors.green,t('支持','Supported','Soutien')],[colors.amber,t('未决','Unresolved','Indéterminé')],[colors.red,t('受限或无效','Limited or invalid','Limité ou invalide')]]" :key="c"><i :style="{background:c}"/>{{label}}</span>
   <span class="ev-tips">{{many?t('滚轮浏览 · Ctrl + 滚轮缩放','Scroll to browse · Ctrl + scroll to zoom','Défiler · Ctrl + molette pour zoomer'):t('拖动平移 · 滚轮缩放','Drag to pan · Scroll to zoom','Glisser ou zoomer')}}</span>
  </footer>
 </section>
 <section v-if="run.torch_project&&!full&&!compare&&tour<0" class="lh-project">
  <ProjectLink :project="run.torch_project" :model="run.lab?.takeover" :plan="focus?.plan"
   @open="emit('visit','project',focus?.id)"/>
  <div v-if="focus" class="panel ol-body">
   <div class="row">
    <h3>{{focus.id}} · <MathLabel :text="focus.plan.title"/></h3>
    <span class="ol-verdict" :class="tone(focus.audit)">{{verdict(focus.audit)}}</span>
    <div class="grow"/>
    <Button v-if="focus.attempts.length" size="small" @click="emit('visit','code',focus.from||focus.id)"><CodeOutlined/>{{t('算法代码','Algorithm code','Algorithme')}}</Button>
    <Button size="small" v-if="focus.audit" @click="emit('visit','evidence',focus.id)">{{t('核对证据','View evidence','Voir les preuves')}}<ArrowRightOutlined/></Button>
   </div>
   <ProbeTransfer v-if="focusedInquiry" :inquiry="focusedInquiry" :plan="focus.plan"/>
   <Article class="lh-summary" :content="focus.audit?.summary||focus.state"/>
  </div>
 </section>
 <Drawer :open="!!detail" :title="detail?.label||detail?.title" :width="detail&&['observation','workspace','dynamics','memory','patch'].includes(detail.kind)?'min(1060px, 86vw)':570" @close="selected=''">
  <section v-if="detail" :key="detail.id" class="lh-detail">
   <h2 v-if="detail.title!==detail.body&&!['observation','probe','workspace','dynamics','memory','patch'].includes(detail.kind)"><MathLabel :text="detail.title"/></h2>
   <StudyBrief v-if="detail.kind==='task'" :run="run"/>
   <template v-else-if="detail.kind==='patch'">
    <Localization v-if="localizationOf(run,detail.trial)" :probe="localizationOf(run,detail.trial)!"/>
    <template v-for="(w,i) in detail.trial?.inquiry?.workspace" :key="i">
     <template v-if="patchResult(w)">
      <Article :content="w.question"/>
      <PatchEvidence :result="patchResult(w)!"/>
     </template>
    </template>
   </template>
   <ScienceDesk @knowledge="emit('knowledge',$event)" v-else-if="['workspace','memory'].includes(detail.kind)&&detail.trial?.inquiry" :trial="detail.trial" :inquiry="detail.trial.inquiry" @visit="(v,id,m)=>emit('visit',v,id,m)"/>
   <ForkChart v-else-if="detail.kind==='dynamics'&&detail.trial?.inquiry?.dynamics" :trial="detail.trial.id" :data="detail.trial.inquiry.dynamics" :inquiry="detail.trial.inquiry"/>
   <ProbeReport v-else-if="detail.kind==='probe'&&detail.trial?.inquiry" :inquiry="detail.trial.inquiry" :trial="detail.trial.id" :plan="detail.trial.plan" @knowledge="emit('knowledge',$event)"/>
   <template v-else>
    <h3 v-if="detail.kind==='observation'">{{t('Agent 引用的观测','Agent’s cited observations','Observations citées')}}</h3>
    <Article :content="describe(detail)" :formula="detail.kind==='method'"/>
   </template>
   <template v-if="decision&&['audit','result','reflection','decision'].includes(detail.kind)">
    <EvidencePair :effect="decision.effect" :mechanism="decision.mechanism"/>
    <Article v-if="decision.reason&&decision.reason!==detail.body" :content="decision.reason"/>
   </template>
   <template v-if="detail.hypothesis">
    <small>{{detail.caption}} · {{detail.hypothesis.site}}</small>
    <h3>{{t('竞争解释','Alternative','Alternative')}}</h3><Article :content="detail.hypothesis.alternative"/>
    <h3>{{t('预测','Prediction','Prédiction')}}</h3><Article :content="detail.hypothesis.prediction"/>
    <h3>{{t('证伪条件','Falsifier','Réfutation')}}</h3><Article :content="detail.hypothesis.falsifier"/>
    <p v-if="detail.hypothesis.parents?.length">{{t('已记录前驱','Recorded parents','Origines enregistrées')}} · {{detail.hypothesis.parents.join(' · ')}}</p>
   </template>
   <div v-if="detail.hypothesis?.evidence?.length&&detail.trial?.inquiry">
    <h3>{{t('引用的观测','Cited observations','Observations citées')}}</h3>
    <div class="citation" v-for="c in citations(detail.trial.inquiry,detail.hypothesis)" :key="c.index"><small>#{{c.index}}</small><Article v-if="c.value" :content="c.value"/></div>
   </div>
   <template v-if="!detail.hypothesis&&detail.kind==='cause' &&detail.trial?.inquiry">
    <details v-if="detail.trial.inquiry.initial_diagnosis&&detail.trial.inquiry.initial_diagnosis!==detail.trial.inquiry.diagnosis">
     <summary>{{t('复核前初稿 · 仅作追溯','Prior draft · history only','Avant révision · historique')}}</summary>
     <Article :content="detail.trial.inquiry.initial_diagnosis"/>
    </details>
    <h3>{{t('证伪条件','Falsifier','Réfutation')}}</h3><Article :content="detail.trial.inquiry.falsifier"/>
    <h3>{{t('Agent 引用的观测','Agent’s cited observations','Observations citées')}}</h3>
    <Article v-for="(e,i) in detail.trial.inquiry.evidence" :key="i" :content="e"/>
   </template>
   <ProbeTransfer v-if="detail.trial?.inquiry&&['hypothesis','control','unit','fusion','forecast','experiment','audit','reflection'].includes(detail.kind)" :inquiry="detail.trial.inquiry" :plan="detail.trial.plan"/>
   <template v-if="detail.kind==='control'&&detail.trial?.inquiry&&detail.body!==detail.trial.plan.control">
    <h3>{{t('干预方案中的对照','Intervention control','Témoin de l’intervention')}}</h3>
    <Article :content="detail.trial.plan.control"/>
   </template>
   <FitSignals v-if="signals&&detail.kind==='observation'" :data="signals" :site="detail.trial?.plan.site" :curve="run.lab?.takeover?.train_curve"/>
   <nav class="lh-near" v-if="relation.parents.length||relation.children.length">
    <div v-for="key in (['parents','children'] as const)" v-show="relation[key].length" :key="key">
     <h3>{{key==='parents'?t('依据来自','Inputs','Origines'):t('用于','Leads to','Suites')}} · {{relation[key].length}}</h3>
     <button v-for="n in relation[key]" :key="n.id" :title="n.title" @click="openNeighbor(n)">
      <component :is="icon(n)" :style="{color:colors[n.tone]}"/>
      <b>{{n.label||n.title}}</b><span class="clip">{{n.title===n.label||!n.label?'':n.title}}</span><RightOutlined/>
     </button>
    </div>
   </nav>
   <ProjectLink v-if="run.torch_project&&!graph.rows" :project="run.torch_project" :model="run.lab?.takeover"
    :plan="detail.trial?.plan" @open="emit('visit','project',detail.trial?.id)"/>
   <template v-if="detail.trial?.plan.invention&&['experiment','method','direction'].includes(detail.kind)">
    <h3>{{t('算法增量','Algorithmic contribution','Apport algorithmique')}}</h3>
    <Article :content="detail.trial.plan.invention"/>
   </template>
   <Button v-if="detail.kind==='hub'&&trials.length>1" @click="selected='';compare=true"><BarChartOutlined/>{{t('轮次对比','Compare','Comparer')}}</Button>
   <template v-if="detail.trial">
    <template v-if="detail.unit">
     <button v-for="id in [detail.unit.unit_id,detail.unit.method_id].filter(Boolean)" :key="id" class="lh-ref" @click="emit('knowledge',id)">
      <span>{{id}}</span> <b>{{id===detail.unit.unit_id?detail.unit.unit_title:detail.unit.method_title}}</b><ArrowRightOutlined/>
     </button>
     <button v-for="id in new Set(detail.trial.task_study?.sources.filter(s=>s.id===detail?.unit?.unit_id).flatMap(s=>s.method?[s.method]:[]))" :key="id" class="lh-ref" @click="emit('knowledge',id)">
      <span>{{id}}</span><b>{{t('查看数学方法','Inspect method','Voir la méthode')}}</b><ArrowRightOutlined/>
     </button>
    </template>
    <template v-else-if="detail.kind==='unit'||detail.kind==='method'">
     <h3>{{t('在本研究中的应用','Adaptation','Adaptation')}}</h3><Article :content="detail.trial.plan.adaptation"/>
     <Button @click="emit('knowledge',detail.kind==='unit'?detail.trial.plan.unit_id:detail.trial.plan.method_id)"><BookOutlined/>{{t('查看知识条目','Open source','Consulter la fiche')}}</Button>
    </template>
    <template v-if="detail.kind==='hypothesis'||detail.kind==='revision'">
     <h3>{{t('预期结果','Prediction','Prédiction')}}</h3><Article :content="detail.trial.plan.prediction"/>
     <h3>{{t('竞争解释','Alternative','Hypothèse concurrente')}}</h3><Article :content="detail.trial.plan.alternative"/>
    </template>
    <template v-if="['audit','trial','result'].includes(detail.kind)&&detail.trial.audit">
     <h3>{{grade(detail.trial.audit)}}</h3>
     <div class="ol-run"><Scores :trial="detail.trial"/></div>
    </template>
    <div class="row">
     <Button v-if="graph.rows" @click="emit('visit','visual',detail.trial.id,run.lab?.kind==='taskbench'?(detail.kind==='patch'?'localization':'effects'):detail.kind==='patch'?'workspace':['probe','forecast','control','fusion'].includes(detail.kind)?'probe':'diagnosis')"><DotChartOutlined/>{{t('可视化实验室','Visual lab','Visualisation')}}</Button>
     <Button @click="emit('visit','design',detail.trial.id)">{{t('研究设计','Design','Conception')}}</Button>
     <Button @click="emit('visit','code',detail.trial.from||detail.trial.id)">{{t('实验沙箱','Sandbox','Bac à sable')}}</Button>
     <Button type="primary" v-if="detail.trial.audit" @click="emit('visit','evidence',detail.trial.id)">{{t('研究结果','Results','Résultats')}}<ArrowRightOutlined/></Button>
    </div>
   </template>
  </section>
 </Drawer>
</template>
<style scoped src="../evidence/hub.css"></style>
<style scoped>
.citation{display:flex;align-items:baseline;gap:10px;margin-top:8px;color:var(--text)}
.citation small{color:var(--muted)}
.ol-hub .ev-map{height:clamp(410px,calc(100dvh - 426px),880px)}
.ol-hub .ev-map.ev-compact{height:325px}
.ol-hub.ev-full .ev-map{height:auto}
.ol-hub.lh-rich:not(.ev-full) .ev-map{height:clamp(450px,calc(100dvh - 375px),960px)}
.lh-band{position:absolute;left:-12px;right:-12px;pointer-events:none;border-radius:18px}
.lh-band.odd{background:#e8effb73}
.lh-rich .ev-node{overflow:hidden;line-height:1.35;gap:3px;padding:6px 13px}
.lh-rich .ev-node .ev-kicker{flex:none;color:var(--muted);font-weight:550;max-width:100%;height:20px;overflow:hidden;white-space:nowrap}
.lh-rich .ev-node.ev-task .ev-kicker{color:#bbd5ff}
.lh-rich .ev-node strong.prose{font-size:15px;line-height:1.45;white-space:normal;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow-wrap:anywhere}
.lh-rich .ev-node.ev-hypotheses strong,.lh-rich .ev-node.ev-cause strong:not(.prose),.lh-rich .ev-node.ev-memory strong,.lh-rich .ev-node.ev-workspace strong,.lh-rich .ev-node.ev-unit strong,.lh-rich .ev-node.ev-hypothesis strong{white-space:normal;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow-wrap:anywhere}
.lh-rich .ev-node.ev-task strong.prose{color:white;-webkit-line-clamp:2}
.lh-rich :is(.ev-fusion,.ev-control,.ev-unit){border-color:#d1c8f5}
.lh-rich :is(.ev-fusion,.ev-control,.ev-unit,.ev-reflection) .ev-kicker{color:#7056bc}
.lh-rich .ev-node.ev-cause,.lh-rich .ev-node.ev-hypothesis{background:linear-gradient(145deg,white,var(--soft));border-color:color-mix(in srgb,var(--accent) 36%,white)}
.lh-rich :is(.ev-cause,.ev-hypothesis,.ev-forecast) .ev-kicker{color:var(--tint)}
.lh-rich .ev-node.ev-dynamics,.lh-rich .ev-node.ev-probe,.lh-rich .ev-node.ev-observation,.lh-rich .ev-node.ev-patch{background:#f2fbfc;border-color:#aad8dd}
.lh-detail .pair{margin:15px 0}
.lh-rich .ev-decision{border-color:color-mix(in srgb,var(--tone) 45%,white);background:color-mix(in srgb,var(--tone) 7%,white)}
.lh-rich .ev-decision strong{color:color-mix(in srgb,var(--tone) 65%,#142338)}
.lh-rich .ev-node.ev-patch strong{white-space:normal;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow-wrap:anywhere}
.lh-rich :is(.ev-probe,.ev-observation,.ev-dynamics) .ev-kicker,.lh-rich .ev-node .fact b{color:#076e76}
.lh-rich .ev-node .fact{width:100%;font-size:13px;display:flex;align-items:center;justify-content:space-between;gap:6px;color:#456475}
.lh-rich .ev-node .fact b{font-size:13px;line-height:1.3;letter-spacing:-.02em}
.lh-rich .ev-node.spot{outline-width:2px}
.lh-rich .ev-node :deep(.katex){font-size:1em;white-space:normal}
.lh-rich .ev-node.dim{opacity:.55}
.ol-hub .ev-map.ev-overview{overflow:auto;max-height:none}
.ol-hub .ev-node strong{font-size:16px;max-width:100%;line-height:1.37}
.ol-hub :is(.ev-task,.ev-hypothesis) strong{white-space:normal;display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2}
.ol-hub :is(.ev-unit,.ev-method){gap:1px}
.ol-hub :is(.ev-unit,.ev-method) strong{font-size:15px}
.ev-unit .ev-kicker{color:#007b80}.ev-method .ev-kicker{color:#7155bc}
.ol-hub .ev-node small{max-width:100%;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ol-hub .ev-node .lh-mark{color:#fff;font-size:29px;margin-bottom:2px}
.lh-selected{position:absolute;top:11px;right:12px;color:#007561;font-weight:600;font-size:12px}
.lh-detail>h2{font-size:18px;margin-bottom:12px}
.lh-detail{overflow-wrap:anywhere}
.lh-detail details{margin:12px 0;color:var(--text)}
.lh-detail summary{color:var(--tint);cursor:pointer;font-size:13px}
.lh-rich .ev-node small.probe-site{color:#126e76;font-size:12px}
.lh-rich .ev-node.ev-hypothesis.t-gray{background:#f6f8fc;border-color:#bfcee2}
.lh-rich .ev-node.ev-hypothesis.t-gray .ev-kicker{color:#536a89}
.lh-compare .transfer{max-width:32em;min-width:13em}
.lh-near{display:grid;gap:14px;margin:20px 0}
.lh-near>div{min-width:0}
.lh-near h3{font-size:13px;color:var(--muted);margin-bottom:5px}
.lh-near button{display:grid;grid-template-columns:19px minmax(auto,42%) minmax(0,1fr) 16px;align-items:center;width:100%;gap:8px;font-size:13px;padding:8px 10px;border-radius:5px;color:var(--muted);background:var(--canvas)}
.lh-near button+button{margin-top:4px}
.lh-near button:hover{color:var(--accent);background:var(--soft)}
.lh-near b{font-weight:550}
.lh-ref{display:flex;gap:10px;align-items:center;width:100%;padding:10px 4px;color:var(--accent);border-bottom:1px solid var(--line)}
.lh-ref b{font-weight:500}
.lh-ref:hover b{color:var(--accent)}
.lh-ref .anticon{margin-left:auto}
.lh-detail>h3{font-size:14px;margin:22px 0 8px;color:var(--muted)}
.lh-detail>.row,.lh-detail>.ant-btn{margin-top:18px;flex-wrap:wrap}
.lh-project{margin-top:16px}
.lh-project .row{flex-wrap:wrap;overflow-wrap:anywhere}
.lh-summary{display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:3;overflow:hidden;margin-top:8px;font-size:14px}
.lh-compare{padding:var(--pad)}
.lh-compare p{color:var(--muted);font-size:13px;margin-bottom:14px}
.lh-compare table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;line-height:1.65}
.lh-compare td,.lh-compare th{padding:14px 12px;text-align:left;border-bottom:1px solid var(--line)}
.lh-compare th{color:var(--muted);font-size:13px;font-weight:500;background:var(--canvas)}
.lh-compare small{color:var(--muted)}
.lh-compare .ol-verdict{gap:6px}
</style>
