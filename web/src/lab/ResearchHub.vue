<script setup lang="ts">
import MathLabel from '../components/MathLabel.vue'
import {computed,nextTick,ref,watch} from 'vue'
import {Button,Drawer,Empty,Select} from 'ant-design-vue'
import {AimOutlined,ArrowRightOutlined,BranchesOutlined,ExpandOutlined,CompressOutlined,MinusOutlined,PlusOutlined,ReadOutlined,FunctionOutlined,SearchOutlined,AuditOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import EvidenceReadings from './EvidenceReadings.vue'
import StudyProposal from '../projects/StudyProposal.vue'
import DecisionRecord from '../projects/DecisionRecord.vue'
import ResearchTrail from '../projects/ResearchTrail.vue'
import {chosenStep,decisionFor,validationLabel} from '../projects/hub'
import {designNote} from '../projects/studyResults'
import RunScore from '../projects/RunScore.vue'
import MethodDetails from './MethodDetails.vue'
import PretrainedBaseline from '../projects/PretrainedBaseline.vue'
import EvidenceOverview from '../projects/EvidenceOverview.vue'
import PerformanceSignal from '../projects/PerformanceSignal.vue'
import InterventionSignal from '../projects/InterventionSignal.vue'
import ModelReview from '../projects/ModelReview.vue'
import ControlRehearsals from '../projects/ControlRehearsals.vue'
import FlowLinks from '../components/FlowLinks.vue'
import {useHubFrame} from '../evidence/viewport'
import Article from '../components/Article.vue'
import {color,decisionLanes,headings,inquiryLanes,registeredLanes,lanes,layout,neighborhood,researchGraph,type Point} from './researchGraph'
import TrialDetail from '../projects/TrialDetail.vue'
import FitProfile from '../projects/FitProfile.vue'
import {directionRows,replications,trialProfile} from '../projects/benchmark'
import DirectionReview from '../projects/DirectionReview.vue'
import MathReview from '../projects/MathReview.vue'
import {checkLabel,mathReview} from '../projects/mathReview'
import TrainingReview from '../projects/TrainingReview.vue'
import ResearchInsights from '../projects/ResearchInsights.vue'
import GainForecast from '../projects/GainForecast.vue'
import SeedReview from '../projects/SeedReview.vue'
import {researchInsights} from '../projects/insights'
import {stage,statusText,evidenceLabel,type Study} from '../projects/model'
const props=defineProps<{study:Study,selection?:string}>()
const emit=defineEmits<{visit:[view:string,id?:string],knowledge:[key:string]}>()
const root=ref<HTMLElement>(),width=ref(1040),zoom=ref(1),expanded=ref(false),focused=ref(false)
const detail=ref<HTMLElement>()
const availableHeight=ref(Infinity)
const key=ref(''),hover=ref(''),show=ref(false)
const graph=computed(()=>researchGraph(props.study))
const math=computed(()=>props.study.retired?undefined:mathReview(props.study.benchmark?.inquiry))
const reviewLabel=computed(()=>t('推导与反证','Derivation checks','Vérifications'))
const insights=computed(()=>props.study.retired?undefined:researchInsights(props.study.benchmark))
const seeds=computed(()=>replications(props.study.benchmark))
const current=computed(()=>graph.value.index.get(key.value))
const profile=computed(()=>{
 const b=props.study.benchmark,q=b?.inquiry
 if(!q)return
 if(current.value?.trial)return trialProfile(q,current.value.trial)
 const selected=b?.prospective?.choice??q.selection?.id
 if(!selected)return q.profile
 const trial=q.trials.find(item=>item.id===selected)
 return trial&&trialProfile(q,trial)
})
const active=computed(()=>graph.value.index.has(hover.value)?hover.value:current.value?.id||'')
const view=computed(()=>layout(graph.value,width.value,current.value?.id||'',focused.value&&!!current.value,availableHeight.value))
const lines=computed(()=>!hover.value?view.value.links:layout(graph.value,width.value,active.value,false,availableHeight.value).links)
const links=computed(()=>neighborhood(graph.value,active.value))
const adj=computed(()=>neighborhood(graph.value,key.value))
const names=computed(()=>headings(graph.value.inquiry,graph.value.hasHub))
const future=computed(()=>(graph.value.hasHub?decisionLanes:props.study.study_results?registeredLanes:graph.value.inquiry?inquiryLanes:lanes).filter(l=>l!=='O'&&!view.value.columns.some(c=>c.lane===l)))
const latest=computed(()=>!props.study.retired&&props.study.hub?.decisions.at(-1))
const decision=computed(()=>current.value?.decision??decisionFor(props.study,key.value))
const icons=computed(()=>({O:'experiment_design',H:'hypothesis',K:'experiment_design',E:'experiment_design',D:'bounded_intervention',I:'evidence_audit',F:'evidence_audit'}))
const description=(n:Point)=>n.decision?[n.title,n.reading,n.decision.reason,n.decision.rationale].filter(Boolean).join(' · ')
 :n.source?[n.title,n.source.unit,n.source.method,...n.source.checks.map(k=>k.id)].join(' · ')
 :n.math?[n.title,...n.math.checks.map(c=>checkLabel(c.status)),...n.math.leads.map(l=>l.id)].join(' · ')
 :n.signal&&n.evidence
 ?[n.signal.status,n.signal.gainLabel,n.signal.effect+n.signal.unit,n.signal.interval,evidenceLabel(n.evidence)].join(' · ')
 :n.intervention?[n.intervention.status,n.intervention.metric,n.intervention.effect,n.intervention.interval,n.intervention.baseline+' → '+n.intervention.candidate].join(' · '):n.title
const formats=computed(()=>graph.value.nodes.map(n=>({value:n.id,label:n.id+' · '+description(n)})))
const observation=computed(()=>props.study.grounding?.observations?.filter(o=>current.value?.hypothesis?.observations?.includes(o.id))??[])
const methods=computed(()=>props.study.routes?.filter(r=>r.hypothesis===key.value||r.id===current.value?.evidence?.route)??[])
const prerequisites=computed(()=>current.value?.source?.checks??props.study.prerequisites?.filter(k=>k.hypothesis===key.value)??[])
const evaluation=computed(()=>props.study.evaluations.find(e=>e.id===key.value))
const proposal=computed(()=>props.study.study_results?.trials.find(d=>d.id===key.value))
const details=computed(()=>{
 const n=current.value,h=n?.hypothesis,e=n?.evidence,d=n?.direction
 return [
  [t('观测结果','Finding','Observation'),n?.observation?.finding],
  [t('命令记录的设备','Device reported by the command','Appareil indiqué par la commande'),n?.observation?.device],
  [t('观测位置','Site','Emplacement'),n?.site],
  [t('估计目标','Estimand','Quantité cible'),h?.estimand],
  [t('可检验预测','Prediction','Prédiction'),h?.prediction],
  [t('反证条件','Falsifier','Critère de réfutation'),h?.falsifier],
  [t('检验协议','Protocol','Protocole'),e?.protocol],
  [t('预期变化','Predicted change','Changement prévu'),d?.predicted_change],
  [t('配对对照','Matched control','Témoin apparié'),d?.control],
  [t('停止条件','Stopping rule','Critère d’arrêt'),d?.stop],
  [t('适用范围','Scope','Portée'),d?.scope],
  [t('保持不变','Invariants','Invariants'),d?.invariants?.join(' · ')]
 ].filter(row=>!!row[1])
})
function center(id=key.value){
 const el=root.value,n=view.value.boxes.find(b=>b.n.id===id)
 if(!el||!n)return
 el.scrollLeft=(n.x+n.w/2)*zoom.value-el.clientWidth/2
 el.scrollTop=(n.y+n.h/2)*zoom.value-el.clientHeight/2
}
function inspect(n:Point,open=true){
 const changing=show.value&&open
 key.value=n.id
 hover.value=''
 show.value=open
 nextTick(()=>{
  center(n.id)
  if(changing&&detail.value){
   detail.value.parentElement?.scrollTo(0,0)
   detail.value.focus({preventScroll:true})
  }
 })
}
function choose(id:string){
 const n=graph.value.index.get(id)
 if(n){focused.value=false;inspect(n)}
}
function clear(){
 key.value=hover.value=''
 show.value=focused.value=false
 zoom.value=1
 root.value?.scrollTo(0,0)
}
function isolate(){
 focused.value=!focused.value
 show.value=false
 hover.value=''
 nextTick(()=>center())
}
function scale(delta:number){
 zoom.value=Math.max(.6,Math.min(1.6,Math.round((zoom.value+delta)*10)/10))
 nextTick(()=>center())
}
function exit(e:KeyboardEvent){
 if(e.key!=='Escape'||e.defaultPrevented)return
 if(show.value)show.value=false
 else expanded.value=false
}
useHubFrame(root,size=>{
 width.value=Math.floor(size.width)
 availableHeight.value=Math.floor(size.height)||Infinity
},exit)
watch(()=>graph.value.index.get(props.selection||'')?.id,id=>{if(id)choose(id)},{immediate:true})
</script>
<template>
 <EvidenceOverview v-if="!study.study_results" :study="study" @open="choose"/>
 <section class="panel research-hub" :class="{expanded}">
  <ResearchTrail v-if="study.research?.kernel===2&&!study.retired" :run="study.id" :record="study.research"/>
  <ResearchInsights v-if="insights&&!expanded" compact :insights="insights" @open="choose"/>
  <FitProfile v-if="graph.inquiry&&profile" class="hub-profile" :profile="profile" :classes="study.benchmark?.classes"/>
  <header class="box-head row" v-if="graph.nodes.length">
   <Select :value="current?.id" show-search option-filter-prop="label" allow-clear :options="formats" :placeholder="t('定位节点或关键词','Find a node or keyword','Rechercher un nœud')" :aria-label="t('定位节点','Find node','Rechercher')" @change="v=>v?choose(String(v)):clear()">
    <template #suffixIcon><SearchOutlined/></template>
   </Select>
   <Button v-if="current" :type="focused?'primary':'default'" @click="isolate"><AimOutlined/>{{focused?t('全部分支','All branches','Toutes les branches'):t('聚焦分支','Focus branch','Isoler la branche')}}</Button>
   <Button v-if="math" type="text" :aria-label="reviewLabel" :title="reviewLabel" @click="emit('visit','evidence','math')"><FunctionOutlined/><span v-if="!current">{{reviewLabel}}</span></Button>
   <div class="grow"/>
   <button class="last-decision" v-if="latest&&!current" @click="choose(latest.id)" :title="description(graph.index.get(latest.id)!)">
    <BranchesOutlined/><span class="latest">{{t('最新决策','Latest decision','Dernière décision')}}</span><b>{{latest.id}}</b><span class="clip">{{chosenStep(latest)}}</span><ArrowRightOutlined/>
   </button>
   <Button v-if="current" type="text" @click="show=true"><ReadOutlined/>{{current.id}}</Button>
   <div v-if="graph.nodes.length" class="scale row">
    <Button type="text" :disabled="zoom<=.6" :aria-label="t('缩小','Zoom out','Réduire')" @click="scale(-.1)"><MinusOutlined/></Button>
    <button @click="clear" :title="t('重置视图','Reset view','Réinitialiser la vue')">{{Math.round(zoom*100)}}%</button>
    <Button type="text" :disabled="zoom>=1.6" :aria-label="t('放大','Zoom in','Agrandir')" @click="scale(.1)"><PlusOutlined/></Button>
    <Button type="text" :aria-label="t('切换全屏','Toggle full screen','Plein écran')" @click="expanded=!expanded"><CompressOutlined v-if="expanded"/><ExpandOutlined v-else/></Button>
   </div>
  </header>
  <div class="board" ref="root" v-show="graph.nodes.length" tabindex="0">
   <div :style="{width:view.width*zoom+'px',height:view.height*zoom+'px',overflow:'clip'}">
    <div class="matrix" :class="{slim:view.w<184,narrow:view.w<145}" :style="{width:view.width+'px',height:view.height+'px',transform:'scale('+zoom+')'}">
     <div v-for="{lane,x,nodes} in view.columns" :key="lane" class="lane" :style="{left:x+'px',width:view.w+'px','--hue':color[lane]}">
      <div><ReadOutlined v-if="lane==='K'" class="symbol"/><AuditOutlined v-else-if="lane==='E'" class="symbol"/><img v-else :src="'/icons/icon_'+icons[lane]+'.png'" alt=""/><span :title="names[lane]">{{names[lane]}}</span><strong>{{nodes.length}}</strong></div>
      <span v-if="!nodes.length" class="empty-lane">{{t('暂无记录','No records','Aucun élément')}}</span>
     </div>
     <FlowLinks :width="view.width" :height="view.height" :links="focused?view.links:lines"/>
     <button v-for="{n,x,y,w,h,paired} in view.boxes" :key="n.id" :title="description(n)" class="point" :data-node="n.id"
       :aria-pressed="current?.id===n.id" :class="{paired,tight:h<110,dense:h<90,brief:h<78,smallest:h<42,decision:!!n.decision,benchmark:n.lane==='F',signal:n.signal||n.intervention,supported:n.signalStatus==='supported'||n.intervention?.positive,observation:!!n.observation&&n.title!==n.observation.finding,near:active&&links.all.has(n.id),dimmed:active&&!links.all.has(n.id)&&!focused}"
      :style="{left:x+'px',top:y+'px',width:w+'px',height:h+'px','--hue':color[n.lane]}"
      @mouseenter="hover=n.id" @mouseleave="hover=''" @click="inspect(n)">
      <template v-if="paired">
       <div><strong>{{n.id}}</strong><span class="clip">{{n.decision?n.decision.hypothesis:n.status}}</span></div>
       <b class="clip" :title="n.decision?n.title:n.reading||n.title">{{n.decision?n.title:n.reading||n.title}}</b>
      </template>
      <template v-else-if="n.source&&h<59">
       <div><strong>{{n.id}}</strong><span class="clip">{{n.reading||n.status}}</span></div>
       <b class="compact"><MathLabel :text="n.title"/></b>
      </template>
      <template v-else-if="n.trial">
       <div><strong>{{n.id}}</strong><FunctionOutlined v-if="n.math" class="math-icon"/><span class="clip">{{n.status}}</span></div>
       <b class="compact"><MathLabel :text="n.title"/></b>
       <small class="clip">{{n.selectedTrial?t('已选','Selected','Retenu')+' · ':''}}{{n.reading}}</small>
      </template>
      <template v-else-if="n.intervention">
       <div><strong>{{n.id}}</strong><span class="clip">{{n.intervention.status}}</span></div>
       <div class="estimate"><b class="clip">{{n.intervention.metric}}</b><span class="clip">{{n.intervention.short}}</span></div>
       <div class="attribution"><span class="clip">{{n.intervention.interval}}</span></div>
      </template>
      <template v-else-if="n.signal&&n.evidence">
       <div><strong>{{n.id}}</strong><span class="clip">{{n.signal.status}}</span></div>
       <div class="estimate">
        <b class="clip">{{n.signal.gainLabel}}</b>
        <span class="clip">{{n.signal.effect}}{{n.signal.unit}}</span>
       </div>
       <div class="attribution"><span class="clip">{{evidenceLabel(n.evidence)}}</span><span v-if="n.evidence.n!=null">n = {{n.evidence.n}}</span></div>
      </template>
      <template v-else>
       <div><strong>{{n.id}}</strong><span class="clip">{{n.status}}<template v-if="n.evidence?.validity&&n.evidence.validity!=='V'"> · {{evidenceLabel(n.evidence)}}</template></span></div>
       <b :class="{compact:!!n.reading}"><MathLabel :text="n.title"/></b>
       <span v-if="n.observation&&n.title!==n.observation.finding" class="snippet clip-two"><MathLabel :text="n.observation.finding"/></span>
       <small class="clip" v-if="n.reading">{{n.reading}}</small>
      </template>
     </button>
    </div>
   </div>
  </div>
  <div v-if="!graph.nodes.length" class="blank">
   <div v-if="!study.retired" class="lane-key">
    <div v-for="{lane} in view.columns" :key="lane">
     <img :src="'/icons/icon_'+icons[lane]+'.png'" alt=""/>
     <b>{{lane}} · {{names[lane]}}</b>
    </div>
   </div>
   <Empty :description="study.retired?t('已撤回，无正式证据。','Withdrawn. No formal evidence.','Étude retirée sans preuve formelle.'):t('尚无已登记的假设或证据。','No registered hypotheses or evidence yet.','Aucune hypothèse ni preuve enregistrée.')"/>
   <Button v-if="!study.retired&&study.evaluations.length" @click="emit('visit','evidence')">{{t('查看已有评测','View recorded evaluations','Voir les évaluations')}}</Button>
   <Button v-if="!study.retired&&study.grounding?.observations?.length" @click="emit('visit','visual')">{{t('已记录观测','Recorded observations','Observations')}} · {{study.grounding.observations.length}}</Button>
   <Button type="text" @click="emit('visit','design')">{{t('查看研究过程','View research process','Voir la démarche')}}<ArrowRightOutlined/></Button>
  </div>
  <footer v-else class="row note">
   <span>{{view.boxes.length}} {{t('个节点','nodes','nœuds')}} · {{view.links.length}} {{t('条连线','connections','connexions')}}</span><div class="grow"/>
   <span v-if="graph.hasHub">{{validationLabel(study)}}</span>
   <span v-else-if="study.study_results&&graph.nodes.some(n=>n.source)">{{designNote()}}</span>
   <span v-else-if="future.length">{{t('尚无记录','No records yet','Aucun élément')}} · {{future.map(k=>names[k]).join(' / ')}}</span>
   <span v-else>{{t('点击查看依据，聚焦后只保留上游来源与下游分支。','Select a node to inspect it. Focus shows its ancestors and descendants.','Sélectionnez un nœud pour examiner ses sources et ses suites.')}}</span>
  </footer>
 </section>
 <Drawer v-model:open="show" :width="'clamp(540px,44vw,760px)'">
  <template #title><span v-if="current" :style="{color:color[current.lane]}">{{current.id}} · {{current.decision?t('证据决策','Evidence decision','Décision scientifique'):names[current.lane]}}</span></template>
  <article v-if="current" ref="detail" tabindex="-1" class="hub-detail" :key="current.id">
   <div class="row">
    <b>{{current.decision?[current.decision.hypothesis,current.decision.trial,current.decision.evidence].filter((id,i,all)=>all.indexOf(id)===i).join(' · '):current.status}}</b>
    <div class="grow"/>
    <Button size="small" @click="isolate"><AimOutlined/>{{focused?t('全部分支','All branches','Toutes les branches'):t('聚焦分支','Focus branch','Isoler la branche')}}</Button>
   </div>
   <InterventionSignal v-if="current.intervention&&evaluation" :study="study" :evaluation="evaluation"/>
   <DecisionRecord v-if="decision&&!(study.study_results?.final&&evaluation?.stage==='target')" :decision="decision" :unit="study.study_results?.unit??''" :compact="!current.decision" @open="choose"/>
   <div v-if="current.decision" class="row decision-nav">
    <Button v-if="graph.index.has(current.decision.hypothesis)" @click="emit('visit','design',current.decision.hypothesis)">{{current.decision.hypothesis}} · {{t('研究过程','Research process','Démarche')}}</Button>
    <Button v-if="graph.index.has(current.decision.trial)" @click="emit('visit','evidence',study.study_results?current.decision.trial:current.decision.evidence)">{{current.decision.trial}} · {{t('查看测量','Measurements','Mesures')}} <ArrowRightOutlined/></Button>
    <Button v-if="current.decision.next_hypothesis&&current.decision.next_hypothesis!==current.decision.hypothesis&&graph.index.has(current.decision.next_hypothesis)" @click="choose(current.decision.next_hypothesis)">{{t('下一假设','Next hypothesis','Hypothèse suivante')}} · {{current.decision.next_hypothesis}}</Button>
   </div>
   <template v-else-if="current.intervention||current.evidence&&(current.signal||current.evidence.task_scores)">
    <PerformanceSignal v-if="current.evidence&&!current.intervention" :evidence="current.evidence"/>
    <details class="basis">
     <summary>{{t('原始检验记录','Original test record','Test d’origine')}}</summary>
     <Article :content="current.title"/>
    </details>
   </template>
   <template v-else-if="current.source">
    <section class="method-source">
     <h3><MathLabel :text="current.title"/></h3>
     <p v-if="current.source.paper" class="paper"><MathLabel :text="current.source.paper"/></p>
     <div class="row">
      <button v-for="id in [current.source.unit,current.source.method]" :key="id" class="text-link" @click="emit('knowledge',id)">
       {{id===current.source.unit?t('研究单元','Research unit','Unité de recherche'):t('方法卡','Method card','Fiche méthode')}} · {{id}} <ArrowRightOutlined/>
      </button>
     </div>
     <p v-if="current.source.sections?.length" class="note">{{t('已读章节','Sections read','Sections consultées')}} · {{current.source.sections.join(' · ')}}</p>
     <p class="note">{{designNote()}} {{t('机制是否成立仍需实验检验。','The mechanism still requires testing.','Le mécanisme reste à tester.')}}</p>
     <details v-if="current.source.premise||current.source.limit">
      <summary>{{t('原文前提与迁移限制','Assumptions and transfer limits','Hypothèses et limites de transfert')}}</summary>
      <Article v-if="current.source.premise" :content="current.source.premise"/>
      <Article v-if="current.source.limit" :content="current.source.limit"/>
     </details>
     <details v-for="(design,i) of current.source.designs" :key="i" :open="i===0&&!prerequisites.length">
      <summary>{{design.hypothesis}} · {{t('实验设计与推导','Design and derivation','Conception et dérivation')}}</summary>
      <Article v-if="design.derivation" :content="design.derivation"/>
      <h3 v-if="design.rival">{{t('竞争解释','Rival explanation','Explication concurrente')}}</h3>
      <Article v-if="design.rival" :content="design.rival"/>
      <h3 v-if="design.falsifier">{{t('反证条件','Falsifier','Critère de réfutation')}}</h3>
      <Article v-if="design.falsifier" :content="design.falsifier"/>
     </details>
    </section>
   </template>
   <template v-else-if="proposal&&study.study_results">
    <StudyProposal :trial="proposal" :results="study.study_results" :decision="decision" @knowledge="emit('knowledge',$event)"/>
    <Button @click="emit('visit','visual',proposal.id)">{{t('对比干预效果','Compare effects','Comparer les effets')}} <ArrowRightOutlined/></Button>
   </template>
   <template v-else-if="study.study_results?.final&&evaluation?.stage==='target'">
    <RunScore :results="study.study_results" :study="study" @decision="choose"/>
    <Button @click="emit('visit','evidence',current.id)">{{t('查看分项测量','View metric breakdown','Mesures détaillées')}} <ArrowRightOutlined/></Button>
    <Article :content="current.title"/>
   </template>
   <Article v-else :content="current.title"/>
   <TrainingReview v-if="current.probe" :trials="[current.probe]" compact/>
   <template v-if="current.trial&&study.benchmark">
    <MathReview v-if="current.math" :review="current.math" :trial="current.id" @open="choose"/>
    <TrainingReview v-if="current.trial.full_training" :trials="[current.trial]" compact/>
    <FitProfile v-if="profile" :profile="profile" :classes="study.benchmark.classes"/>
    <Button @click="emit('visit','evidence',current.id)">{{t('对比训练集内诊断','Compare training diagnostics','Comparer les diagnostics')}} <ArrowRightOutlined/></Button>
    <DirectionReview :rows="directionRows(study.benchmark,current.trial)" compact/>
    <TrialDetail :run-id="study.id" :benchmark="study.benchmark" :trial="current.trial" @knowledge="emit('knowledge',$event)"/>
   </template>
   <section v-if="study.benchmark&&(current.benchmark||!study.benchmark.inquiry&&current.id===study.benchmark.design?.hypothesis)">
    <template v-if="current.id==='F1'&&seeds">
     <SeedReview :review="seeds"/>
     <h3 v-if="insights?.review">{{t('开发种子','Development seed','Graine de développement')}} {{study.benchmark.seed}}</h3>
    </template>
    <GainForecast v-if="current.id==='F1'&&insights&&insights.review" :forecast="insights.forecast" :trial="insights.trial.id" :review="insights.review" :baseline="insights.trial.stats.baseline"/>
    <p class="note">{{t('F1 比较预测性能，不能单独验证机制。','F1 compares predictive performance. It cannot establish a mechanism on its own.','F1 compare les performances prédictives et ne suffit pas à établir un mécanisme.')}}</p>
    <Button @click="emit('visit','evidence','F1')">{{t('查看性能对比','View performance comparison','Voir la comparaison')}} <ArrowRightOutlined/></Button>
   </section>
   <PretrainedBaseline v-if="current.observation&&study.project.pretrained&&!study.retired" :model="study.project.pretrained"/>
   <p v-if="!decision&&current.evidence?.validity&&!current.signal&&!current.intervention" class="note">{{evidenceLabel(current.evidence)}}</p>
   <p v-if="!decision&&current.evidence?.gate!==undefined">{{current.evidence.gate?t('满足提出干预方向的证据条件。','Eligible for intervention design.','Conception d’une intervention permise.'):t('尚未满足提出干预方向的证据条件。','Insufficient evidence to propose an intervention.','Preuves insuffisantes pour proposer une intervention.')}}</p>
   <EvidenceReadings v-if="current.evidence&&!current.intervention&&!study.study_results" :evidence="current.evidence" :evaluation="evaluation"/>
   <ControlRehearsals v-if="current.hypothesis||current.evidence?.route" :study="study" :hypothesis="current.hypothesis?.id||current.evidence!.hypothesis" :route="current.evidence?.route"/>
   <Button v-if="current.signal" @click="emit('visit','evidence',current.id)">{{t('比较全部批次','Compare all panels','Comparer tous les lots')}} <ArrowRightOutlined/></Button>
   <ModelReview v-if="current.intervention&&evaluation?.analysis" class="basis" :content="evaluation.analysis"/>
   <section v-else-if="current.evidence?.analysis||evaluation?.analysis">
    <h3>{{t('独立分析','Independent analysis','Analyse indépendante')}}</h3>
    <Article :content="current.evidence?.analysis||evaluation?.analysis"/>
   </section>
   <section v-if="current.observation?.observation_type">
    <h3>{{t('观测配对','Observation pairing','Appariement')}}</h3>
    <p>{{current.observation.axes?.join(' × ')}} · [{{current.observation.shape?.join(' × ')}}] <span v-if="current.observation.paired_to"> · {{t('配对','Paired with','Apparié à')}} {{current.observation.paired_to}}</span></p>
    <p v-if="current.observation.observation_type==='torch'">{{t('调用序号','Call','Appel')}} {{current.observation.call}} · {{t('张量索引','Tensor index','Indice du tenseur')}} {{current.observation.slot}}</p>
    <p v-if="current.observation.unchanged&&current.observation.noop" class="note">{{t('挂载观测和执行空操作后，输出均保持不变。','Instrumentation and identity replacement left the output unchanged.','La mesure et le remplacement à l’identique ont préservé la sortie.')}}</p>
   </section>
   <details v-if="current.observation?.source||current.observation?.output">
    <summary>{{t('执行命令与输出','Command and output','Commande et sortie')}} · {{current.observation.command}}</summary>
    <pre>{{current.observation.source}}</pre><pre>{{current.observation.output}}</pre>
   </details>
   <details v-if="details.length&&current.hypothesis" class="basis" :open="!methods.length">
    <summary>{{t('研究对象、预测与反证条件','Subject, prediction and falsifier','Objet, prédiction et réfutation')}}</summary>
    <section v-for="[label,value] in details" :key="label">
     <h3>{{label}}</h3>
     <Article :content="value"/>
    </section>
   </details>
   <template v-else>
    <section v-for="[label,value] in details" :key="label">
     <h3>{{label}}</h3>
     <Article :content="value"/>
    </section>
   </template>
   <details v-if="observation.length||prerequisites.length" class="basis" :open="!methods.length">
    <summary>{{t('观测与前提检查','Observations and prerequisites','Observations et prérequis')}} · {{observation.length+prerequisites.length}}</summary>
    <section v-for="o in observation" :key="o.id"><h3><MathLabel :text="o.id+' · '+o.title"/></h3><Article :content="o.finding"/></section>
    <section v-for="k in prerequisites" :key="k.id">
     <h3>{{k.id}} · {{k.method}} · {{statusText(k.status)}}</h3>
     <Article :content="k.condition"/>
     <p>{{t('登记范围','Registered range','Intervalle enregistré')}} [{{k.minimum}}, {{k.maximum}}] · {{t('实测','Measured','Mesure')}} {{k.value??'—'}}</p>
     <p v-if="k.readout" class="note">{{k.readout.field}} · {{k.readout.reduction}} · {{k.readout.unit}}</p>
     <p v-if="k.opposite_signs">{{t('符号相反','Opposite signs','Signes opposés')}} · {{k.opposite_signs}}</p>
     <p v-if="k.reported_discrepancy">{{t('上报值','Reported','Déclaré')}} {{k.reported_discrepancy.reported}} · {{t('复算值','Recomputed','Recalculé')}} {{k.reported_discrepancy.host}}</p>
     <p v-if="k.readout&&k.error" class="note">{{k.error}}</p>
    </section>
   </details>
   <MethodDetails v-if="methods.length" :study="study" :routes="methods" @knowledge="emit('knowledge',$event)"/>
   <Button v-if="evaluation&&!study.study_results" type="primary" @click="emit('visit','evidence',evaluation.id)">{{stage(evaluation)}} · {{t('查看评测','View assessment','Voir l’évaluation')}} <ArrowRightOutlined/></Button>
   <section v-for="[title,items] in [{title:t('上游依据','Sources','Sources'),ids:adj.parents},{title:t('后续分支','Downstream','Suites'),ids:adj.children}].filter(v=>v.ids.size).map(v=>[v.title,[...v.ids]] as const)" :key="title">
    <h3>{{title}}</h3>
    <button v-for="id in items" :key="id" class="neighbor" @click="inspect(graph.index.get(id)!)"><strong>{{id}}</strong><MathLabel class="clip" :text="graph.index.get(id)?.title"/><ArrowRightOutlined/></button>
   </section>
  </article>
 </Drawer>
</template>
<style scoped>
.research-hub{display:flex;flex-direction:column}
.research-hub>.box-head,.research-hub>footer{flex:none}
.research-hub>.box-head{padding-block:7px;min-height:47px}
.research-hub>.picks{padding-block:4px}
.research-hub>.hub-profile{margin:0;padding:8px var(--gutter);border-bottom:1px solid var(--line);border-top:none;max-height:42%;overflow:auto;flex:none}
.hub-profile[open]{background:var(--canvas)}
.research-hub.expanded{position:fixed;inset:14px;z-index:850;box-shadow:0 0 0 20px #0b23417a;margin:0}
.scale{gap:3px;font-size:13px;color:var(--text);border-left:1px solid var(--line);padding-left:9px}
.scale button:not(.ant-btn){font-variant-numeric:tabular-nums;min-width:43px;text-align:center;border-radius:6px;line-height:28px}
.scale button:not(.ant-btn):hover{background:var(--soft);color:var(--tint)}
.last-decision{display:flex;align-items:center;min-width:0;max-width:36%;font-size:13px;gap:7px;color:var(--tint);background:var(--soft);padding:6px 11px;border-radius:7px}
.latest{white-space:nowrap;color:var(--text);padding-right:8px;border-right:1px solid var(--halo)}
.last-decision:hover{box-shadow:inset 0 0 0 1px var(--halo)}
.last-decision .clip{min-width:0}
.decision-nav{flex-wrap:wrap}
.ant-select{width:clamp(210px,25vw,374px)}
.board{background-color:#f7faff;background-image:radial-gradient(#dae4f3 .86px,transparent .86px);background-size:19px 19px;overflow:auto;flex:1;min-height:0}
.board>div{margin-inline:auto}
.matrix{position:relative;transform-origin:top left}
.lane{position:absolute;top:8px;bottom:8px;color:var(--hue)}
.lane>div{display:flex;align-items:center;gap:7px;height:42px;font-size:14px;line-height:1.35;font-weight:600;border-bottom:2px solid color-mix(in srgb,var(--hue) 27%,#f7faff);padding-bottom:4px}
.lane>div>span{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;overflow-wrap:anywhere}
.lane>div{position:sticky;top:0;z-index:1;background:#f7faff;box-shadow:0 0 0 6px #f7faff}
.lane img{width:28px;height:28px;object-fit:contain;flex:none}
.lane .symbol{font-size:21px;width:28px;text-align:center;flex:none}
.hub-detail .method-source h3:first-child{font-size:16px;margin-bottom:4px}
.method-source .paper{font-size:13px;color:var(--muted);line-height:1.65}
.method-source .row{gap:8px 12px;margin:12px 0;flex-wrap:wrap}
.method-source .row button{font-size:13px;background:var(--soft);border-radius:6px;padding:4px 9px}
.method-source .row button:hover{box-shadow:inset 0 0 0 1px var(--halo)}
.method-source details{padding-bottom:0}
.method-source details>summary{color:var(--tint);font-weight:550;cursor:pointer;margin-bottom:8px}
.method-source details h3{margin-top:15px}
.lane strong{margin-left:auto;color:var(--hue);background:color-mix(in srgb,var(--hue) 9%,white);padding:2px 8px;border-radius:6px;font-size:12px;font-variant-numeric:tabular-nums}
.slim .lane>div{font-size:13px;gap:5px}
.slim .lane strong{padding-inline:6px}
.slim .lane img,.slim .lane .symbol{width:24px;height:24px;flex:none}
.narrow .lane img,.narrow .lane .symbol{display:none}
.empty-lane{display:block;text-align:center;margin-top:72px;color:#7284a0;font-size:13px}
.point{position:absolute;display:flex;flex-direction:column;gap:7px;padding:10px 12px;background:white;border:1px solid #cfdbea;border-radius:10px;box-shadow:0 2px 5px #1f46720a;transition:box-shadow .15s,border-color .15s}
.point>div{display:flex;align-items:center;gap:8px;width:100%;justify-content:space-between;font-size:12px;color:var(--text)}
.point .math-icon{color:var(--hue);font-size:15px;margin-right:auto}
.point strong{display:block;flex-shrink:0;color:var(--hue);background:color-mix(in srgb,var(--hue) 10%,white);border-radius:5px;padding:2px 8px;max-width:55%;white-space:nowrap;text-overflow:ellipsis;overflow:hidden}
.point b{line-height:1.4;font-size:13px;font-weight:550;display:-webkit-box;overflow:hidden;overflow-wrap:anywhere;-webkit-line-clamp:3;-webkit-box-orient:vertical}
.point b.compact{-webkit-line-clamp:2}
.point .math-label :deep(.katex){font-size:1em}
.point small{font-variant-numeric:tabular-nums;font-size:12px;line-height:15px;max-width:100%;margin-top:auto;color:var(--hue)}
.point.near{border-color:color-mix(in srgb,var(--hue) 62%,white)}
.point.dimmed{opacity:.69}
.point.observation{gap:6px}
.point.signal{gap:5px;font-variant-numeric:tabular-nums;container-type:inline-size}
.point.signal.supported{background:linear-gradient(126deg,#f3fcfc,white 85%);border-color:#b4d9e0}
.point.signal>div:first-child{font-weight:600}
.point.signal.supported>div:first-child{color:#08746f}
.point .estimate{justify-content:flex-start;gap:10px;flex:1}
.point .estimate b{display:block;font-size:13px;font-weight:500}
.point .estimate>span{font-weight:600;font-size:19px;color:var(--ink)}
.point .attribution{margin-top:auto;color:var(--muted)}
.attribution span:first-child{color:#475b9b}
.attribution span+span{white-space:nowrap}
@container(max-width:200px){.attribution span+span{display:none}.point .estimate>span{font-size:15px}.point .estimate{gap:5px}}
.observation b{-webkit-line-clamp:1}
.point.tight{padding:6px 11px;gap:3px}
.point.tight>div{line-height:17px}
.point.tight:not(.signal)>b{line-height:17px}
.point.dense:not(.signal)>b{-webkit-line-clamp:2}
.point.tight.observation:not(.signal)>b,.point.tight.observation .snippet,.point.brief:not(.signal)>b.compact{-webkit-line-clamp:1}
.point.dense{padding:3px 10px;gap:1px;justify-content:center;border-radius:8px}
.point.dense>div{gap:6px}
.point.dense strong{padding:0 6px;border-radius:4px}
.point.dense .snippet{line-height:17px}
.point.dense small{margin:0;line-height:16px}
.point.smallest{padding:1px 9px;gap:0;border-radius:6px}
.point.smallest>div,.point.smallest:not(.signal)>b{font-size:12px;line-height:15px}
.point.decision{background:color-mix(in srgb,var(--hue) 7%,white);border-color:color-mix(in srgb,var(--hue) 32%,white)}
.matrix .point.paired{padding:3px 10px 4px;justify-content:center;gap:2px;border-radius:9px 9px 0 0;line-height:16px}
.matrix .point.paired strong{padding:1px 6px}
.matrix .point.paired b{display:block;max-width:100%;line-height:17px}
.matrix .point.paired.decision{border-radius:0 0 9px 9px;color:var(--hue)}
.point.paired:hover,.point.paired[aria-pressed=true]{z-index:1}
.point.benchmark{border-color:color-mix(in srgb,var(--hue) 45%,white);background:linear-gradient(115deg,#eff9fc,white)}
.point.benchmark small{font-weight:600}
.snippet{line-height:1.45;font-size:12px;color:var(--text);overflow-wrap:anywhere}
.point:hover,.point[aria-pressed=true]{box-shadow:0 0 0 3px color-mix(in srgb,var(--hue) 16%,transparent);border-color:var(--hue)}
footer{padding:6px var(--gutter);border-top:1px solid var(--line);font-variant-numeric:tabular-nums}
footer>span:first-child{white-space:nowrap}
footer>span:last-child{color:var(--text);text-align:right}
.blank{text-align:center;padding:20px 0 56px}
.lane-key{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border-bottom:1px solid var(--line);padding:0 20px 16px;gap:12px}
.lane-key>div{display:flex;gap:9px;justify-content:center;align-items:center;font-size:13px}
.lane-key img{width:36px;height:36px;object-fit:contain}
.blank .ant-empty{padding-block:18px}
.hub-detail{display:grid;grid-template-columns:minmax(0,1fr);min-width:0;width:100%;gap:16px;font-size:14px;color:var(--text);overflow-wrap:anywhere}
.hub-detail>*{min-width:0;max-width:100%}
.hub-detail:focus{outline:none}
.hub-detail>.row{flex-wrap:wrap}
.hub-detail>.row:first-child b{color:var(--ink);font-weight:600}
.hub-detail .basis{margin:0;padding:12px 0 0}
.basis summary{color:var(--tint);font-weight:500}
.hub-detail .basis section{border:0;padding-top:12px}
.hub-detail h3{font-size:14px;margin-bottom:8px;line-height:1.55;color:var(--ink)}
.hub-detail pre{white-space:pre-wrap;word-break:break-word;padding:12px;background:var(--canvas);font-size:13px;margin:10px 0}
.hub-detail section{border-top:1px solid var(--line);padding-top:15px}
.neighbor{display:flex;align-items:flex-start;gap:11px;padding:10px;width:100%;border-radius:7px;font-size:13px;color:var(--text)}
.neighbor+.neighbor{margin-top:3px}
.neighbor strong,.neighbor .anticon{color:var(--tint)}
.neighbor strong{min-width:32px;text-align:center;font-variant-numeric:tabular-nums;background:var(--soft);padding:1px 6px;border-radius:5px}
.neighbor .anticon{line-height:1.55}
.neighbor .clip{flex:1 1 0;min-width:0;white-space:normal;line-height:1.55;overflow-wrap:anywhere}
.neighbor:hover{background:var(--soft)}
</style>
