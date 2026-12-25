<script setup lang="ts">
import {computed,defineAsyncComponent,ref,shallowRef,watch} from 'vue'
import {Alert,Button,Drawer,Empty,Spin} from 'ant-design-vue'
import {ForkOutlined,ArrowRightOutlined,ArrowUpOutlined,BookOutlined,CodeOutlined,DatabaseOutlined,ExperimentOutlined,FileTextOutlined,ReadOutlined,SafetyOutlined,AuditOutlined,CheckOutlined,ClockCircleOutlined,DownloadOutlined} from '@ant-design/icons-vue'
import {datasets,elapsed,isLive,states,timestamp} from '../format'
import {t,locale} from '../i18n'
import type {Run} from '../api'
import type {Gallery} from '../gallery/model'
import {chooseTrial,decimal,grade,measure,tone,verdict,type LabCard} from './model'
import Scores from './Scores.vue'
import FitDecision from './FitDecision.vue'
import ObservedLoss from './ObservedLoss.vue'
import StudyBrief from './StudyBrief.vue'
import Journal from './Journal.vue'
import ProjectLink from './ProjectLink.vue'
import ProbeReport from './ProbeReport.vue'
import {DotChartOutlined,PictureOutlined,BarChartOutlined} from '@ant-design/icons-vue'
import StudyHome from './StudyHome.vue'
import StudyTabs from './StudyTabs.vue'
import ResearchProgress from './ResearchProgress.vue'
import EvidencePair from './EvidencePair.vue'
import {trialEvidence,modeName,modelName} from './research'
import NativeMetrics from './NativeMetrics.vue'
import {mechanismChoice,notebookSection,visualTrial} from './views'
import {sourceOf,formalLinks,hasWorkspace,predictionLabel} from './inquiry'
import ProbeTransfer from './ProbeTransfer.vue'
const LabVisual=defineAsyncComponent(()=>import('./LabVisual.vue'))
const SampleGallery=defineAsyncComponent(()=>import('../gallery/SampleGallery.vue'))
import Article from '../components/Article.vue'
import './notebook.css'
const LabHub=defineAsyncComponent(()=>import('./LabHub.vue'))
const ProjectMap=defineAsyncComponent(()=>import('./ProjectMap.vue'))
const Sandbox=defineAsyncComponent(()=>import('./Sandbox.vue'))
const TaskStudy=defineAsyncComponent(()=>import('./TaskStudy.vue'))
const props=defineProps<{run:Run,path:string}>()
const emit=defineEmits<{knowledge:[id:string],created:[run:Run]}>()
const card=computed(()=>props.run.card as LabCard|null)
const details=ref(false)
const gallery=shallowRef<Gallery>()
watch(()=>props.run.status,()=>{gallery.value=undefined})
const lab=computed(()=>props.run.lab)
const trials=computed(()=>[...lab.value?.trials??[],...(lab.value?.target?[lab.value.target]:[])])
const selected=computed(()=>tab.value==='visual'&&!props.path.split('/')[3]?visualTrial(props.run):chooseTrial(props.run,props.path.split('/')[3]))
const plan=computed(()=>selected.value?.plan)
const audit=computed(()=>selected.value?.audit)
const record=computed(()=>trialEvidence(props.run,selected.value?.id))
const study=computed(()=>selected.value?.task_study||sourceOf(props.run,selected.value)?.task_study)
const selection=computed(()=>mechanismChoice(props.run,selected.value))
const inquiry=computed(()=>sourceOf(props.run,selected.value)?.inquiry)
const sources=computed(()=>selected.value?formalLinks(props.run,selected.value):[])
const excerpt=(text:string)=>text.length>140?text.slice(0,140)+'…':text
const sections=computed(()=>['overview','design','code','visual','hub','evidence','gallery','trace',...(props.run.torch_project?['project']:[])].map(key=>({key})))
const tab=computed(()=>notebookSection(props.path,sections.value))
const live=computed(()=>isLive(props.run.status))
const isTarget=computed(()=>!!selected.value&&selected.value.id===lab.value?.target?.id)
const measuredProbe=computed(()=>selected.value?.diagnostics?.probe??(lab.value?.kind==='pretrained'?selected.value?.diagnostics?.prerequisite:undefined))
const diagnostics=computed(()=>Object.entries(selected.value?.diagnostics??{}).filter((pair):pair is [string,number]=>pair[0]!=='probe'&&!(lab.value?.kind==='pretrained'&&pair[0]==='prerequisite')&&Number.isFinite(pair[1])))
const steps=computed(()=>[
 {label:t('材料核对','Materials','Vérification'),keys:['ground']},
 {label:t('检索与设计','Retrieval & design','Recherche et conception'),keys:['search','design']},
 {label:t('编程与审阅','Code & review','Code et revue'),keys:['code','review']},
 {label:t('先导检验','Pilot','Essai'),keys:['pilot','freeze']},
 {label:t('执行实验','Execute','Exécuter'),keys:['execute']},
 {label:t('独立复算','Audit','Audit'),keys:['audit','reflect','decide','finish']}
])
const current=computed(()=>steps.value.findIndex(s=>s.keys.includes(props.run.stage)))
const roles=computed<Record<string,string>>(()=>({
 fit:t('拟合','Fit','Ajustement'),pilot:t('先导','Pilot','Essai'),
 diagnosis:t('诊断','Diagnostic','Diagnostic'),target:t('留出','Holdout','Validation')
}))
function go(view:string,id=view==='overview'||view==='gallery'?'':props.path.split('/')[3],mode=view==='visual'?props.path.split('/')[4]:undefined){
 location.hash='run/'+props.run.id+'/'+view+(id?'/'+id+(mode?'/'+mode:''):'')
}
</script>
<template>
 <div class="page workbench ol-run">
  <div class="row run-title">
    <h1 :title="run.title">{{run.title}}</h1><span class="run-status" :class="run.status"><i class="beacon" :class="run.status"/>{{states[run.status]}}</span>
    <ResearchProgress :run="run" @created="emit('created',$event)" @visit="go"/>
    <Button type="text" @click="details=true"><FileTextOutlined/>{{t('任务详情','Study details','Détails')}}</Button>
  </div>
  <div class="row run-meta">
   <template v-if="run.research_mode"><span>{{modeName(run.research_mode)}}</span><i/></template>
   <span><DatabaseOutlined/> {{run.presentation?.scope||(lab?.kind==='taskbench'&&run.brief?.title)||lab?.task_id||datasets[run.dataset]||run.dataset}}<template v-if="lab?.profile&&lab.profile!=='default'"> · {{lab.profile}}</template></span><i/>
   <template v-if="run.research?.exploration_only"><span class="scope-note">{{t('仅探索 · 不使用留出数据','Exploratory · No holdout','Exploration · Sans réserve')}}</span><i/></template>

   <span :title="run.model">{{modelName(run.model)}}</span><i/>
   <span>{{run.round}} / {{run.rounds}} {{t('轮','rounds','tours')}}</span><i/>
   <span><ClockCircleOutlined/> {{elapsed(run)}}</span>
  </div>
  <Alert v-if="lab?.review_note&&tab!=='overview'" class="ol-reassessment" type="warning" show-icon
   :message="t('事后复核 · 以下自动判定仅为历史记录','Post-study review · Automated verdicts below are historical','Réexamen · Les verdicts automatiques ci-dessous sont historiques')"
   :description="lab.review_note"/>
  <Alert v-if="run.error||run.model_issue" show-icon type="error" :message="run.error||run.model_issue"/>
  <StudyTabs :tab="tab" :takeover="!!run.torch_project" @visit="go"/>
  <StudyHome v-if="tab==='overview'" :run="run" :steps="steps" :current="current" @visit="go" @details="details=true" @knowledge="emit('knowledge',$event)" v-model:gallery="gallery"/>
  <SampleGallery v-else-if="tab==='gallery'" :key="run.id" :run="run" :trial="lab?.kind==='taskbench'?path.split('/')[3]:undefined" @visit="go" v-model:gallery="gallery"/>
  <LabHub v-else-if="tab==='hub'" :key="run.id" :run="run" :origin="path.split('/')[3]" @visit="go" @knowledge="emit('knowledge',$event)"/>
  <template v-else-if="tab==='trace'">
   <Journal :run="run"/>
  </template>
  <template v-else>
   <div class="row ol-compact-progress" v-if="live&&trials.length">
    <Spin size="small"/><b aria-live="polite">{{excerpt(run.summary)}}</b>
    <span class="clip">{{lab?.tools.at(-1)?.summary}}</span>
    <button class="text-link" @click="go('trace')">{{t('运行轨迹','Activity log','Journal')}} <ArrowRightOutlined/></button>
   </div>
   <section class="ol-progress panel" v-else-if="!trials.length||run.status!=='completed'">
    <div class="row"><Spin v-if="live" size="small"/><span aria-live="polite">{{excerpt(run.summary)}}</span></div>
    <div class="ol-road" v-if="current>=0">
     <div v-for="(step,i) in steps" :key="step.label" :class="{current:i===current,done:i<current}"><i/>{{step.label}}</div>
    </div>
    <Article v-if="!trials.length" :content="run.question"/>
    <div class="ol-now" v-if="lab?.tools.length"><CodeOutlined/> {{excerpt(lab.tools.at(-1)?.summary||'')}}</div>
   </section>
   <nav v-if="trials.length" class="ol-rounds" :aria-label="t('实验轮次','Trials','Essais')">
    <span>{{t('查看实验','Trial','Essai')}}</span>
    <button v-for="s in trials" :key="s.id" :class="tone(s.audit)" :aria-pressed="s.id===selected?.id" :title="s.plan.title+' · '+s.state" @click="go(tab,s.id)">
     <i/>{{s.id}} <template v-if="s.id===lab?.target?.id">{{t('留出','Holdout','Validation')}}</template><CheckOutlined v-if="s.id===lab?.selected" :aria-label="t('选中','Selected','Retenu')"/>
    </button>
    <button v-if="live&&path.split('/')[3]" class="ol-follow" @click="go(tab,'')">{{t('跟随最新','Follow latest','Suivre')}}</button>
    <span v-else-if="lab?.selected" class="ol-selection">{{t('入选方案','Selected design','Protocole retenu')}} · {{lab.selected}}</span>
    <Button v-if="tab==='evidence'" type="link" class="ol-gallery-link" @click="go('gallery',lab?.kind==='taskbench'&&audit?.scores?selected?.id:'')"><PictureOutlined/>{{t('浏览样本','Browse samples','Parcourir les exemples')}}<ArrowRightOutlined/></Button>
   </nav>
   <ProjectLink v-if="run.torch_project&&(tab==='design'||tab==='code')" :project="run.torch_project"
    :model="lab?.takeover" :plan="plan" @open="go('project',selected?.id)"/>
   <LabVisual v-if="tab==='visual'" :run="run" :trial="selected" :mode="path.split('/')[4]" @visit="go" @knowledge="emit('knowledge',$event)"/>
   <ProjectMap v-else-if="tab==='project'&&run.torch_project" :key="run.id" :project="run.torch_project" :model="lab?.takeover"
    :trial="selected" @visit="go" @knowledge="emit('knowledge',$event)"/>
   <Sandbox v-else-if="tab==='code'" :key="run.id" :trial="selected" :run="run"/>
   <template v-else-if="selected&&plan">
    <TaskStudy v-if="tab==='design'&&study" :trial="selected" :study="study" :record="record" @visit="go" @knowledge="emit('knowledge',$event)"/>
    <div class="ol-layout" v-else-if="tab==='design'">
     <div class="ol-stack">
      <section v-if="lab?.discovery?.idea" class="panel ol-body ol-idea">
       <h3><DotChartOutlined/>{{t('拟合区机制探查','Mechanism search on fit data','Recherche de mécanismes')}}</h3>
       <Article :content="lab.discovery.idea.diagnosis"/>
       <details><summary>{{t('竞争解释','Competing explanation','Autre explication')}}</summary><Article :content="lab.discovery.idea.alternative"/></details>
      </section>
      <section class="panel ol-body ol-idea" v-if="inquiry">
       <div class="ol-kicker"><DotChartOutlined/> {{t('病因假设','Bottleneck hypothesis','Cause supposée')}} · {{selected.from||selected.id}}
        <span><button class="text-link" @click="go('hub',selected.from||selected.id)">Evidence Hub <ArrowRightOutlined/></button></span>
       </div>
       <Article class="ol-claim" :content="inquiry.diagnosis"/>
       <details v-if="inquiry.initial_diagnosis&&inquiry.initial_diagnosis!==inquiry.diagnosis">
        <summary>{{t('复核前初稿 · 仅作追溯','Prior draft · history only','Avant révision · historique')}}</summary>
        <Article :content="inquiry.initial_diagnosis"/>
       </details>
       <details><summary>{{t('观测、竞争解释与反证条件','Observations and falsifiers','Observations et réfutation')}}</summary>
       <dl>
        <dt>{{t('拟合区观测','Fit observations','Observations')}}</dt><dd><Article v-for="(fact,i) in inquiry.evidence" :key="i" :content="fact"/>
          <button class="text-link" @click="go('visual',selected.id,'diagnosis')">{{t('核对模型信号','Inspect signals','Vérifier les signaux')}} <ArrowRightOutlined/></button>
        </dd>
        <dt>{{t('竞争解释','Rival cause','Explication rivale')}}</dt><dd><Article :content="inquiry.alternative"/></dd>
        <dt>{{t('证伪条件','Falsifier','Réfutation')}}</dt><dd><Article :content="inquiry.falsifier"/></dd>
       </dl></details>
      </section>
      <section class="panel ol-body ol-idea">
       <div class="ol-kicker"><ExperimentOutlined/> {{isTarget?t('独立留出实验','Holdout test','Test indépendant'):t('研究假设','Hypothesis','Hypothèse')}} · {{selected.id}} <button class="text-link" v-if="selected.from" @click="go(tab,selected.from)">{{t('沿用','From','Source')}} {{selected.from}} <ArrowRightOutlined/></button><span>{{selected.state}}</span></div>
       <h2>{{plan.title}}</h2>
       <ProbeTransfer v-if="inquiry" :inquiry="inquiry" :plan="plan"/>
       <Article class="ol-claim" :content="plan.claim"/>
       <dl v-if="!plan.observation_only">
        <dt>{{t('预期结果','Prediction','Prédiction')}}</dt><dd><Article :content="plan.prediction"/></dd>
        <dt>{{t('竞争解释','Alternative','Alternative')}}</dt><dd><Article :content="plan.alternative"/></dd>
       </dl>
       <div class="ol-reason" v-if="plan.reason"><b>{{t('本轮选择依据','Why this trial','Motif du choix')}}</b><Article :content="plan.reason"/></div>
       <details :key="selected.id" v-if="selection">
        <summary>{{t('Agent 如何比较两种机制','How the agent compared mechanisms','Comparaison des mécanismes par l’agent')}} · {{selected.from||selected.id}}</summary>
        <p class="ol-help">{{t('以下为登记前的设计草图。正式执行以本轮最终方案为准。','Early design notes. The final registered plan governs execution.','Esquisse initiale. Seul le plan enregistré régit l’exécution.')}}</p>
        <dl>
         <dt>{{t('探查解读','Probe interpretation','Interprétation')}}</dt><dd><Article :content="selection.observation"/></dd>
         <dt>{{t('第一条路径','First mechanism','Premier mécanisme')}}</dt><dd><Article :content="selection.first"/></dd>
         <dt>{{t('竞争路径','Alternative','Alternative')}}</dt><dd><Article :content="selection.rival"/></dd>
         <dt>{{t('选择理由','Rationale','Choix')}}</dt><dd><Article :content="selection.choice"/></dd>
         <dt>{{t('失效条件','Failure condition','Condition d’échec')}}</dt><dd><Article :content="selection.failure"/></dd>
        </dl>
       </details>
      </section>
      <section class="panel ol-body ol-origin" v-if="!plan.observation_only">
       <h3><BookOutlined/>{{t('从研究单元到算法','From unit to algorithm','De la source à l’algorithme')}}</h3>
       <template v-for="u in sources" :key="u.unit_id+'-'+u.method_id">
        <div class="ol-links">
         <button class="ol-unit" @click="emit('knowledge',u.unit_id)">
           <small>{{u.unit_id}} <ArrowUpOutlined :rotate="45"/></small><b>{{u.unit_title}}</b>
         </button>
         <ArrowRightOutlined/>
         <button class="ol-method" @click="emit('knowledge',u.method_id)">
           <small>{{u.method_id}} <ArrowUpOutlined :rotate="45"/></small><b>{{u.method_title}}</b>
         </button>
        </div>
        <Article v-if="plan.from_probe||plan.contributions?.length" class="ol-help" :content="u.role"/>
       </template>
       <template v-if="inquiry&&plan.from_probe">
        <h4>{{sources.length>1?t('组合推导','Combination','Combinaison'):t('方法推导','Derivation','Dérivation')}}</h4><Article :content="inquiry.synthesis"/>
        <h4>{{t('正式对照','Formal control','Témoin formel')}}</h4><Article :content="plan.control"/>
       </template>
       <details class="ol-excerpt">
        <summary>{{t('核对文献依据','Source link','Lien avec la source')}} · {{plan.relation}}</summary>
        <Article :content="plan.source"/><Article v-if="plan.anchor" :content="plan.anchor" excerpt/>
        <p v-if="plan.record_status==='model_reviewed_draft'" class="ol-help">{{t('该单元为机器复审草稿，待人工审阅。','Model-reviewed draft pending human review.','Fiche relue par IA, à valider.')}}</p>
        <button v-if="plan.paper_id" class="text-link" @click="emit('knowledge',plan.paper_id)">{{plan.paper_id}} <ArrowUpOutlined :rotate="45"/></button>
       </details>
       <h4>{{t('数学机制','Mathematical principle','Mécanisme mathématique')}}</h4>
       <Article v-if="plan.principle" :content="plan.principle"/>
       <Article :content="plan.math" formula/>
       <template v-if="plan.invention">
        <h4>{{t('算法增量','Algorithmic contribution','Apport algorithmique')}}</h4>
        <Article :content="plan.invention"/>
       </template>
       <h4>{{t('如何迁移到当前数据','Adaptation to these data','Adaptation aux données')}}</h4>
       <Article :content="plan.adaptation"/>
       <h4>{{t('适用边界','Limitations','Limites')}}</h4><Article :content="plan.limit"/>
      </section>
     </div>
     <div class="ol-stack">
      <section class="panel ol-body" v-if="inquiry">
       <button class="ol-discovery" v-if="hasWorkspace(sourceOf(run,selected))" @click="go('visual',selected.from||selected.id,'workspace')">
        <img src="/icons/icon_hypothesis.png" alt="">
        <span>{{t('自由探究','Open inquiry','Exploration')}} · {{selected.from||selected.id}}<small>{{inquiry.hypotheses?.length||0}} {{t('个假设','hypotheses','hypothèses')}} · {{inquiry.workspace?.length||0}} {{t('次工具调用','tool calls','appels')}}</small></span><ArrowRightOutlined/>
       </button>
       <button class="ol-discovery" v-if="inquiry.dynamics?.arms" @click="go('visual',selected.from||selected.id,'dynamics')"><ForkOutlined/> {{t('训练分叉','Training forks','Trajectoires')}} · {{inquiry.dynamics.steps}} {{t('步','steps','pas')}}<ArrowRightOutlined/></button>
       <details :key="selected.id" v-if="!inquiry.no_probe||inquiry.history?.length"><summary>{{t('拟合区微实验','Fit probe','Micro-test')}} · {{predictionLabel(inquiry)}}</summary>
       <ProbeReport :key="selected.id" :inquiry="inquiry" :trial="selected.from||selected.id" :plan="plan" @knowledge="emit('knowledge',$event)"/></details>
      </section>
      <section class="panel ol-body">
       <div class="row ol-audit-top"><h3><AuditOutlined/>{{t('独立复算','Independent audit','Vérification')}}</h3><span class="ol-verdict" :class="tone(audit)">{{verdict(audit)}}{{audit?.level?' · '+audit.level:''}}</span></div>
       <template v-if="!audit?.comparisons?.length">
        <Article class="ol-help" :content="audit?.summary?excerpt(audit.summary):selected.state"/>
        <details v-if="audit?.summary&&audit.summary.length>140"><summary>{{t('完整复核意见','Full review','Avis complet')}}</summary><Article :content="audit.summary"/></details>
       </template>
       <template v-if="audit">
        <Scores :trial="selected"/>
        <button class="text-link" @click="go('evidence',selected.id)">{{t('查看对照与判据','Controls and checks','Témoins et critères')}} <ArrowRightOutlined/></button>
       </template>
      </section>
      <button class="panel ol-forward" @click="go('code',selected.id)">
       <CodeOutlined/><span><b>{{t('进入实验沙箱','Open sandbox','Ouvrir le bac à sable')}}</b>
       <small>{{selected.attempts.length?'Python · '+selected.attempts.length+' '+t('个版本','versions','versions'):selected.state}}</small></span>
       <ArrowRightOutlined/>
      </button>
      <section class="panel ol-body ol-reading" v-if="selected.analysis||selected.alternative">
       <h3><ReadOutlined/>{{t('Agent 解读','Agent interpretation','Interprétation de l’agent')}}</h3>
       <div v-if="audit" class="ol-note">
        <span class="ol-verdict" :class="tone(audit)">{{grade(audit)}}</span>
        {{isTarget?t('本轮使用独立留出区。结论以独立复算为准。','Independent holdout. The audit determines the verdict.','Validation indépendante. Seul l’audit détermine le verdict.'):audit.n?t('本轮只对诊断区评分，未使用独立留出区。下文为模型解读。','Only diagnostic rows were scored here. The holdout was not used.','Seules les données de diagnostic ont été évaluées ici.'):t('本轮未产生正式评分。下文为模型解读。','No formal score for this trial.','Aucun score formel pour cet essai.')}}
       </div>
       <Article v-if="selected.analysis" :content="selected.analysis"/>
       <details v-if="selected.alternative"><summary>{{t('其他解释与边界','Alternative explanation','Autres explications')}}</summary><Article class="ol-help" :content="selected.alternative"/></details>
       <div class="ol-reason" v-if="selected.next_question&&!isTarget">
        <b>{{t('下一步建议','Proposed next question','Question proposée')}}</b><Article :content="selected.next_question"/>
       </div>
      </section>
     </div>
    </div>
    <template v-if="tab==='evidence'">
     <div class="ol-layout ol-evidence">
       <section class="panel ol-body">
        <div class="row ol-audit-top"><h3><BarChartOutlined/>{{selected.id}} · {{isTarget?t('独立留出结果','Holdout result','Validation'):t('诊断结果','Diagnostic result','Diagnostic')}}</h3>
        <span class="ol-verdict" :class="tone(audit)">{{audit?audit.validity+' · ':''}}{{verdict(audit)}}{{audit?.level?' · '+audit.level:''}}</span></div>
       <EvidencePair v-if="record" :effect="record.effect" :mechanism="record.mechanism"/>
       <Article class="ol-claim" :content="audit?.summary||selected.state"/>
       <Article v-if="run.presentation?.caveat" class="ol-help" :content="run.presentation.caveat"/>
       <p v-if="selected.from" class="ol-help">{{t('本次留出检验沿用已登记的代码与对照。','The holdout uses the registered code and controls.','La validation reprend le code et les témoins enregistrés.')}} <button class="text-link" @click="go('code',selected.from)">{{selected.from}} · Python <ArrowRightOutlined/></button></p>
       <Scores v-if="audit" :trial="selected" full :metrics-separate="!!study"/>
       <p v-if="audit?.family_size&&audit.comparisons?.length" class="ol-help">{{audit.family_size}} × {{audit.comparisons.length+(audit.guards?.length||0)}} · {{t('联合区间已按预定比较范围校正。','Joint intervals adjusted for the planned comparisons.','Intervalles ajustés pour les comparaisons prévues.')}}</p>
       </section>
      <div class="ol-stack">
       <section v-if="study&&audit?.by_arm" class="panel ol-body task-scores">
        <NativeMetrics :audit="audit"/>
       </section>
       <section v-if="study" class="panel ol-body">
        <h3><ExperimentOutlined/>{{t('预期与实测','Prediction & observations','Prévision et résultats')}}</h3>
        <Article :content="study.prediction"/>
        <h4>{{t('实验记录','Observations','Observations')}}</h4>
        <Article :content="study.observed||record?.reason"/>
        <h4>{{t('对照设计','Comparators','Comparaisons')}}</h4>
        <Article :content="study.controls"/>
        <button class="text-link" @click="go('design',selected.id)">{{t('查看研究设计','Study design','Plan de recherche')}} <ArrowRightOutlined/></button>
       </section>
       <section v-else class="panel ol-body">
        <h3 v-if="!plan.observation_only"><ExperimentOutlined/>{{t('方法与对照','Method and controls','Méthode et témoins')}}</h3>
        <ProbeTransfer v-if="inquiry" :inquiry="inquiry" :plan="plan"/>
        <dl v-if="!plan.observation_only">
         <dt>{{t('候选方法','Candidate','Candidat')}}</dt><dd><Article :content="plan.adaptation"/></dd>
         <dt>{{t('实验基线','Baseline','Base')}}</dt><dd><Article :content="plan.baseline"/></dd>
         <dt>{{t('对照方法','Control','Témoin')}}</dt><dd><Article :content="plan.control"/></dd>
         <dt>{{t('主要指标','Primary metric','Indicateur principal')}}</dt><dd>{{measure(plan.metric)}} · {{t('最小优势','Minimum gain','Gain minimal')}} {{decimal(plan.margin)}}</dd>
        </dl>
       </section>
       <section v-if="!study" class="panel ol-body ol-probe">
        <h3><SafetyOutlined/>{{t('先导与前提','Pilot and assumptions','Essai et hypothèses')}}</h3>
        <Article :content="plan.prerequisite"/>
        <div class="ol-probe-test" v-if="plan.probe">
         <Article :content="plan.probe"/>
         <div><b>{{t('阈值','Threshold','Seuil')}} {{plan.operator}} {{decimal(plan.threshold)}}</b><b>{{t('实测','Measured','Mesuré')}} {{decimal(measuredProbe)}}</b></div>
        </div>
        <Article :content="selected.pilot"/>
        <FitDecision v-if="lab?.discovery?.selection" :discovery="lab.discovery"/>
        <div class="ol-numbers" v-if="diagnostics.length">
         <span v-for="[name,v] in diagnostics" :key="name">{{name}} <b>{{decimal(v)}}</b></span>
        </div>
       </section>
      </div>
      <ObservedLoss v-if="lab?.kind!=='taskbench'&&audit?.n&&audit.comparisons?.length" :key="selected.id" :run="run.id" :trial="selected.id" :n="audit.n" :metric="audit.metric"/>
      <section class="panel ol-body ol-files" v-if="selected.files?.length">
        <h3><FileTextOutlined/>{{t('原始实验文件','Raw outputs','Résultats bruts')}}</h3>
        <a v-for="file in selected.files" :key="file" :href="'/api/runs/'+run.id+'/files/'+encodeURIComponent(file)" download>{{file}} <DownloadOutlined/></a>
      </section>
     </div>
     <section class="panel ol-body ol-all" v-if="trials.length>1">
      <h3>{{t('跨轮复查','Inspect all rounds','Revue des tours')}}</h3>
      <p class="ol-help">{{t('各轮的样本和指标可能不同，只在同一轮内比较。','Samples and metrics may differ. Compare within each round only.','Les données et indicateurs peuvent varier. Comparer au sein de chaque tour uniquement.')}}</p>
      <button v-for="e in trials" :key="e.id" @click="go(tab,e.id)" :aria-pressed="e.id===selected.id">
       <b>{{e.id}}</b><span class="clip">{{e.plan.title}}</span><span>{{e.plan.metric}}</span>
       <span>n = {{e.audit?.n??'—'}}</span><b>{{decimal(e.audit?.scores?.candidate)}}</b><span :class="tone(e.audit)" class="ol-verdict">{{verdict(e.audit)}}</span><ArrowRightOutlined/>
      </button>
     </section>
    </template>
   </template>
   <Empty v-else-if="!live" :description="run.summary"/>
  </template>
 </div>
 <Drawer v-model:open="details" :title="t('研究任务卡','Study details','Fiche d’étude')" :width="536">
  <h3>{{run.title}}</h3>
  <StudyBrief :run="run" class="detail-lead"/>
  <dl class="desc">
   <dt>{{t('数据','Data','Données')}}</dt><dd>{{lab?.task_id||datasets[run.dataset]}} · {{card?.description}}</dd>
   <template v-if="card">
    <dt>{{t('样本 × 特征','Shape','Dimensions')}}</dt><dd>{{card.n_samples}} × {{card.n_features}}</dd>
    <template v-if="card.duplicate_rows&&card.duplicate_rows>0">
     <dt>{{t('重复特征行','Duplicate rows','Lignes dupliquées')}}</dt>
     <dd>{{card.duplicate_rows}} · {{t('按行划分，无法保证实体独立。','Row-wise splits do not guarantee independent entities.','Une partition par ligne ne garantit pas des entités indépendantes.')}}</dd>
    </template>
    <dt>{{t('样本划分','Splits','Répartition')}}</dt>
    <dd><span v-for="(n,k) in card.splits" :key="k">{{roles[k]}} {{n}}　</span></dd>
    <template v-if="card.panels"><dt>{{t('独立诊断子集','Panels','Sous-ensembles')}}</dt><dd>{{card.panels}} <span v-if="card.panel_sizes">· n = {{card.panel_sizes.join(' / ')}}</span></dd></template>
   </template>
   <dt>{{t('随机种子','Seed','Graine')}}</dt><dd>{{run.seed}}</dd>
   <dt>{{t('诊断预算','Budget','Budget')}}</dt><dd>{{run.round}} / {{run.rounds}} {{t('轮','rounds','tours')}}{{run.max_minutes?' · '+run.max_minutes+' min':''}}</dd>
   <template v-if="run.budget"><dt>{{t('探索用时','Active time','Temps actif')}}</dt><dd>{{decimal(run.budget.active_seconds)}} s</dd></template>
   <dt>{{t('环境','Runtime','Environnement')}}</dt><dd>{{lab?.runtime}}</dd>
   <dt>{{t('模型','Model','Modèle')}}</dt><dd>{{run.model}}</dd>
   <dt>{{t('模型调用','Usage','Consommation')}}</dt><dd>{{run.usage.requests}} {{t('次请求','requests','requêtes')}} · {{run.usage.tokens.toLocaleString(locale())}} tokens</dd>
   <dt>{{t('创建时间','Created','Création')}}</dt><dd>{{timestamp(run.created_at,true)}}</dd>
  </dl>
 </Drawer>
</template>
