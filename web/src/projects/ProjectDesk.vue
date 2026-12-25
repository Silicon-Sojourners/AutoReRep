<script setup lang="ts">
import {computed,defineAsyncComponent,ref,watch} from 'vue'
import {Alert,Button,Drawer,InputNumber,Textarea,message} from 'ant-design-vue'
import {AimOutlined,ApartmentOutlined,ArrowRightOutlined,BookOutlined,CodeOutlined,DatabaseOutlined,DotChartOutlined,FunctionOutlined,HistoryOutlined,PictureOutlined,DownloadOutlined,ExpandAltOutlined,FileTextOutlined,GithubOutlined,PauseOutlined,PlayCircleOutlined,RightOutlined,SettingOutlined} from '@ant-design/icons-vue'
import Article from '../components/Article.vue'
import MathLabel from '../components/MathLabel.vue'
import StudyFormulas from './StudyFormulas.vue'
import {briefText} from './brief'
import {executiveBrief} from './executiveBrief'
import {supportsStory} from './researchStory'
import ExecutiveBrief from './ExecutiveBrief.vue'
import ProtocolReview from './ProtocolReview.vue'
import Narrative from './Narrative.vue'
import ResearchTrail from './ResearchTrail.vue'
import {errorText} from '../api'
import {t,locale} from '../i18n'
import {isLive,states,timestamp} from '../format'
import {inRange} from '../intake/client'
import {modelName} from '../lab/research'
import {measure} from '../lab/model'
import RunScore from './RunScore.vue'
import ImplementationReview from './ImplementationReview.vue'
import {phaseLabel} from './studyResults'
import {closureSummary} from './hub'
import {hypothesisTests,hasData,httpLink,primary,projects,scope,statusText,routeLabel,resumeMessage,type Study} from './model'
import EvidenceOverview from './EvidenceOverview.vue'
import StudyComparison from './StudyComparison.vue'
import StudyContext from './StudyContext.vue'
import {benchmarkLabel,scoredResult} from './benchmark'
import {mathReview} from './mathReview'
import Activity from './Activity.vue'
import StudyTabs from '../lab/StudyTabs.vue'
import ProbeResults from './ProbeResults.vue'
import Grounding from './Grounding.vue'
import PretrainedBaseline from './PretrainedBaseline.vue'
import {localized,projectTitle} from './catalog'

const Workspace=defineAsyncComponent(()=>import('./Workspace.vue'))
const Assessment=defineAsyncComponent(()=>import('./Assessment.vue'))
const ResearchProcess=defineAsyncComponent(()=>import('./ResearchProcess.vue'))
const ResearchHub=defineAsyncComponent(()=>import('../lab/ResearchHub.vue'))
const StudyViews=defineAsyncComponent(()=>import('./StudyViews.vue'))
const StudyFindings=defineAsyncComponent(()=>import('./StudyFindings.vue'))
const StudyPlayback=defineAsyncComponent(()=>import('./StudyPlayback.vue'))
const ResearchSamples=defineAsyncComponent(()=>import('./ResearchSamples.vue'))
const CloudViewer=defineAsyncComponent(()=>import('./CloudViewer.vue'))
const props=defineProps<{study:Study,path:string}>()
const emit=defineEmits<{update:[study:Study],knowledge:[unit:string]}>()
const busy=ref(false),issue=ref(''),continueOpen=ref(false),extra=ref(30),direction=ref(''),pending=ref(false)
const live=computed(()=>isLive(props.study.status))
const recorded=computed(()=>props.study.retired?undefined:props.study.study_results)
const scored=computed(()=>scoredResult(props.study.benchmark))
const frozen=computed(()=>['frozen','scored'].includes(recorded.value?.status||props.study.benchmark?.status||''))
const reconsider=computed(()=>!!props.study.can_reopen_selection&&props.study.status==='completed'&&!!recorded.value)
const nextGoal=computed(()=>reconsider.value?direction.value.trim():frozen.value?'':resumeMessage(props.study,direction.value))
const closed=computed(()=>props.study.retired||!!recorded.value&&props.study.status==='completed'&&!reconsider.value||!!props.study.benchmark&&(props.study.status==='completed'||!!props.study.benchmark.review))
const resumeLabel=computed(()=>reconsider.value?t('复议候选','Reconsider selection','Réexaminer le choix'):t('继续研究','Continue research','Poursuivre'))
const canResume=computed(()=>!closed.value&&inRange(extra.value,1,1440)&&(props.study.status!=='completed'||!!nextGoal.value))
const source=computed(()=>props.study.project)
const title=computed(()=>projectTitle(props.study))
const tab=computed(()=>{
 const section=props.path.split('/')[2]
 if(section==='results')return 'evidence'
 if(section==='activity')return 'trace'
 return ['design','trace','visual','hub','evidence','gallery','code'].includes(section)?section:'overview'
})
const probes=computed(()=>hypothesisTests(props.study))
const evidenceCounts=computed(()=>{
 if(recorded.value)return [
  [t('假设','Hypotheses','Hypothèses'),props.study.hypotheses?.length],
  [t('已测候选','Candidates','Candidats'),recorded.value.trials.length],
  [t('决策','Decisions','Décisions'),props.study.hub?.decisions.length],
 ] as const
 const trials=props.study.benchmark?.inquiry?.trials
 const mismatches=new Set(mathReview(props.study.benchmark?.inquiry)?.checks.filter(r=>r.mismatches>0).map(r=>r.id))
 if(trials?.length&&!props.study.retired)return [
  [t('假设','Hypotheses','Hypothèses'),props.study.hypotheses?.length],
  [t('诊断','Diagnostics','Diagnostics'),trials.length],
  [t('出现反例的方案','Trials with counterexamples','Essais avec contre-exemple'),trials.filter(trial=>mismatches.has(trial.id)||trial.consistency?.rules.some(rule=>rule.verdict==='contradicted')).length],
  [t('独立测试','Independent tests','Tests indépendants'),scored.value?1:0]
 ] as const
 return [
 [t('假设','Hypotheses','Hypothèses'),props.study.hypotheses?.length],
 [t('假设检验','Hypothesis tests','Tests'),probes.value.length],
 [t('干预方向','Directions','Pistes'),props.study.directions?.length],
 [t('干预评测','Assessments','Évaluations'),props.study.evidence?.filter(e=>e.kind==='intervention').length]
 ] as const
})
const brief=computed(()=>executiveBrief(props.study))
const narrative=computed(()=>!!brief.value&&supportsStory(props.study))
const summary=computed(()=>closureSummary(props.study)||localized(props.study))
const formulas=computed(()=>recorded.value?.trials.filter(d=>d.formula?.trim())??[])
const report=computed(()=>recorded.value?.implementation_review?recorded.value.review:props.study.conclusion)
const ongoing=computed(()=>!!recorded.value&&(live.value||props.study.status==='paused')&&!props.study.conclusion)
const showReason=computed(()=>!ongoing.value&&!!recorded.value&&!recorded.value.final&&props.study.hub?.status==='closed'&&!!props.study.hub.reason)
const recentObservations=computed(()=>props.study.grounding?.observations?.slice(-3).reverse()??[])
const protocol=computed(()=>props.study.source_protocol??source.value.source_protocol)
const goalOpen=ref(false),resourcesOpen=ref(false)
const detail=ref('summary')
const selection=computed(()=>{
  try{return decodeURIComponent(props.path.split('/')[3]||'')}catch{return ''}
})
const tip=computed(()=>props.study.route.find(item=>item.id===props.study.events.at(-1)?.node)??props.study.route.findLast(item=>item.status==='active')??props.study.route.at(-1))
const steps=computed(()=>{
 const result=props.study.route.slice(-4)
 if(tip.value&&!result.includes(tip.value))result.unshift(tip.value)
 return result
})
const hasTarget=computed(()=>props.study.evaluations.some(e=>e.stage==='target'))
const scopeLabel=computed(()=>props.study.retired?t('无正式证据','No formal evidence','Aucune preuve formelle'):props.study.benchmark?benchmarkLabel(props.study.benchmark.status):hasTarget.value?scope({...source.value,holdout_used:true}):
  props.study.status==='completed'&&!source.value.holdout_used&&!!props.study.panels?
    t('本次未使用独立留出','No holdout used in this run','Réserve non utilisée pour cette étude'):scope(source.value,props.study.id))
const budget=computed(()=>[
 [t('科研模型','Model','Modèle'),modelName(props.study.model)],
 [t('计算资源','Compute','Calcul'),(props.study.gpu?'GPU · ':'')+props.study.cpus+' CPU · '+props.study.memory_mb+' MiB'],
 [t('时间预算','Time budget','Durée'),(props.study.elapsed!=null?(props.study.elapsed/60).toFixed(1)+' / ':'')+props.study.minutes+' min'],
 ...(recorded.value?[[t('已测候选','Measured candidates','Candidats mesurés'),String(recorded.value.trials.length)]]:props.study.hypothesis_panels!=null&&!props.study.retired?[
    [t('假设检验批次','Hypothesis panels','Tests d’hypothèses'),probes.value.length+' / '+props.study.hypothesis_panels],
    [t('干预诊断批次','Intervention panels','Interventions'),props.study.panels?props.study.evaluations.filter(e=>e.stage==='diagnosis').length+' / '+props.study.panels:t('无独立批次','None available','Aucune disponible')]
  ]:hasData(source.value)&&props.study.panels!==0&&!props.study.retired?[[t('诊断批次','Diagnostics','Diagnostics'),props.study.evaluations.filter(e=>e.stage==='diagnosis').length+' / '+(props.study.panels??props.study.rounds)]]:[]),
 [t('模型调用','Model usage','Utilisation'),(props.study.usage?.requests??0).toLocaleString(locale())+' '+t('次','calls','appels')+' · '+(props.study.usage?.tokens??0).toLocaleString(locale())+' tokens'],
 [t('更新时间','Updated','Mis à jour'),timestamp(props.study.updated_at,true)]
])
function go(section:string,id?:string){
  location.hash='run/'+props.study.id+'/'+section+(id?'/'+encodeURIComponent(id):'')
}
watch(live,()=>{pending.value=false})
async function act(action:'pause'|'resume'){
  if(props.study.retired||busy.value||action==='resume'&&!canResume.value)return
  busy.value=true
  issue.value=''
  try{
    const study=action==='pause'?await projects.pause(props.study.id):await projects.resume(props.study.id,nextGoal.value,extra.value)
    pending.value=action==='pause'&&isLive(study.status)
    if(pending.value)message.info(t('已申请暂停，等待当前操作结束。','Pausing after the current operation.','Pause demandée après l’opération en cours.'))
    emit('update',study)
    continueOpen.value=false
    direction.value=''
  }catch(e){issue.value=errorText(e)}
  finally{busy.value=false}
}
</script>
<template>
 <div class="desk">
  <header class="title-head">
   <div class="project-title">
    <div class="row">
    <h1 class="clip" :title="title"><MathLabel :text="title"/></h1>
   <span v-if="study.retired" class="run-status"><i class="beacon"/>{{statusText('retired')}}</span>
   <span v-else class="run-status" :class="study.status"><i class="beacon" :class="study.status"/>{{states[study.status]}}</span>
    </div>
    <button type="button" class="goal" :title="study.goal" @click="goalOpen=true">
     <AimOutlined/><MathLabel class="clip" :text="study.goal"/><ExpandAltOutlined/>
    </button>
   </div>
   <Button v-if="live&&!study.retired" :disabled="pending" :loading="busy" @click="act('pause')"><PauseOutlined/>{{pending?t('正在暂停','Pausing','Suspension'):t('暂停','Pause','Suspendre')}}</Button>
   <Button v-else-if="!closed" type="primary" @click="issue='';continueOpen=true"><PlayCircleOutlined/>{{resumeLabel}}</Button>
   <StudyPlayback v-if="recorded&&study.status==='completed'&&study.events.length" :study="study" @visit="go"/>
   <Button :href="projects.archive(study.id)" download><DownloadOutlined/>{{t('导出记录','Export','Exporter')}}</Button>
  </header>
  <Drawer v-model:open="goalOpen" :width="558" :title="t('研究目标','Research objective','Objectif de recherche')">
   <h3 class="objective-title"><MathLabel :text="title"/></h3>
   <Article :content="study.goal"/>
   <StudyContext :study="study"/>
  </Drawer>
  <StudyTabs :tab="tab" @visit="id=>go(id,['gallery','evidence','visual'].includes(id)&&['gallery','evidence','visual'].includes(tab)?selection:'')"/>
  <Alert v-if="study.retired" show-icon type="warning" :message="t('研究已撤回，无正式证据。仅保留记录，无法继续运行。','This run was withdrawn. Records are read-only and provide no formal evidence.','Étude retirée. Le dossier est consultable uniquement et ne fournit aucune preuve formelle.')" :description="summary"/>
  <Alert v-if="issue&&!continueOpen" show-icon type="error" :message="issue"/>
  <div class="desk-body" :class="'view-'+tab" :key="tab">
  <StudyComparison v-if="tab==='evidence'&&!recorded" :study="study" full :selection="selection" @visit="go" @knowledge="emit('knowledge',$event)"/>
  <EvidenceOverview v-if="tab==='evidence'&&!recorded" :study="study" @open="go('hub',$event)"/>
  <ResearchHub v-if="tab==='hub'" :study="study" :selection="selection" @visit="go" @knowledge="emit('knowledge',$event)"/>
  <ResearchProcess v-else-if="tab==='design'" :study="study" :selection="selection" @visit="go"/>
  <template v-else-if="tab==='code'">
   <div class="runtime row">
    <b><CodeOutlined/> {{t('本机沙箱','Local sandbox','Bac à sable local')}}</b>
    <span>{{study.gpu?'GPU · ':''}}{{study.cpus}} CPU · {{study.memory_mb}} MiB</span>
    <span v-if="study.grounding?.resources?.image">{{study.grounding.resources.image}}</span>
    <span>{{study.files.length}} {{t('个文件','files','fichiers')}}</span>
    <div class="grow"/>
    <button class="text-link" @click="go('trace')">{{t('命令与输出','Commands and output','Commandes et sorties')}} <ArrowRightOutlined/></button>
   </div>
   <Workspace :study="study"/>
  </template>
  <Activity v-else-if="tab==='trace'" :study="study" :node="selection||undefined" @pick="go('design',$event)" @all="go('trace')"/>
  <StudyFindings v-else-if="tab==='evidence'&&recorded" :study="study" :results="recorded" :selection="selection" @visit="go" @knowledge="emit('knowledge',$event)"/>
  <ResearchSamples v-else-if="tab==='gallery'&&recorded" :key="study.id" :study="study" :results="recorded" @visit="go"/>
  <CloudViewer v-else-if="!study.retired&&source.geometry?.length&&['visual','gallery','evidence'].includes(tab)" :key="study.id" :id="study.id" :scenes="source.geometry"/>
  <template v-else-if="tab==='evidence'">
   <ProbeResults v-if="probes.length" :study="study" :probes="probes" :selection="selection" @select="go('evidence',$event)" @open="go('hub',$event)" @samples="go('gallery',$event)"/>
   <Assessment v-if="(!probes.length&&!study.benchmark)||study.evaluations.length" :study="study" :selection="selection" @select="go('evidence',$event)" @pick="go('design',$event)" @knowledge="emit('knowledge',$event)"/>
  </template>
  <StudyViews v-else-if="tab==='visual'||tab==='gallery'" :study="study" :selection="selection" :gallery="tab==='gallery'" @visit="go"/>
  <div class="home" v-else>
    <div class="home-main">
     <RunScore v-if="recorded" :results="recorded" :study="study" compact @open="go('evidence')" @decision="go('hub',$event)"/>
     <StudyComparison v-else-if="study.benchmark" :study="study" :separate-protocol="!!protocol" @visit="go" @knowledge="emit('knowledge',$event)"/>
     <EvidenceOverview v-if="!recorded" :study="study" @open="go('hub',$event)"/>
     <section class="panel journal-pages">
      <nav v-if="!study.retired" :aria-label="t('研究简报','Research brief','Synthèse')">
       <button type="button" :aria-pressed="detail==='summary'" @click="detail='summary'">
        <FileTextOutlined/>
        {{study.conclusion||brief?t('执行摘要','Executive summary','Synthèse'):t('当前进度','Current progress','Avancement')}}
       </button>
       <button v-if="narrative" type="button" :aria-pressed="detail==='measures'" @click="detail='measures'">
        <DotChartOutlined/>{{t('数据解读','Measurements','Mesures')}}
       </button>
       <button v-if="study.grounding" type="button" :aria-pressed="detail==='grounding'" @click="detail='grounding'">
        <BookOutlined/>{{t('研究基础','Grounding','Fondements')}}
       </button>
       <button type="button" :aria-pressed="detail==='history'" @click="detail='history'">
        <HistoryOutlined/>{{t('近期动态','Recent activity','Activité récente')}}
       </button>
       <button v-if="formulas.length" type="button" :aria-pressed="detail==='formula'" @click="detail='formula'">
        <FunctionOutlined/>{{t('方案公式','Formulas','Formules')}}
       </button>
      </nav>
      <div class="journal-scroll" :key="detail">
     <ExecutiveBrief v-if="(detail==='summary'||detail==='measures')&&brief" :narrative="narrative&&detail==='summary'" :study="study" :brief="brief" @visit="go"/>
     <section v-else-if="detail==='summary'&&!study.retired" class="focus">
      <ImplementationReview v-if="recorded?.implementation_review" compact :review="recorded.implementation_review" :candidate="recorded.selected"/>
      <template v-if="ongoing">
       <div class="row live-head">
        <b>{{phaseLabel(study.stage)||states[study.status]}}</b>
        <span class="note">{{study.events.length}} {{t('条操作','actions','actions')}}</span>
        <div class="grow"/>
        <button class="text-link" @click="go('trace')">{{t('查看运行轨迹','View activity','Voir le journal')}} <RightOutlined/></button>
       </div>
       <div v-if="tip" class="progress-note">
        <button class="text-link" @click="go('design',tip.id)">{{tip.id}} · <MathLabel :text="tip.title"/> <RightOutlined/></button>
        <Narrative v-if="tip.note" :content="tip.note"/>
       </div>
       <div v-if="recentObservations.length" class="recent-findings">
        <h3>{{t('近期观测','Recent observations','Observations récentes')}}</h3>
        <button v-for="o of recentObservations" :key="o.id" @click="go('hub',o.id)">
         <code class="code-id">{{o.id}}</code>
         <span><b><MathLabel :text="o.title"/></b><MathLabel class="clip-two" :text="o.finding"/></span>
         <RightOutlined/>
        </button>
       </div>
       <Activity v-else-if="study.events.length" :study="study" :limit="3" @all="go('trace')" @pick="go('design',$event)"/>
       <p v-else class="note">{{states[study.status]}} · {{study.project.dataset}}</p>
      </template>
      <Article v-else-if="summary" class="brief" :content="briefText(summary)"/>
      <section v-if="showReason&&study.hub?.reason" class="closing">
       <div class="row">
        <h3>{{t('收束依据','Closing rationale','Motif de clôture')}}</h3>
        <span class="note">{{t('Agent 原文','Agent notes','Notes de l’agent')}}</span>
        <button v-if="study.hub.decisions.length" class="text-link" @click="go('hub',study.hub.decisions.at(-1)?.id)">{{t('查看决策','View decision','Voir la décision')}} <ArrowRightOutlined/></button>
       </div>
       <Narrative :content="study.hub.reason"/>
      </section>
      <details v-if="report&&report!==summary&&!(showReason&&report===study.hub?.reason)">
       <summary>{{recorded?.implementation_review?t('复核后报告','Revised report','Rapport après vérification'):source.geometry?t('Agent 探索草稿 · 汇总指标以实测值为准','Agent draft · Use the measured scores above','Brouillon de l’agent · Voir les mesures ci-dessus'):t('研究原文','Research report','Texte original')}}</summary>
       <Narrative :content="report"/>
      </details>
      <p class="note" v-if="!summary&&!ongoing">{{t('正在准备工程副本…','Preparing the working copy…','Préparation de la copie du dépôt…')}}</p>
      <div v-if="tip&&!study.conclusion&&!ongoing" class="current">
       <button class="text-link" @click="go('design',tip.id)">{{tip.id}} · <MathLabel :text="tip.title"/> <RightOutlined/></button>
      </div>
     </section>
     <StudyFormulas v-if="detail==='formula'&&formulas.length" :trials="formulas" @open="go('evidence',$event)"/>
     <Grounding v-if="!study.retired&&study.grounding" v-show="detail==='grounding'" :study="study" @visit="go"/>
     <div v-show="detail==='history'||study.retired">
     <section v-if="steps.length" class="panel nodes">
      <header class="row box-head">
        <h3><ApartmentOutlined/>{{t('研究路线','Research roadmap','Plan de recherche')}}</h3>
        <div class="grow"/>
        <button class="text-link" @click="go('hub')">Evidence Hub <ArrowRightOutlined/></button>
      </header>
      <button v-for="node in steps" :key="node.id" class="node" @click="go('design',node.id)">
       <code class="code-id clip" :title="node.id">{{node.id}}</code><MathLabel class="clip-two" :text="node.title"/><span class="tag-state" :class="node.status">{{routeLabel(node.status)}}</span><RightOutlined/>
      </button>
     </section>
     <Activity :study="study" :limit="4" @all="go('trace')" @pick="go('design',$event)"/>
     </div>
     </div>
     </section>
    </div>
    <aside>
      <div class="panel protocol-wrap" v-if="protocol&&!study.retired">
       <ProtocolReview :source="protocol" :metric="study.benchmark?.metric||source.metric"/>
       <p class="note" v-if="!study.benchmark&&!recorded">{{t('没有原测试集对比，结论仅限已测分区。','No original test comparison. Findings apply only to measured splits.','Pas de comparaison sur le test initial. Résultats limités aux partitions mesurées.')}}</p>
      </div>
      <PretrainedBaseline v-if="source.pretrained&&!study.retired" :model="source.pretrained" :tested="!!scored"/>
      <Assessment v-if="!recorded&&!study.retired&&study.evaluations.length" :study="study" compact @select="go('evidence',$event)"/>
      <section class="panel source-info">
       <header class="row box-head">
        <h3><DatabaseOutlined/>{{t('工程与数据','Project and data','Projet et données')}}</h3>
        <div class="grow"/>
        <button class="text-link" @click="go('code')">{{study.files.length}} {{study.files.length===1?t('个文件','file','fichier'):t('个文件','files','fichiers')}} <ArrowRightOutlined/></button>
       </header>
       <div class="body">
        <div class="row">
          <b>{{source.dataset||t('自有工程','Local project','Projet local')}}</b>
          <span v-if="!recorded&&hasData(source)" class="note">{{primary(source.metric)}}</span>
        </div>
        <template v-if="recorded">
         <p class="note model">{{recorded.model}} · {{measure(recorded.metric)}} {{recorded.higher?'↑':'↓'}}</p>
         <dl class="samples-count">
          <div><dt>{{t('训练样本','Training samples','Entraînement')}}</dt><dd>{{recorded.train_count.toLocaleString(locale())}}</dd></div>
          <div><dt>{{t('测试样本','Test samples','Test')}}</dt><dd>{{recorded.test_count.toLocaleString(locale())}}</dd></div>
         </dl>
        </template>
        <p v-else class="note">{{scopeLabel}}</p>
        <details v-if="source.data_note">
          <summary>{{t('查看数据说明','Data details','Détails des données')}}</summary>
          <Article class="note" :content="source.data_note"/>
        </details>
        <div class="row refs" v-if="source.venue||source.commit||httpLink(source.repo_url)||httpLink(source.paper_url)">
          <a v-if="httpLink(source.paper_url)" :href="httpLink(source.paper_url)" target="_blank" rel="noopener noreferrer" class="ref-link"><FileTextOutlined/>{{source.venue||t('论文','Paper','Article')}}</a>
          <span v-else>{{source.venue}}</span>
          <a v-if="httpLink(source.repo_url)" :href="httpLink(source.repo_url)" target="_blank" rel="noopener noreferrer" class="ref-link"><GithubOutlined/>{{t('源码','Source','Code')}}</a>
          <code v-if="source.commit" class="code-id" :title="source.commit">{{source.commit.slice(0,8)}}</code>
        </div>
       </div>
      </section>
     <div class="panel shortcuts" v-if="!study.retired&&(study.research?.kernel===2||study.hypotheses?.length||recorded?.trials.length||recorded?.final&&recorded.sample_count||scored||source.geometry?.length||source.pretrained?.baseline?.samples)">
     <ResearchTrail v-if="study.research?.kernel===2" compact :run="study.id" :record="study.research"/>
     <button type="button" v-if="study.hypotheses?.length" class="snapshot" @click="go('hub')">
      <ApartmentOutlined class="link-icon"/>
      <span><b>Evidence Hub</b>
       <span class="clip" :title="evidenceCounts.filter(([,v])=>v).map(([label,count])=>label+' '+count).join(' · ')"><span v-for="[label,count] in evidenceCounts.filter(([,v])=>v)" :key="label">{{label}} <strong>{{count}}</strong></span></span>
      </span>
      <ArrowRightOutlined/>
     </button>
     <button v-if="recorded?.trials.length" type="button" class="snapshot" @click="go('visual')">
      <DotChartOutlined class="link-icon"/>
      <span><b>{{t('对比候选','Compare candidates','Comparer les candidats')}}</b>
       <span>{{measure(recorded.metric)}} {{recorded.higher?'↑':'↓'}} · {{recorded.trials.length}} {{t('项方案','trials','essais')}}</span>
      </span>
      <ArrowRightOutlined/>
     </button>
     <button type="button" v-if="recorded?.final&&recorded.sample_count||scored||source.geometry?.length||source.pretrained?.baseline?.samples" class="snapshot" @click="go('gallery',recorded?'':scored?'F1':source.geometry?'':'B0')">
      <PictureOutlined class="link-icon"/>
      <span><b>{{t('样本展厅','Sample gallery','Galerie')}}</b>
       <span v-if="scored||recorded?.sample_count">{{t('测试分区 · 逐例对照','Test split · Sample pairs','Test · Exemples appariés')}} <strong>{{recorded?.sample_count??scored?.n}}</strong></span>
       <span v-else-if="source.geometry">{{source.geometry.length}} {{t('个场景 · 点云与几何误差','scenes · Point clouds and errors','scènes · Nuages et erreurs')}}</span>
       <span v-else>{{t('原模型 · 拟合集','Original · Fit split','Modèle initial · Ajustement')}} <strong>{{source.pretrained?.baseline?.n}}</strong></span>
      </span>
      <ArrowRightOutlined/>
     </button>
     </div>
      <section class="panel budget">
        <header class="row">
         <h3><SettingOutlined/>{{t('运行配置','Resources','Ressources')}}</h3>
         <button v-if="recorded" class="text-link" @click="resourcesOpen=true">{{t('详情','Details','Détails')}} <ArrowRightOutlined/></button>
        </header>
        <dl><template v-for="[key,value] in (recorded?budget.slice(0,3):budget)" :key="key"><dt>{{key}}</dt><dd>{{value}}</dd></template></dl>
      </section>
    </aside>
  </div>
  </div>
 </div>
 <Drawer v-model:open="resourcesOpen" :width="484" :title="t('运行配置','Resources','Ressources')">
  <div class="budget full-budget">
   <h3>{{title}}</h3>
   <dl><template v-for="[key,value] in budget" :key="key"><dt>{{key}}</dt><dd>{{value}}</dd></template></dl>
  </div>
 </Drawer>
 <Drawer v-if="!closed" v-model:open="continueOpen" :width="508" :title="resumeLabel" :mask-closable="!busy" :keyboard="!busy" :closable="!busy">
  <div class="project-drawer">
   <b><MathLabel :text="title"/></b>
   <Article class="note" :content="study.goal"/>
   <p v-if="frozen" class="note">{{t('候选已冻结。只可继续未完成的评分或独立审阅。','The candidate is frozen. Only pending scoring or independent review can resume.','Le candidat est figé. Seuls le calcul des scores ou l’examen indépendant peuvent reprendre.')}}</p>
   <template v-else-if="reconsider">
    <p class="note">{{t('尚未使用目标集。仅可复议一次，Agent 可提交一个已测候选或维持弃权。','The target is unused. One reconsideration is available. The agent may submit a measured candidate or abstain again.','Le jeu cible reste intact. Le chercheur peut réexaminer une fois les candidats mesurés ou maintenir son abstention.')}}</p>
    <label for="pr-reason">{{t('复议理由','Reason for reconsideration','Motif du réexamen')}}</label>
    <Textarea id="pr-reason" v-model:value="direction" :disabled="busy" :rows="3" :maxlength="8000"/>
   </template>
   <template v-else>
    <label for="pr-direction">{{t('补充目标或问题 · 可选','Further goals or questions · Optional','Complément d’objectif · Facultatif')}}</label>
    <Textarea id="pr-direction" v-model:value="direction" :disabled="busy" :rows="4" :maxlength="8000" :placeholder="t('留空沿用当前研究目标。','Leave blank to continue the original goal.','Laissez vide pour poursuivre l’objectif initial.')"/>
   </template>
   <label for="pr-extra">{{t('追加时间 (分钟)','Additional time (min)','Durée supplémentaire (min)')}}</label>
   <InputNumber id="pr-extra" v-model:value="extra" :min="1" :max="1440" :precision="0" :disabled="busy"/>
   <p v-if="!study.benchmark" class="note">{{t('正式检验只能使用剩余的未评分批次。追加时间不会重置已使用的样本。','Formal tests can use remaining unscored panels only. Extra time does not reset used samples.','Les tests exigent des lots non évalués. Le temps supplémentaire ne renouvelle pas les échantillons utilisés.')}}</p>
   <Alert v-if="issue" type="error" show-icon :message="issue"/>
  </div>
  <template #footer><div class="project-drawer"><div class="foot">
   <Button :disabled="busy" @click="continueOpen=false;issue=''">{{t('取消','Cancel','Annuler')}}</Button>
   <Button type="primary" :loading="busy" :disabled="!canResume" @click="act('resume')">{{resumeLabel}}<ArrowRightOutlined/></Button>
  </div></div></template>
 </Drawer>
</template>
<style scoped>
.objective-title{margin-bottom:14px;font-size:19px;overflow-wrap:anywhere}
.runtime{color:var(--text);font-size:13px;gap:14px;flex:none;padding:3px 4px 3px 2px;font-variant-numeric:tabular-nums}
.runtime>span{border-left:1px solid var(--line);padding-left:14px;overflow-wrap:anywhere}
.runtime b{font-size:14px}
.runtime b .anticon{color:var(--accent);margin-right:5px}
.runtime>.text-link{margin-left:auto}
.title-head{display:flex;align-items:center;gap:12px;height:68px;flex:none}
.project-title{flex:1;min-width:0}
.project-title .row{flex-wrap:nowrap;align-items:center;gap:12px}
.title-head .ant-btn{display:inline-flex;align-items:center;justify-content:center}
.title-head .ant-btn :deep(span:not(.anticon)){min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.title-head .ant-btn :deep(.anticon){flex:none}
.project-title h1{font-size:22px;line-height:1.4}
.project-title .run-status{white-space:nowrap;flex:none}
.title-head .ant-btn{text-decoration:none;max-width:210px}
.goal{display:flex;align-items:center;gap:7px;width:fit-content;max-width:100%;font-size:13px;color:var(--text);line-height:1.65;margin-top:4px}
.goal .anticon{flex:none;color:var(--muted)}
.goal .anticon:last-child{font-size:11px}
.goal:hover,.goal:hover .anticon{color:var(--accent)}
.home{height:100%;min-height:426px;display:grid;grid-template-columns:minmax(0,1fr) var(--rail);grid-template-rows:minmax(0,1fr);gap:var(--gap)}
.home>*{min-height:0;min-width:0}
.home-main{display:flex;flex-direction:column;gap:var(--gap)}
.home-main>.panel+.panel{margin:0}
.home-main .journal-scroll{scrollbar-gutter:auto}
.home-main>.study-comparison,.home-main>.findings{flex:none;max-height:47%;overflow:auto}
.home-main>.study-comparison:has(.insight){height:306px;max-height:53%}
.home-main>.study-comparison:has(.validation){height:364px;max-height:55%}
.home-main>.findings{max-height:118px}
.home aside,.journal-scroll{overflow:auto;min-height:0;overscroll-behavior:contain;scrollbar-gutter:stable}
.home aside{display:flex;flex-direction:column;gap:var(--gap);scrollbar-gutter:auto}
.home aside>.panel{margin:0;flex:none}
.home aside :deep(.box-head h3),.budget h3{font-size:15px}
.journal-pages{display:flex;flex-direction:column;min-height:0;flex:1}
.journal-pages nav{display:flex;gap:26px;align-items:center;flex:none;overflow:auto;padding:0 var(--gutter);height:54px;border-bottom:1px solid var(--line)}
.journal-pages nav button{display:flex;align-items:center;gap:7px;color:var(--muted);font-size:14px;line-height:1.5;font-weight:500;white-space:nowrap;height:100%;border-bottom:2px solid transparent}
.journal-pages nav button:hover,.journal-pages nav button[aria-pressed=true]{border-color:var(--accent);color:var(--tint)}
.journal-pages nav button .anticon{font-size:16px}
.journal-pages nav button[aria-pressed=true]{font-weight:600}
.journal-scroll{flex:1}
.journal-scroll:has(>.digest,>.story){container:journal / size}
.journal-scroll :deep(.panel){border:0;border-radius:0;margin:0;box-shadow:none}
.budget,.body,.protocol-wrap{padding:17px var(--gutter)}
.source-info .body>.row{align-items:baseline;gap:6px;flex-wrap:wrap}
.source-info .body>.row>.note{flex:none;max-width:100%}
.source-info .row>b{font-size:15px;font-weight:600}
.source-info .body>.row .note{color:var(--tint);background:var(--soft);border-radius:5px;font-size:12px;padding:2px 7px}
.source-info .model{margin-top:3px}
.samples-count{margin-top:16px;display:grid;grid-template-columns:1fr 1fr}
.samples-count>div+div{padding-left:19px;border-left:1px solid var(--line)}
.samples-count dt{color:var(--muted);font-size:12px}
.samples-count dd{font-size:20px;font-weight:600;color:var(--ink);line-height:1.35;margin-top:4px}
.budget header{justify-content:space-between}
.budget.full-budget{padding:0}
.full-budget h3{padding-bottom:14px;border-bottom:1px solid var(--line)}
.budget.full-budget dl{row-gap:18px}
.home aside>.budget dl{row-gap:clamp(8px,1.45vh,17px)}
.home aside>.budget header{padding-bottom:12px;border-bottom:1px solid var(--line)}
.focus{padding:19px var(--gutter) 24px;color:var(--text);font-size:14px}
.focus .brief{font-size:clamp(14px,1vw,16px);color:#2e425c;line-height:1.9;max-width:98ch}
.focus .brief :deep(p){color:inherit;line-height:1.92;letter-spacing:.012em;text-wrap:pretty}
.focus .brief :deep(p+p){margin-top:1em}
.focus .brief :deep(strong){font-weight:600;color:var(--ink)}
.closing{margin-top:19px;border-top:1px solid var(--line);padding-top:16px}
.closing>.row{margin-bottom:10px}
.closing h3{font-size:15px}
.closing .text-link{margin-left:auto}
.closing .narrative{max-width:94ch}
.shortcuts{display:flex;flex-direction:column}
.snapshot{display:flex;align-items:center;gap:13px;min-height:clamp(60px,7.8vh,80px);min-width:0;margin:0;padding:10px var(--gutter);font-size:12px;color:var(--muted)}
.snapshot+.snapshot{border-top:1px solid var(--line)}
.snapshot .link-icon{color:var(--tint);background:var(--soft);width:35px;height:35px;display:grid;place-items:center;border-radius:9px;flex:none;font-size:18px}
.snapshot:nth-child(2) .link-icon{color:#007c85;background:#e6f5f5}
.snapshot:nth-child(3) .link-icon{color:#6358a5;background:#f0effc}
.snapshot>span:not(.anticon){display:grid;gap:2px;min-width:0;flex:1}
.snapshot>span>span{overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.snapshot>span>span>span+span{margin-left:10px}
.snapshot b{font-size:14px}
.snapshot strong{font-size:13px;margin-left:2px}
.snapshot>.anticon:last-child{font-size:13px;color:var(--muted)}
.snapshot:hover,.snapshot:focus-visible{background:var(--canvas);outline-offset:-2px}
.snapshot:hover b,.snapshot:hover>.anticon:last-child{color:var(--tint)}
.focus .current{margin-top:17px;border-top:1px solid var(--line);padding-top:14px}
.focus .text-link{overflow-wrap:anywhere}
.focus .text-link .anticon{font-size:11px;margin-left:5px}
.live-head{margin:3px 0 16px}
.progress-note{padding:14px 17px;border-radius:9px;background:var(--canvas);line-height:1.6;margin-bottom:18px}
.progress-note .text-link{margin-bottom:6px}
.recent-findings h3{font-size:14px;margin-bottom:4px}
.recent-findings button{display:grid;grid-template-columns:max-content minmax(0,1fr) 14px;gap:12px;width:100%;align-items:baseline;text-align:left;line-height:1.6;padding:13px 0;color:var(--muted);font-size:13px;overflow-wrap:anywhere}
.recent-findings .clip-two{margin-top:4px}
.recent-findings button+button{border-top:1px solid var(--line)}
.recent-findings button:hover b,.recent-findings code{color:var(--tint)}
.nodes .node{width:100%;display:grid;grid-template-columns:minmax(75px,12%) minmax(0,1fr) auto 14px;gap:12px;align-items:center;line-height:1.6;font-size:14px;color:var(--text);padding:14px var(--gutter)}
.nodes .node+.node{border-top:1px solid #edf1f6}
.nodes .node>.anticon{font-size:11px;color:var(--muted)}
.nodes .node:hover{color:var(--accent);background:var(--canvas)}
.nodes .node .code-id{color:var(--tint)}
.budget dl{margin-top:12px;font-size:13px;display:grid;grid-template-columns:minmax(0,auto) minmax(50%,1fr);gap:9px 10px;align-items:baseline;font-variant-numeric:tabular-nums}
.budget dt{color:var(--muted);overflow-wrap:anywhere}
.budget dd{text-align:right;line-height:1.6;color:var(--ink)}
@media(max-height:840px){
 .budget,.body,.protocol-wrap{padding-block:13px}
 .budget dl{gap:9px;margin-top:11px}
 .budget h3{padding-bottom:10px}
 .samples-count{margin-top:10px}
 .home .source-info details{margin-top:7px}
 .samples-count dd{font-size:18px;margin-top:2px}
 .snapshot{min-height:54px;padding-block:6px}
 .home aside>.budget dl{gap:7px;margin-top:10px}
 .home aside>.budget header{padding-bottom:9px}
 .home .source-info .box-head{min-height:46px;padding-block:9px}
 .home aside{gap:10px}
 .home .focus{padding-block:12px}
 .journal-pages nav{height:44px}
}
.source-info .refs{border-top:1px solid var(--line);padding-top:14px;margin-top:14px}
.source-info p{margin-top:7px}
.source-info details{border-top:0;padding:0;margin-top:12px}
.source-info details[open] summary{margin-bottom:8px}
.source-info details summary{color:var(--tint)}
html[data-dual=true] .journal-pages nav{gap:15px}
html[data-dual=true] .journal-pages nav button{font-size:13px;white-space:normal;line-height:1.35}
html[data-dual=true] .journal-pages nav button .anticon{display:none}
html[data-dual=true] .snapshot>span>span{white-space:normal;overflow-wrap:anywhere}
.source-info .body b{overflow-wrap:anywhere}
@container(max-width:980px){
 .journal-pages nav{gap:12px}
 .snapshot{padding-inline:12px;gap:8px}
 .nodes .node{grid-template-columns:74px minmax(0,1fr) auto 10px;gap:8px}
}
@media(max-height:805px){
 .title-head{height:59px}
 .project-title h1{font-size:20px}
 .journal-pages nav{height:45px}
}
</style>
