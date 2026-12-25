<script setup lang="ts">
import {computed,nextTick,onMounted,onScopeDispose,ref,shallowRef} from 'vue'
import {Alert,Button,Drawer,Input,Segmented,Spin,Steps,Switch,Textarea} from 'ant-design-vue'
import {ArrowRightOutlined,ArrowUpOutlined,CheckOutlined,ClockCircleOutlined,CloudServerOutlined,FlagOutlined,ForkOutlined,HistoryOutlined,PlusOutlined,ProfileOutlined,RadarChartOutlined,RightOutlined,RiseOutlined,SettingOutlined,SwapOutlined,CheckCircleFilled,FormOutlined,LockOutlined} from '@ant-design/icons-vue'
import {api,errorText,type Run,type Summary,type Settings} from '../api'
import {t,locale} from '../i18n'
import {datasets} from '../format'
import type {LabConfig} from '../lab/model'
import Article from '../components/Article.vue'
import Materials from './Materials.vue'
import Compute from './Compute.vue'
import StudyCompute from './StudyCompute.vue'
import RegisteredStudy from './RegisteredStudy.vue'
import {validLimits,type Source} from '../projects/model'
import ProtocolReview from '../projects/ProtocolReview.vue'
import {modelName} from '../lab/research'
import {compatible,execution,inRange,intake,labels,materialsReady,missingModel,observationIssue,registeredMetric,researchSpace,resourceIssue,setup,size,unresolvedSettings,type Capacity,type Draft,type Saved,type StudyMetric} from './client'
import './intake.css'

const props=defineProps<{settings:Settings,initial?:Summary,registered?:Source[]}>()
const emit=defineEmits<{created:[run:Run],started:[id:string],settings:[]}>()
const sourceMode=ref(props.registered?.length&&!props.initial?'registered':'materials')
const input=ref(setup(props.initial))
const fresh=(initial?:Summary)=>{
 const data=execution(initial)
 data.max_minutes??=60
 data.resources.timeout=300
 data.resources.gpu_memory_mb=8192
 return data
}
const plan=ref(fresh(props.initial))
const autonomous=ref(true),metric=ref<StudyMetric>()
const draft=shallowRef<Draft>()
const registeredMode=computed(()=>!!props.registered?.length&&!draft.value&&!props.initial&&sourceMode.value==='registered')
const config=shallowRef<LabConfig>()
const capacity=shallowRef<Capacity>()
const selected=ref(''), compute=ref(false), drawer=ref(false), retrieving=ref(false)
const question=ref(props.initial?.question??''), issue=ref(''), runtimeError=ref(''), configError=ref(''), listError=ref('')
const hint=ref(0)
const ideas=computed(()=>[
 {icon:FlagOutlined,title:t('目标','Goal','Objectif'),help:t('希望改进哪个指标，或解释哪类行为？','Which metric should improve, or which behavior needs an explanation?','Quelle mesure améliorer ou quel comportement expliquer ?')},
 {icon:RadarChartOutlined,title:t('已有观察','Observations','Observations'),help:t('哪些样本容易出错？有哪些现象还无法解释？','Where do errors occur? What have you observed that you cannot yet explain?','Où surviennent les erreurs ? Que reste-t-il à expliquer ?')},
 {icon:LockOutlined,title:t('约束','Constraints','Contraintes'),help:t('哪些训练条件、标注预算和评价方式必须保持不变？','Which training settings, annotation budgets or evaluation rules must stay fixed?','Quels réglages, budgets et critères faut-il préserver ?')}
])
const list=shallowRef<Saved[]>([])
const busy=ref<''|'inspect'|'restore'|'discuss'|'launch'>('')
const log=ref<HTMLElement>()
const current=computed(()=>draft.value?.directions.find(choice=>choice.id===selected.value))
const exploreLaunch=computed(()=>{
 const p=draft.value?.source_protocol
 if(!p)return false
 const native=p.inputs?.split_origin==='provided'&&!p.inputs.rows?.pilot
 return p.status!=='confirmed'||p.inputs?.split_origin==='generated'||unsupportedMetric.value||
  (native&&(!p.inputs?.reference_interface||current.value?.kind==='analyze'||!!metric.value&&metric.value!==(p.constraints?.metric?.toLowerCase())))
})
const unsupportedMetric=computed(()=>{
  const d=draft.value
  return d?.source_protocol?.status==='confirmed'&&!!d.source_protocol.constraints?.metric&&!registeredMetric(d)&&current.value?.kind!=='analyze'
})
const ready=computed(()=>!busy.value&&materialsReady(input.value,config.value,autonomous.value))
const canSend=computed(()=>!!props.settings.connected&&!!question.value.trim()&&!busy.value&&(!!draft.value||ready.value))
const observation=computed(()=>!autonomous.value&&current.value?.kind==='analyze'&&draft.value?observationIssue(draft.value,plan.value):'')
const space=computed(()=>!autonomous.value&&draft.value&&current.value?researchSpace(draft.value,current.value,plan.value):undefined)
const firstLayerNote=computed(()=>{
  const d=draft.value
  if(autonomous.value||!d||current.value?.kind!=='analyze'||plan.value.use_model)return ''
  return compatible(d,true)?
    t('默认观察输入特征。若目标是首层表征，请在资源设置中勾选「使用导入权重提取表征」。','Input features are selected. To inspect the first layer, select “Extract representations using imported weights” in the compute settings.','Les variables d’entrée sont sélectionnées. Pour la première couche, cochez « Extraire les représentations avec les poids importés » dans les ressources.'):
    t('当前只能观察输入特征。首层分析需要兼容的权重文件，仅提供代码无法计算激活。','Only input features are available. First-layer analysis requires compatible weights. Source code alone does not supply activations.','Seules les variables d’entrée sont disponibles. L’analyse de la première couche exige des poids compatibles. Le code seul ne suffit pas.')
})
const unresolved=computed(()=>autonomous.value&&draft.value&&current.value?unresolvedSettings(draft.value,current.value,metric.value):[])
const canLaunch=computed(()=>{
  const p=plan.value,r=p.resources
  if(autonomous.value){
    const cap=capacity.value
    return !!draft.value&&!draft.value.run_id&&!!current.value&&!busy.value&&props.settings.connected&&!unresolved.value.length&&(!unsupportedMetric.value||!!metric.value)&&
      p.max_minutes!=null&&validLimits({minutes:p.max_minutes,rounds:p.rounds,cpus:r.cpus,memory_mb:r.memory_mb,gpu:r.gpu},cap)&&
      inRange(r.timeout,15,1800)&&
      (!r.gpu||inRange(r.gpu_memory_mb,512,cap?.gpus?.[0]?.memory_mb||0))
  }
  return !!draft.value&&!draft.value.run_id&&!!current.value&&!observation.value&&!busy.value&&props.settings.connected&&
    !missingModel(draft.value,current.value,p)&&(!p.use_project||draft.value.task!=='restoration'||!!p.training_target)&&
    inRange(p.rounds,1,32)&&(p.max_minutes===null||inRange(p.max_minutes,1,1440))&&!resourceIssue(r,capacity.value,draft.value.dataset!=='npz')&&
    (r.location==='ssh'?p.cloud_confirmed:!!capacity.value?.available&&(!r.torch||capacity.value.torch))
})
const kindIcon={optimize:RiseOutlined,intervene:ForkOutlined,analyze:RadarChartOutlined}
const stages=computed(()=>[
 {title:t('材料','Materials','Données')},{title:t('目标','Goal','Objectif')},{title:t('资源','Compute','Ressources')}
])
let capacityRead:AbortController|undefined
onScopeDispose(()=>capacityRead?.abort())
async function refresh(){
  capacityRead?.abort()
  capacityRead=new AbortController()
  const {signal}=capacityRead
  runtimeError.value=''
  try{
    const cap=await intake.capacity(signal)
    if(signal.aborted)return
    capacity.value=cap
    const r=plan.value.resources
    if(!compute.value&&cap.available&&r.location==='local'){
      r.cpus=Math.max(1,Math.min(cap.cpus,r.cpus))
      r.memory_mb=Math.min(cap.memory_mb,r.memory_mb)
      if(cap.gpus?.length)r.gpu_memory_mb=Math.min(cap.gpus[0].memory_mb,r.gpu_memory_mb)
    }
  }catch(e){if(!signal.aborted)runtimeError.value=errorText(e)}
}
async function loadConfig(){
  configError.value=''
  try{config.value=await api.openlab()}catch(e){configError.value=errorText(e)}
}
onMounted(()=>{void loadConfig();void refresh()})
function reset(keep=false){
  if(busy.value)return
  question.value=keep?question.value||draft.value?.messages.find(m=>m.role==='user')?.content||'':''
  draft.value=undefined
  issue.value=selected.value=''
  compute.value=false
  if(!keep){input.value=setup()}
  plan.value=fresh();metric.value=undefined;autonomous.value=true
  void refresh()
}
function scrollRecent(selector=''){
  nextTick(()=>{
    const box=log.value
    if(!box)return
    const target=selector&&box.querySelector(selector)
    box.scrollTop=target?target.getBoundingClientRect().top-box.getBoundingClientRect().top+box.scrollTop-20:box.scrollHeight
  })
}
async function drafts(){
  drawer.value=true
  retrieving.value=true
  listError.value=''
  try{list.value=await intake.drafts()}catch(e){listError.value=errorText(e)}
  finally{retrieving.value=false}
}
async function restore(id:string){
  if(busy.value)return
  busy.value='restore'
  listError.value=''
  try{
    const item=await intake.restore(id)
    if(item.run_id){emit('created',await api.run(item.run_id));return}
    draft.value=item
    input.value={dataset:item.dataset,seed:item.seed??undefined,files:{}}
    plan.value=fresh();metric.value=undefined;autonomous.value=!!item.autonomous_lab
    issue.value=question.value=selected.value=''
    compute.value=drawer.value=false
    scrollRecent(item.messages.length?'.ri-dialog.assistant:last-of-type':'.ri-findings')
    void refresh()
  }catch(e){listError.value=errorText(e)}
  finally{busy.value=''}
}
function resetChoice(){
 const p=plan.value
 metric.value=undefined
 p.title=current.value?.title.slice(0,160)??''
 p.cloud_confirmed=p.use_model=p.use_code=p.use_project=false
 p.native_entry=''
 p.training_target=undefined
}
async function inspect(chat=false){
  if(busy.value||(!draft.value&&!ready.value)||(chat&&!canSend.value))return
  issue.value=''
  try{
    if(!draft.value){
      busy.value='inspect'
      draft.value=await intake.create(input.value,autonomous.value)
    }
    if(chat){
      busy.value='discuss'
      scrollRecent()
      draft.value=await intake.discuss(draft.value.id,question.value.trim())
      selected.value=question.value=''
      resetChoice()
    }
  }catch(e){issue.value=errorText(e)}
  finally{
    busy.value=''
    if(!issue.value)scrollRecent(chat?'.ri-dialog.assistant:last-of-type':'.ri-findings')
  }
}
function choose(index:string){
  if(selected.value===index)return
  selected.value=index
  resetChoice()
  nextTick(()=>{
    const box=log.value, goal=box?.querySelector('.ri-goals button[aria-pressed=true]')
    if(!box||!goal)return
    const panel=box.getBoundingClientRect(), card=goal.getBoundingClientRect()
    if(card.bottom>panel.bottom||card.top<panel.top)
      box.scrollTop+=Math.min(card.bottom-panel.bottom+12,card.top-panel.top-12)
  })
  if(current.value?.kind==='analyze'){
    plan.value.resources.torch=false
    plan.value.resources.gpu=false
  }
}
function step(next:boolean){
  if(next&&autonomous.value){plan.value.max_minutes??=60;plan.value.resources.location='local'}
  compute.value=next;issue.value=''
  if(next)nextTick(()=>{if(log.value)log.value.scrollTop=0})
  else scrollRecent('.ri-goals button[aria-pressed=true]')
}
function enter(event:KeyboardEvent){
  if(event.key!=='Enter'||event.shiftKey||event.isComposing||event.keyCode===229)return
  event.preventDefault()
  void inspect(true)
}
async function launch(){
  if(!canLaunch.value||!draft.value)return
  issue.value=''
  busy.value='launch'
  try{
    const run=autonomous.value?
      await intake.autonomous(draft.value,selected.value,plan.value,current.value?.kind==='analyze'?undefined:metric.value):
      await intake.launch(draft.value,selected.value,plan.value)
    emit('created',run)
  }
  catch(e){issue.value=errorText(e)}
  finally{busy.value=''}
}
</script>
<template>
 <div class="page ri">
  <header class="ri-top">
   <h1><FormOutlined/> {{t('新建研究','New study','Nouvelle étude')}}</h1>
   <Segmented v-if="registered?.length&&!draft&&!initial" v-model:value="sourceMode" :disabled="!!busy" :options="[
     {value:'registered',label:t('已登记工程','Registered projects','Projets enregistrés')},
     {value:'materials',label:t('自备材料','My materials','Mes données')}
   ]"/>
   <Steps v-else size="small" class="ri-stages" :current="compute?2:draft?1:0" :items="stages"/>
   <div class="grow"/>
   <Button v-if="draft" type="text" :disabled="!!busy" @click="reset()"><PlusOutlined/>{{t('新草稿','New draft','Nouveau brouillon')}}</Button>
   <Button type="text" :disabled="!!busy" @click="drafts"><HistoryOutlined/>{{t('立项草稿','Drafts','Brouillons')}}</Button>
  </header>
  <Alert type="error" show-icon v-if="configError&&!registeredMode" :message="configError">
    <template #action><Button size="small" @click="loadConfig">{{t('重试','Retry','Réessayer')}}</Button></template>
  </Alert>
  <Alert type="warning" show-icon v-if="!settings.connected" :message="t('可先在本机检查材料。与助理讨论前，请连接在线模型。','Inspect your materials locally. Connect a model to discuss goals.','Analysez les données localement. Connectez un modèle pour discuter des objectifs.')">
    <template #action><Button size="small" @click="emit('settings')">{{t('设置','Settings','Paramètres')}}</Button></template>
  </Alert>
  <RegisteredStudy v-if="registered?.length&&!draft&&!initial" v-show="registeredMode" :sources="registered" :capacity="capacity" :settings="settings" :busy="!!busy" :runtime-error="runtimeError" @refresh="refresh" @settings="emit('settings')" @pending="busy=$event?'launch':''" @started="emit('started',$event)"/>
  <div class="ri-grid" v-if="!registeredMode">
   <section class="ri-desk panel">
    <div class="ri-byline">
     <img v-if="draft" alt="" src="/agents/agent_grounding.png"/>
     <img v-else alt="" src="/icons/icon_hypothesis.png"/>
     <b>{{t('立项助理','Study assistant','Assistant de recherche')}}</b>
     <div class="grow"/>
     <button type="button" @click="emit('settings')" :aria-label="t('模型设置','Model settings','Paramètres du modèle')">
      <i class="beacon" :class="{completed:settings.connected}"/>{{modelName(settings.model)}} <SettingOutlined/>
     </button>
    </div>
    <div class="ri-authoring">
    <div class="ri-log" ref="log" :class="{fresh:!draft&&!compute}" :aria-busy="!!busy">
     <div v-if="draft&&current&&compute" :inert="!!busy||undefined">
      <StudyCompute v-if="autonomous" v-model:metric="metric" :default-metric="registeredMetric(draft)" :protocol="draft.source_protocol" :unsupported-metric="unsupportedMetric" :goal="current.kind" :sample="draft.dataset!=='npz'" :plan="plan" :capacity="capacity" @refresh="refresh"/>
      <Compute v-else :draft="draft" :goal="current" :plan="plan" :capacity="capacity" :busy="!!busy" @back="step(false)" @refresh="refresh"/>
     </div>
     <div v-else-if="!draft" class="ri-intro">
      <div class="intro-lead">
       <img class="ri-assistant" src="/agents/agent_grounding.png" alt="">
       <div>
        <h2>{{t('你想研究什么？','What would you like to investigate?','Que souhaitez-vous étudier ?')}}</h2>
        <p>{{t('先说目标或问题。助理会结合研究材料与你确认判断依据。','Start with a goal or a question. The assistant will review your materials and help define success.','Indiquez un objectif ou une question. L’assistant vous aidera à définir les critères après analyse.')}}</p>
       </div>
      </div>
      <div class="ri-hints">
       <div role="group" :aria-label="t('撰写提示','Writing tips','Conseils de rédaction')">
        <button v-for="(idea,i) in ideas" :key="i" type="button" :aria-pressed="i===hint" @click="hint=i"><component :is="idea.icon"/>{{idea.title}}</button>
       </div>
       <p aria-live="polite">{{ideas[hint].help}}</p>
      </div>
      <p v-if="initial" class="ri-meta">{{t('已复制问题、数据集和预算。请重新添加私有材料，并确认目标。','Question, dataset and budget copied. Reattach private files and confirm your goal.','Question, données et budget copiés. Ajoutez vos fichiers privés et confirmez votre objectif.')}}</p>
     </div>
     <template v-else>
      <details class="ri-findings" :open="!draft.messages.length">
        <summary><CheckCircleFilled/>{{t('材料分析','Material analysis','Analyse des données')}} · {{datasets[draft.dataset]}}<RightOutlined/></summary>
        <Article :content="draft.summary"/>
      </details>
      <div class="ri-dialog" v-for="(msg,i) in draft.messages" :key="i" :class="msg.role">
        <b v-if="msg.role==='assistant'">{{t('立项助理','Assistant','Assistant')}}</b>
        <Article :content="msg.content"/>
      </div>
      <div class="ri-dialog user" v-if="busy==='discuss'"><Article :content="question"/></div>
      <p v-if="!draft.messages.length&&!busy" class="ri-welcome">{{t('你最关心哪些表现，或希望哪些部分保持不变？','What matters most to you? What needs to stay unchanged?','Que souhaitez-vous observer ou préserver ?')}}</p>
      <section class="ri-goals" v-if="draft.directions.length&&busy!=='discuss'">
       <h3>{{t('选择本次研究目标','Choose a goal','Choisissez un objectif')}}</h3>
       <button v-for="d in draft.directions" :key="d.id" type="button" :aria-pressed="selected===d.id" @click="choose(d.id)">
        <component :is="kindIcon[d.kind]"/>
        <div class="ri-goal-body"><b>{{d.title}}</b><small>{{labels[d.kind]}}</small>
         <Article :content="d.objective"/>
         <div v-if="selected===d.id" class="ri-conditions">
           <strong>{{t('判断依据','Success criteria','Critères')}}</strong><Article :content="d.success"/>
           <strong>{{t('研究范围','Scope','Périmètre')}}</strong><Article :content="d.scope"/>
         </div>
        </div>
        <i><CheckOutlined v-if="selected===d.id"/></i>
       </button>
      </section>
     </template>
    </div>
    <div v-if="!compute" class="ri-compose">
     <p class="ri-thinking" v-if="busy==='inspect'||busy==='discuss'" role="status">
      <Spin size="small"/>{{busy==='inspect'?t('正在本机解析材料…','Inspecting materials locally…','Analyse locale des données…'):t('正在结合材料梳理研究目标…','Reviewing possible goals…','Analyse des objectifs possibles…')}}
     </p>
     <div class="ri-box">
      <Textarea v-model:value="question" :disabled="!!busy" :bordered="false" :maxlength="4000" :auto-size="{minRows:draft?2:3,maxRows:6}"
       :aria-label="t('研究意图','Research intent','Intention de recherche')" @keydown="enter"
       :placeholder="draft?t('继续补充你想研究的问题或限制…','Add a detail or constraint…','Précisez la question ou les contraintes…'):t('描述你希望实现的目标、已观察到的现象或希望保留的约束…','Describe your goal, what you observed or the constraints you want to keep…','Indiquez votre objectif, vos observations ou les contraintes à respecter…')"/>
      <div class="row">
       <span class="ri-meta">Shift + Enter {{t('换行','new line','nouvelle ligne')}}</span>
       <div class="grow"/>
       <span v-if="question.length>3500" class="ri-meta">{{question.length}} / 4000</span>
       <Button type="primary" :disabled="!canSend" :loading="busy==='discuss'" @click="inspect(true)">{{draft?t('发送','Send','Envoyer'):t('分析并讨论','Discuss','Discuter')}}<ArrowUpOutlined/></Button>
      </div>
     </div>
     <p class="ri-meta ri-disclosure"><LockOutlined/> {{autonomous?t('材料先在本机分析。讨论时向模型发送消息、材料摘要及相关论文和代码片段。','Local inspection comes first. Discussion sends your message, summaries and related paper and code excerpts to the model.','Analyse locale. La discussion transmet messages, résumés et extraits pertinents au modèle.'):t('发送时先在本机分析，再将材料摘要与消息发给在线模型。','Only summaries and messages are sent for discussion.','Seuls les résumés et messages sont envoyés pour la discussion.')}}</p>
    </div>
    </div>
    <Alert v-if="issue" class="ri-alert" type="error" show-icon :message="issue" closable @close="issue=''"/>
   </section>
   <section class="ri-side panel" :class="{'ri-confirm':compute&&autonomous}">
     <div v-if="!draft" class="row ri-auto">
       <div class="grow"><b>{{t('自主实验','Autonomous experiments','Expériences autonomes')}}</b>
        <p class="ri-meta">{{autonomous?t('在本机沙箱内编写并运行实验。','Run in a local sandbox.','Expériences en local.'):t('使用兼容模式，保留原有研究流程。','Use the earlier workflow in compatibility mode.','Utiliser le parcours antérieur en mode compatible.')}}</p>
       </div>
       <Switch v-model:checked="autonomous" :disabled="!!busy" :aria-label="t('自主实验','Autonomous experiments','Expériences autonomes')"/>
     </div>
     <Materials v-if="!compute" :autonomous="autonomous" :config="config" :input="input" :draft="draft" :working="!!busy" :ready="ready" :loading="busy==='inspect'" @inspect="inspect(false)" @change="reset(true)"/>
     <div v-else class="ri-project">
      <h3><ProfileOutlined/>{{t('立项确认','Study summary','Résumé')}}</h3>
      <label>{{t('研究名称','Study title','Nom de l’étude')}}<Input v-model:value="plan.title" :maxlength="160" :disabled="!!busy" :placeholder="current?.title"/></label>
      <p v-for="m in draft?.materials" :key="m.kind" class="ri-meta"><b>{{labels[m.kind]}}</b> {{m.name}}</p>
     </div>
     <ProtocolReview v-if="autonomous&&draft?.source_protocol" :key="draft.id" :source="draft.source_protocol" :draft-id="draft.id" :metric="current?.kind==='analyze'?undefined:metric||registeredMetric(draft)" :disabled="!!busy" @saved="draft=$event;metric=undefined"/>
     <section class="ri-decision" v-if="draft">
      <div class="row ri-subtitle"><h3><FlagOutlined/>{{t('研究目标','Goal','Objectif')}}</h3><div class="grow"/><Button type="text" size="small" v-if="compute" @click="step(false)" :disabled="!!busy"><SwapOutlined/>{{t('更改','Change','Changer')}}</Button></div>
      <template v-if="current">
        <b>{{current.title}}</b>
        <details v-if="compute&&autonomous" class="ri-goal-notes">
          <summary>{{t('目标、判断依据与范围','Objective, criteria and scope','Objectif, critères et périmètre')}}</summary>
          <Article :content="current.objective"/>
          <Article :content="current.success"/>
          <Article :content="current.scope"/>
        </details>
        <Article v-else :content="current.objective"/>
        <Alert v-if="firstLayerNote" class="ri-layer-note" type="warning" show-icon :message="firstLayerNote"/>
        <p v-if="compute&&!autonomous" class="ri-meta">{{current.kind==='intervene'?t('满足条件后进行一次独立验证。','One independent validation if eligible.','Une validation indépendante si les critères sont remplis.'):t('只做诊断，保留独立目标数据。','Diagnosis only. Holdout stays unused.','Diagnostic uniquement. Les données de validation restent intactes.')}}</p>
      </template>
      <p v-else class="ri-meta">{{draft?.directions.length?t('请从对话中选择一个方向，或继续补充需求。','Select one direction or continue the discussion.','Choisissez une piste ou poursuivez la discussion.'):t('讨论后，助理会给出可选方向。','The assistant will suggest goals after your message.','L’assistant proposera des pistes après votre message.')}}</p>
     </section>
     <section class="ri-allocation" v-if="current">
      <h3><CloudServerOutlined/>{{t('实验资源','Compute','Ressources')}}</h3>
      <p v-if="!compute" class="ri-meta">{{t('确认目标后设置时间预算和本机算力。','Confirm your goal to set local resources and a time budget.','Confirmez votre objectif pour définir les ressources et la durée.')}}</p>
      <template v-else-if="autonomous">
       <p v-if="draft?.dataset!=='npz'" class="ri-meta">{{t('内置示例','Built-in example','Exemple intégré')}}</p>
       <p>{{plan.resources.gpu?'GPU · ':''}}{{plan.resources.cpus}} CPU · {{size(plan.resources.memory_mb)}} RAM · {{plan.max_minutes}} min</p>
       <p class="ri-meta">{{t('仅上传可分享的材料。研究模型将看到相关源码片段、命令输出和统计摘要。请移除凭据。','Shareable files only. The model sees relevant code, command output and summaries. Remove credentials.','Joignez des fichiers partageables sans identifiants. Le modèle reçoit des extraits de code, sorties et résumés.')}}</p>
       <Alert v-if="runtimeError" type="info" show-icon :message="runtimeError"/>
      </template>
      <template v-else>
       <div v-if="space" class="ri-space" role="status">
        <div>{{space.label}} <strong>{{space.shape}}</strong></div>
        <span>{{space.detail}}</span>
       </div>
       <p>{{plan.resources.location==='local'?t('本机','Local','Local'):plan.resources.host||'SSH'}} · {{plan.resources.cpus}} CPU · {{size(plan.resources.memory_mb)}} RAM</p>
       <p v-if="plan.resources.torch">{{plan.resources.gpu?'GPU · '+size(plan.resources.gpu_memory_mb):'CPU'}} · {{t('训练轮次','Epochs','Époques')}} {{plan.resources.epochs??(draft?.dataset==='npz'?t('待核对','To review','À vérifier'):t('沿用示例','Use example','Selon l’exemple'))}}</p>
       <p>{{plan.rounds}} {{t('轮探索','rounds','tours')}} · {{plan.resources.timeout}} s {{t('每次','per run','par essai')}}<span v-if="plan.max_minutes"> · {{plan.max_minutes}} min</span></p>
       <Alert type="warning" show-icon v-if="observation" :message="observation"/>
       <Alert type="warning" show-icon v-if="runtimeError&&plan.resources.location==='local'" :message="runtimeError"/>
       <p class="ri-meta">{{t('启动时创建独立沙箱。在线研究员可见知识片段、生成代码与统计反馈。','Launch creates a sandbox. The model receives research excerpts, generated code and statistics.','Un environnement isolé sera créé. Le modèle reçoit les extraits, le code généré et les statistiques.')}}</p>
      </template>
     </section>
     <div v-if="draft" class="ri-next">
      <p v-if="compute&&unresolved.length" class="pending-settings" role="status">{{t('请核对并补充','Review and supply','Vérifiez et complétez')}} · {{unresolved.join(' / ')}}</p>
      <Button type="primary" size="large" block v-if="!compute" :disabled="!current||!!busy" @click="step(true)">{{t('确认目标，配置资源','Confirm goal & set limits','Confirmer et configurer')}}<ArrowRightOutlined/></Button>
      <Button type="primary" size="large" block v-else :disabled="!canLaunch" :loading="busy==='launch'" @click="launch">{{exploreLaunch?t('启动探索','Start exploration','Lancer l’exploration'):t('确认并启动研究','Launch study','Lancer l’étude')}}<ArrowRightOutlined/></Button>
     </div>
   </section>
  </div>
  <Drawer v-model:open="drawer" :width="460" :title="t('立项草稿','Study drafts','Brouillons')">
    <Spin v-if="retrieving"/>
    <Alert v-if="listError" type="error" show-icon :message="listError"/>
    <div v-else-if="!retrieving&&!list.length" class="ri-drafts-empty">
     <img alt="" src="/icons/icon_hypothesis.png">
     <b>{{t('暂无立项草稿','No study drafts','Aucun brouillon')}}</b>
     <p>{{t('检查材料后，草稿会保存在本机。','Drafts are saved locally after inspection.','Les brouillons sont enregistrés après l’analyse.')}}</p>
    </div>
    <button class="ri-saved" v-for="item in list" :key="item.id" :disabled="!!busy" @click="restore(item.id)">
      <ClockCircleOutlined/><span class="grow">{{item.title||t('未命名研究','Untitled study','Étude sans titre')}}<small>{{new Date(item.updated_at).toLocaleString(locale())}}</small></span><RightOutlined/>
    </button>
  </Drawer>
 </div>
</template>
