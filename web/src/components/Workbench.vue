<script setup lang="ts">
import Article from './Article.vue'
import MathLabel from './MathLabel.vue'
import {t} from "../i18n"
import {computed,defineAsyncComponent,ref} from 'vue'
import {Select,Tabs,TabPane,Button,Alert,Empty,Drawer} from 'ant-design-vue'
import {ArrowUpOutlined,NodeIndexOutlined,CopyOutlined,RightOutlined,DatabaseOutlined,ClockCircleOutlined,FileTextOutlined,ApartmentOutlined,ReadOutlined,ExperimentOutlined,HistoryOutlined,DotChartOutlined,BulbOutlined} from '@ant-design/icons-vue'
import type {Experiment,Run,RunEvent} from '../api'
import {objectiveTitle,datasets,elapsed,expKinds,hypStates,methodLabel,pct,states,strategies,timestamp} from '../format'
import UnitLinks from './UnitLinks.vue'
import Overview from './Overview.vue'
import Evidence from './Evidence.vue'
const Hub=defineAsyncComponent(()=>import('../evidence/EvidenceHub.vue'))
const VisualSession=defineAsyncComponent(()=>import('./VisualSession.vue'))
const props=defineProps<{run:Run,section?:string}>()
const emit=defineEmits<{knowledge:[id:string],copy:[]}>()
const sections=computed(()=>[
 {key:'overview',title:t('研究首页','Overview','Aperçu'),icon:ReadOutlined},
 {key:'evidence',title:t('证据图谱','Evidence Hub','Graphe de preuves'),icon:ApartmentOutlined},
 {key:'visual',title:t('可视化实验室','Visual lab','Visualisation'),icon:DotChartOutlined},
 {key:'hypotheses',title:t('假设与方法','Hypotheses','Hypothèses'),icon:BulbOutlined},
 {key:'experiments',title:t('实验与审计','Experiments','Expériences'),icon:ExperimentOutlined},
 {key:'trace',title:t('运行轨迹','Activity','Activité'),icon:HistoryOutlined}
])
function responseNotes(value:unknown) {
 if(typeof value==='string')return [{title:t('模型答复','Model reply','Réponse du modèle'),text:value}]
 if(!value||typeof value!=='object')return []
 const source=value as Record<string,unknown>
 const fields={interpretation:t('解读','Interpretation','Interprétation'),alternative:t('其他解释','Alternative','Autre explication'),reason:t('修订依据','Rationale','Justification')}
 return Object.entries(fields).flatMap(([key,title])=>{
   const text=source[key]
   return typeof text==='string'&&text.trim()?[{title,text}]:[]
 })
}
const stages = computed(()=>props.run.interactions?.map((it,i)=>({...it, seq:i,notes:responseNotes(it.response)})).reverse()??[])
const roles:Record<string,string>={get explore(){return t('构建初始假设','Initial hypothesis','Hypothèse initiale')},get execute(){return t('执行诊断','Run diagnostic','Diagnostic')},get revise(){return t('审阅证据并修订假设','Review and revise','Examiner et réviser')},get intervene(){return t('执行独立干预','Run holdout test','Test indépendant')},get interpret(){return t('解读结果','Interpret results','Interprétation')}}
const tools:Record<string,string>={get read_units(){return t('查阅单元与边界','Read units and scope','Unités et portée')},get inspect_audit(){return t('阅读独立审计','Read audit','Lire l’audit')},get search_units(){return t('检索知识库','Search library','Chercher dans la base')},get read_method(){return t('读取方法','Read method','Lire la méthode')},get execute_trial(){return t('执行已登记实验','Run registered experiment','Exécuter l’expérience inscrite')}}
const tab=computed(()=>sections.value.find(x=>x.key===props.section)?.key||'overview')
const detail=ref<RunEvent>()
const card=ref(false),picked=ref(''),hypId=ref('')
const selected=computed(()=>props.run.experiments.find(e=>e.id===picked.value)??props.run.experiments.at(-1))
const currentHyp=computed(()=>props.run.hypotheses.find(h=>h.id===hypId.value)??props.run.hypotheses.at(-1))
const controls:Record<string,string>={get random_projection(){return t('同维随机投影','Rank-matched random projection','Projection aléatoire de même rang')},get random_channels(){return t('等量随机通道','Matched random channels','Autant de canaux aléatoires')},get label_permutation(){return t('标签置换','Label permutation','Permutation des étiquettes')}}
type Tool = NonNullable<Run['interactions']>[number]['tools'][number]
function toolLabel(tool:Tool){
 const {method_id,id,experiment_id,query}=tool.args
 const raw=tool.result as {title?:string}|null
 return [method_id||id||experiment_id||query||(Array.isArray(tool.args.unit_ids)?tool.args.unit_ids.join(', '):''),raw?.title].filter(Boolean).join(' · ')
}
function experimentTitle(exp:Experiment){
 return [exp.id,expKinds[exp.kind],exp.hypothesis_id].filter(Boolean).join(' · ')
}

function go(key:string){location.hash='run/'+props.run.id+'/'+key}
function jumpHypothesis(id:string){hypId.value=id;go('hypotheses')}
function jump(e:Experiment){picked.value=e.id;go('experiments')}
</script>
<template>
 <div class="page workbench">
  <div class="row run-title"><h1>{{run.title}}</h1>
   <span class="run-status" :class="run.status"><i class="beacon" :class="run.status"/>{{states[run.status]}}</span>
   <div class="grow"/><Button type="text" @click="card=true"><FileTextOutlined/>{{t('任务详情','Study details','Détails')}}</Button>
  </div>
  <div class="row run-meta">
   <span><DatabaseOutlined/> {{ datasets[run.dataset] }}</span><i/>
   <span>{{run.goal==='diagnosis'?t('表征诊断','Diagnostics','Diagnostic'):t('诊断与干预验证','Intervention study','Étude d’intervention')}}</span><i/>
   <span>{{run.mode==='offline'?t('离线模式','Offline','Hors ligne'):run.model}}{{run.mode==='auto'?t(' · 自动模式',' · Auto',' · Auto'):''}}</span><i/>
   <span v-if="run.budget">{{objectiveTitle(run.objective)}} · {{run.budget.used}} / {{run.budget.limit}} {{t('轮','rounds','tours')}}</span><i v-if="run.budget"/>
   <span><ClockCircleOutlined/> {{elapsed(run)}}</span>
  </div>
  <Alert v-if="run.error" show-icon type="error" :message="run.error"/>
  <Alert v-if="run.model_issue && run.model_issue!==run.error" show-icon type="warning" :message="run.model_issue"/>
  <Tabs :active-key="tab" @change="go(String($event))" class="study-tabs" :tab-bar-gutter="26">
   <TabPane v-for="s in sections" :key="s.key"><template #tab><component :is="s.icon"/><span>{{s.title.split(" (")[0]}}<small v-if="s.title.includes(' (')">({{s.title.split(" (")[1]}}</small></span></template></TabPane>
  </Tabs>
  <section class="results">
    <Overview v-if="tab==='overview'" :run="run" @knowledge="emit('knowledge',$event)" @go="go" @hypothesis="jumpHypothesis" @inspect="jump"/>
    <Hub v-if="tab==='evidence'" :run="run" @hypothesis="jumpHypothesis" @inspect="jump" @knowledge="emit('knowledge',$event)"/>
    <VisualSession v-if="tab==='visual'" :key="run.id" :id="run.id" :run="run" :online="run.mode!=='offline'"/>
    <template v-if="tab==='hypotheses'">
     <Empty v-if="!run.hypotheses.length" :description="t('尚未形成研究假设','No hypothesis yet','Aucune hypothèse')"/>
     <div v-if="run.hypotheses.length>6" class="subnav">
       <Select style="min-width:305px" :aria-label="t('切换假设','Hypothesis','Hypothèse')" :value="currentHyp?.id" :options="run.hypotheses.map(h=>({value:h.id,label:[h.id,strategies[h.strategy],h.rank+' D',hypStates[h.status]].join(' · ')}))" @change="k=>hypId=String(k)"/>
       <Button @click="go('evidence')"><ApartmentOutlined/>{{t('对比各轮','Compare rounds','Comparer les tours')}}</Button>
     </div>
     <div class="subnav" v-else-if="run.hypotheses.length"><Button v-for="h in run.hypotheses" :key="h.id" :type="h.id===currentHyp?.id?'primary':'default'" @click="hypId=h.id">{{h.id}} · {{strategies[h.strategy]}}</Button></div>
     <div class="proposal" v-for="hyp in currentHyp?[currentHyp]:[]" :key="hyp.id" :id="'hyp-'+hyp.id">
      <div><section class="panel inset"><div class="row"><h3><img class="pro-icon" src="/icons/icon_hypothesis.png" alt=""/>{{ hyp.id }} · {{ strategies[hyp.strategy] }}</h3><span class="small-note">{{t('保留','Retain','Garder')}} {{ pct(hyp.fraction) }}</span><div class="grow"/><span class="label" :class="{yes:hyp.status==='supported'}">{{ hypStates[hyp.status] }}</span></div>
      <Article class="claim" :content="hyp.claim"/>
      <dl class="desc">
       <dt>{{t('预测','Prediction','Prédiction')}}</dt><dd><Article :content="hyp.prediction"/></dd>
       <dt>{{t('边界','Limits','Limites')}}</dt><dd><Article :content="hyp.limit"/></dd>
       <template v-if="hyp.outcome"><dt>{{t('实测','Observed','Mesures')}}</dt><dd><Article :content="hyp.outcome"/></dd></template>
      </dl>
      <details v-if="hyp.reason"><summary>{{hyp.origin==='model'?t('模型选择依据','Model rationale','Justification'):t('选择依据','Rationale','Justification')}}</summary><Article :content="hyp.reason"/></details>
      <details v-if="hyp.draft"><summary>{{t('模型原始提议','Original proposal','Proposition initiale')}}</summary><Article :content="hyp.draft.claim"/><Article :content="hyp.draft.prediction"/><Article :content="hyp.draft.limit"/></details>
      <div class="row residual"><Button v-for="exp in run.experiments.filter(e=>e.hypothesis_id===hyp.id)" :key="exp.id" @click="jump(exp)">{{ experimentTitle(exp) }} <RightOutlined/></Button></div>
      </section>
      <UnitLinks :run="run" :h="hyp" @knowledge="emit('knowledge',$event)"/></div>
      <div class="panel inset hyp-route" v-for="(r,i) in run.routes.filter(x=>x.hypothesis_id===hyp.id)" :key="i">
       <div class="row"><h3><NodeIndexOutlined/> {{t('方法路由','Method routing','Sélection des méthodes')}}</h3><span class="small-note">{{ r.complete?t('方法组合齐备','All roles assigned','Rôles attribués'):t('当前组合不完整','Missing roles','Rôles à pourvoir') }}</span></div>
       <dl class="desc">
        <template v-for="(v,k) in {[t('主方法','Primary','Principale')]:r.specialist,[t('基线','Baseline','Référence')]:r.baseline,[t('独立复核','Cross-check','Contre-vérification')]:r.confirmation}" :key="k">
         <dt>{{ k }}</dt><dd><button class="text-link" v-if="v" @click="emit('knowledge',v)">{{ r.candidates.find(c=>c.id===v)?.title || v }} <ArrowUpOutlined :rotate="45"/></button><span v-else>{{t('未选择','None','Aucun')}}</span></dd>
        </template>
        <dt>{{t('对照','Controls','Contrôles')}}</dt><dd>{{ r.controls.map(c=>controls[c]||c).join(t('、',', ',', ')) || t('未设置','None','Aucun') }}</dd>
       </dl>
       <details v-if="r.units.length"><summary>{{t('来源研究单元','Source units','Unités sources')}} · {{ r.units.length }}</summary>
        <div class="route-box" v-for="unit in r.units" :key="unit.id">
          <button class="text-link" @click="emit('knowledge',unit.id)">{{ unit.id }} · {{ unit.title }} <ArrowUpOutlined :rotate="45"/></button>
          <Article class="small-note" :content="unit.summary"/>
        </div>
       </details>
       <details v-if="r.candidates.length"><summary>{{t('候选方法','Candidate methods','Méthodes candidates')}} · {{ r.candidates.length }}</summary>
        <div class="route-box" v-for="c in r.candidates" :key="c.id">
         <div class="row"><button class="text-link" @click="emit('knowledge',c.id)">{{ c.id }} · {{ c.title }}</button><span class="label" :class="{yes:c.eligible}">{{ c.eligible?t('符合前提','Eligible','Admissible'):t('前提未满足','Unmet prerequisites','Prérequis non satisfaits') }}</span></div>
         <div v-if="c.source" class="small-note"><button class="text-link" @click="emit('knowledge',c.source.unit_id)">{{ c.source.unit_id }}</button><Article :content="c.source.evidence"/></div>
         <p class="small-note">{{ c.conditions.map(t=>t.title+(t.value===1?' ✓':t.value===0?' ×':' ?')).join(t('、',', ',', ')) }}</p>
        </div>
       </details>
      </div>
     </div>
    </template>

    <template v-if="tab==='experiments'">
     <Empty v-if="!selected" :description="t('尚无实验记录','No experiments yet','Aucune expérience')"/>
     <template v-else>
      <div class="subnav" v-if="run.experiments.length>7">
       <Select style="min-width:340px" :aria-label="t('切换实验','Experiment','Expérience')" :value="selected.id" :options="run.experiments.map(e=>({value:e.id,label:[experimentTitle(e),methodLabel(run,e),e.protocol.rank?e.protocol.rank+' D':''].filter(Boolean).join(' · ')}))" @change="k=>picked=String(k)"/>
       <Button @click="go('evidence')"><ApartmentOutlined/>{{t('证据图谱','Evidence Hub','Graphe de preuves')}}</Button>
      </div>
      <div v-else class="subnav"><Button v-for="e in run.experiments" :key="e.id" :type="e.id===selected.id?'primary':'default'" @click="picked=e.id">{{experimentTitle(e)}}</Button></div>
      <div class="panel"><Evidence :key="selected.id" :exp="selected" :method="methodLabel(run,selected)" :run-id="run.id" full @knowledge="emit('knowledge',$event)"/></div>
      <UnitLinks :run="run" :exp="selected" @knowledge="emit('knowledge',$event)"/>
     </template>
    </template>
    <div class="journal" v-if="tab==='trace'">
     <section class="panel block">
      <h3>{{t('模型与工具调用','Model & tools','Modèle et outils')}}</h3>
      <p class="muted">{{run.mode==='offline'?t('离线模式未请求模型。','Offline. No model requests.','Hors ligne. Aucun appel.'):run.model+' · '+run.usage.requests+t(' 次请求 · ',' calls · ',' appels · ')+run.usage.tokens.toLocaleString()+t(' tokens · 最新在前',' tokens · newest first',' tokens · récents en premier')}}</p>
      <article v-for="it in stages" :key="it.seq">
       <h3><span class="small-note">{{t('第 '+it.round+' 轮','Round '+it.round,'Tour '+it.round)}}</span>{{roles[it.role]||it.role}}<div class="grow"/><span class="small-note">{{it.calls?.length||0}} {{t('次请求','calls','appels')}}</span></h3>
       <Article v-if="it.issue" :content="it.issue"/>
       <dl v-if="it.notes.length" class="desc">
        <template v-for="note in it.notes" :key="note.title"><dt>{{note.title}}</dt><dd><Article :content="note.text"/></dd></template>
       </dl>
       <details v-for="(tool,i) in it.tools" :key="i"><summary>{{tools[tool.name]||tool.name}}　{{toolLabel(tool)}}</summary><pre>{{JSON.stringify(tool,null,2)}}</pre></details>
       <details v-if="it.response||it.calls?.length"><summary>{{t('查看响应与用量','Response and usage','Réponse et consommation')}}</summary><pre>{{JSON.stringify({response:it.response,calls:it.calls},null,2)}}</pre></details>
      </article>
      <Empty v-if="!run.interactions?.length" :description="t('本研究尚无模型调用记录','No model calls yet','Aucun appel au modèle')"/>
     </section>
     <section class="panel block">
      <h3>{{t('研究日志','Study log','Journal')}}</h3>
      <p class="muted">{{t('最新记录在前，点击查看完整输出','Newest first. Select a record for details.','Sélectionnez une entrée pour afficher les détails.')}}</p>
      <button v-for="(event,i) in [...run.events].reverse()" :key="event.time+i" class="event" @click="detail=event">
       <div class="row"><b><MathLabel :text="event.title"/></b><time>{{ timestamp(event.time) }}</time></div><p><MathLabel :text="event.summary"/></p>
      </button>
     </section>
    </div>
  </section>
 </div>
 <Drawer :open="!!detail" :title="detail?.title" :width="548" @close="detail=undefined">
  <template v-if="detail">
   <div class="small-note">{{ timestamp(detail.time,true) }} <span v-if="detail.round"> · {{t('第 '+detail.round+' 轮','Round '+detail.round,'Tour '+detail.round)}}</span></div>
   <Article class="detail-lead" :content="detail.summary"/>
   <template v-if="detail.details&&Object.keys(detail.details).length"><h3>{{t('执行详情','Execution details','Détails d’exécution')}}</h3><pre>{{ JSON.stringify(detail.details,null,2) }}</pre></template>
  </template>
 </Drawer>
 <Drawer v-model:open="card" :title="t('研究任务卡','Study details','Fiche d’étude')" :width="500">
  <h3>{{ run.title }}</h3><Article class="detail-lead" :content="run.question"/>
  <dl class="desc">
   <dt>{{t('数据集','Dataset','Données')}}</dt><dd>{{ datasets[run.dataset] }}</dd>
   <dt>{{t('任务目标','Objective','Objectif')}}</dt><dd>{{ run.goal==='diagnosis'?t('表征诊断','Diagnostics','Diagnostic'):t('诊断并验证干预','Diagnose and test','Diagnostic et vérification') }}</dd>
   <dt>{{t('方法偏好','Method','Méthode')}}</dt><dd>{{ strategies[run.strategy] }}</dd>
   <dt>{{t('保留比例','Retention','Part retenue')}}</dt><dd>{{ run.fraction?pct(run.fraction):t('自主选择','Automatic','Automatique') }}</dd>
   <dt>{{t('随机种子','Seed','Graine')}}</dt><dd>{{ run.seed }}</dd>
   <dt>{{t('探索目标','Search mode','Exploration')}}</dt><dd>{{objectiveTitle(run.objective)}}</dd>
   <dt v-if="run.budget">{{t('活跃时间','Active time','Temps actif')}}</dt><dd v-if="run.budget">{{run.budget.active_seconds.toFixed(1)}} s {{run.max_minutes?' / '+run.max_minutes+' min':''}}</dd>
   <dt>{{t('研究轮数','Rounds','Itérations')}}</dt><dd>{{t('最多 '+run.rounds+' 轮','Up to '+run.rounds+' rounds',run.rounds+' tours max.')}}</dd>
   <dt>{{t('创建时间','Created','Création')}}</dt><dd>{{ new Date(run.created_at).toLocaleString('zh-CN') }}</dd>
   <dt>{{t('规划模式','Planning','Planification')}}</dt><dd>{{ run.mode==='offline'?t('本地策略','Local policy','Stratégie locale'):run.model }}</dd>
   <dt>{{t('模型用量','Model usage','Consommation')}}</dt><dd>{{ run.usage.requests }} {{t('次请求','calls','appels')}} · {{ run.usage.tokens.toLocaleString() }} tokens</dd>
  </dl>
  <details v-if="run.card"><summary>{{t('任务接口与数据划分','Task and data splits','Tâche et partitions')}}</summary><pre>{{ JSON.stringify(run.card,null,2) }}</pre></details>
  <Button @click="emit('copy')"><CopyOutlined/> {{t('复用研究配置','Reuse settings','Réutiliser la configuration')}}</Button>
 </Drawer>
</template>
<style scoped>
.journal .kb-article{border:0;margin:0;padding:0}
</style>
