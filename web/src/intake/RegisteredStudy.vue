<script setup lang="ts">
import {computed,ref,watch} from 'vue'
import {Alert,Button,Empty,Input,InputNumber,Switch,Textarea} from 'ant-design-vue'
import {AimOutlined,AppstoreOutlined,ArrowRightOutlined,CheckCircleFilled,CloudServerOutlined,DatabaseOutlined,DotChartOutlined,ProjectOutlined,ReloadOutlined,RightOutlined,ScanOutlined,SearchOutlined,SettingOutlined} from '@ant-design/icons-vue'
import {errorText,type Settings} from '../api'
import {locale,t,ui} from '../i18n'
import {projects,validLimits,type Limits,type Source} from '../projects/model'
import {searchSources} from '../projects/catalog'
import {modelName} from '../lab/research'
import {measure} from '../lab/model'
import {reuseNote} from '../projects/studyResults'
import {localBounds,size,type Capacity} from './client'

const props=defineProps<{sources:Source[],capacity?:Capacity,settings:Settings,busy:boolean,runtimeError:string}>()
const emit=defineEmits<{started:[id:string],pending:[busy:boolean],refresh:[],settings:[]}>()
const query=ref(''),selection=ref(''),issue=ref('')
const goals=ref<Record<string,string>>(Object.create(null))
const searchLabel=computed(()=>t('搜索工程、模型或数据集','Find a project, model or dataset','Projet, modèle ou données'))
const rows=computed(()=>searchSources(props.sources,query.value))
// Filtering the list must not silently change the project tied to a typed goal.
const current=computed(()=>props.sources.find(row=>row.id===selection.value))
const goal=computed(()=>goals.value[selection.value]?.trim()||'')
const limit=ref<Limits>({minutes:60,rounds:6,gpu:false,cpus:2,memory_mb:8192})
const bounds=computed(()=>localBounds(props.capacity))
const gpu=computed(()=>bounds.value.gpu)
const checking=computed(()=>!props.capacity&&!props.runtimeError)
watch(()=>props.capacity,(capacity,prior)=>{
  if(!capacity)return
  const l=limit.value
  if(!prior)l.gpu=!!gpu.value
  if(!gpu.value)l.gpu=false
  l.cpus=Math.min(l.cpus,bounds.value.cpus)
  l.memory_mb=Math.min(l.memory_mb,bounds.value.memory)
},{immediate:true})
const ready=computed(()=>!!current.value&&!!goal.value&&!props.busy&&!checking.value&&props.settings.connected&&
 validLimits(limit.value,props.capacity)&&(!limit.value.gpu||!!gpu.value))
function choose(id:string){selection.value=id;issue.value=''}
async function start(){
 if(!current.value||!ready.value)return
 issue.value=''
 emit('pending',true)
 try{
  const run=await projects.launch(current.value.id,goal.value,limit.value,ui.primary)
  emit('started',run.id)
 }catch(err){issue.value=errorText(err)}
 finally{emit('pending',false)}
}
const count=(n?:number)=>n==null?'—':n.toLocaleString(locale())
function revealCompute(event:Event){
 const panel=event.currentTarget as HTMLDetailsElement
 if(panel.open)panel.scrollIntoView({block:'nearest'})
}
function metricIcon(metric:string){
 switch(metric){
  case 'top1':case 'top5':case 'accuracy':return AppstoreOutlined
  case 'miou':case 'iou':case 'dice':return ScanOutlined
  case 'mae':case 'mse':case 'rmse':return DotChartOutlined
  default:return ProjectOutlined
 }
}
</script>
<template>
 <div class="registered-grid">
  <section class="panel sources">
   <header class="row">
    <h3><DatabaseOutlined/> {{t('本机工程','Local projects','Projets locaux')}} <small>{{rows.length}} / {{sources.length}}</small></h3>
    <div class="grow"/>
    <Input v-model:value="query" allow-clear :disabled="busy" :aria-label="searchLabel" :title="searchLabel" :placeholder="ui.secondary?t('搜索工程','Find a project','Rechercher'):searchLabel"><template #prefix><SearchOutlined/></template></Input>
   </header>
   <div class="rows">
    <div class="columns"><span>{{t('研究工程','Project','Projet')}}</span><span>{{t('数据集','Dataset','Données')}}</span><span>{{t('主指标','Metric','Mesure')}}</span></div>
    <button v-for="p of rows" :key="p.id" type="button" :aria-pressed="p.id===selection" :disabled="busy" @click="choose(p.id)">
     <span class="project-name"><component :is="metricIcon(p.metric)" class="metric-icon"/><span><b>{{p.title}}</b><small v-if="p.model&&p.model!==p.title">{{p.model}}</small></span></span>
     <span>{{p.dataset}}<small v-if="p.train_count!=null||p.test_count!=null">{{t('训练','Train','Entraînement')}} {{count(p.train_count)}} · {{t('测试','Test','Test')}} {{count(p.test_count)}}</small></span>
     <span class="metric">{{measure(p.metric)}}<span v-if="p.higher!=null">&nbsp;{{p.higher?'↑':'↓'}}</span></span>
     <CheckCircleFilled v-if="p.id===selection"/><i v-else/>
    </button>
    <Empty v-if="!rows.length" :description="t('无匹配工程','No matching projects','Aucun résultat')"/>
   </div>
  </section>
  <form class="panel launch" @submit.prevent="start">
   <header class="row">
    <h3><AimOutlined/> {{t('研究目标','Objective','Objectif')}}</h3>
    <div class="grow"/>
    <Button type="text" size="small" @click="emit('settings')">{{modelName(settings.model)}} <SettingOutlined/></Button>
   </header>
   <div class="config">
    <section v-if="current" class="selection">
     <b>{{current.title}}</b><div v-if="current.dataset!==current.title">{{current.dataset}}</div>
     <div>{{t('主指标','Metric','Mesure')}} · {{measure(current.metric)}} {{current.higher===false?'↓':current.higher?'↑':''}}</div>
     <p v-if="current.reused_benchmark!==false" class="reuse">{{reuseNote()}}</p>
     <details v-if="current.data_note"><summary>{{t('数据说明','Dataset notes','Notes sur les données')}}</summary>{{current.data_note}}</details>
    </section>
    <section v-else class="pick">
     <img src="/icons/icon_experiment_design.png" alt="">
     <b>{{t('选择一个研究工程','Select a project','Sélectionnez un projet')}}</b>
     <p class="ri-meta">{{t('从左侧选择工程，然后描述你希望改善的指标或要解决的问题。','Choose a project on the left, then describe what you want to improve.','Choisissez un projet à gauche et précisez votre objectif.')}}</p>
    </section>
    <div v-if="current">
     <label for="study-goal">{{t('目标描述','Study goal','But de l’étude')}} <small>{{goals[current.id]?.length||0}} / 4000</small></label>
     <Textarea id="study-goal" v-model:value="goals[current.id]" :disabled="busy" :maxlength="4000" :rows="4"
      :aria-label="t('研究目标','Objective','Objectif')" :placeholder="t('描述想改善的指标或要解决的问题…','Which metric or behavior should improve?','Quelle mesure ou quel comportement améliorer ?')"/>
    </div>
    <p class="ri-meta protocol">{{t('沿用已登记的数据划分与评价指标。Agent 从训练数据出发，自行提出假设和设计干预。','The agent uses the registered split and metric and develops hypotheses and interventions from training observations.','L’agent conserve le découpage et la mesure enregistrés et conçoit ses hypothèses à partir des observations d’entraînement.')}}</p>
    <details class="compute" @toggle="revealCompute">
     <summary><CloudServerOutlined/> {{t('计算资源','Compute','Ressources')}} <span class="limits">{{checking?t('检测中…','Checking…','Vérification…'):limit.gpu?'GPU':'CPU'}} · {{limit.minutes}} min</span><RightOutlined/></summary>
     <div class="fields">
      <label>{{t('时间预算','Time budget','Durée')}} · min<InputNumber v-model:value="limit.minutes" :precision="0" :min="1" :max="1440"/></label>
      <label>{{t('探索轮数上限','Max. rounds','Tours max.')}}<InputNumber v-model:value="limit.rounds" :precision="0" :min="1" :max="32"/></label>
      <label>{{t('CPU 核数','CPU cores','Cœurs CPU')}}<InputNumber v-model:value="limit.cpus" :precision="0" :min="1" :max="bounds.cpus"/></label>
      <label>{{t('内存上限','RAM limit','Mémoire')}} · MiB<InputNumber v-model:value="limit.memory_mb" :precision="0" :min="1536" :max="bounds.memory" :step="512"/></label>
     </div>
     <div class="row">
      <Switch v-model:checked="limit.gpu" aria-label="GPU" :disabled="!gpu||busy"/>
      <span class="grow">{{checking?t('正在检查 GPU…','Checking GPU…','Vérification du GPU…'):gpu?gpu.name+' · '+size(gpu.memory_mb):t('未检测到 GPU','No GPU detected','Aucun GPU détecté')}}</span>
      <Button size="small" :aria-label="t('检测环境','Check resources','Vérifier')" @click="emit('refresh')"><ReloadOutlined/></Button>
     </div>
     <Alert v-if="runtimeError" type="warning" :message="runtimeError"/>
    </details>
   </div>
   <footer>
    <Alert v-if="issue" type="error" :message="issue" show-icon/>
    <Button html-type="submit" type="primary" size="large" :loading="busy" :disabled="!ready" block>{{t('启动研究','Launch study','Lancer l’étude')}} <ArrowRightOutlined/></Button>
   </footer>
  </form>
 </div>
</template>
<style scoped>
.registered-grid{display:grid;grid-template-columns:minmax(0,1fr) clamp(370px,33%,540px);gap:var(--desk-gap);min-height:0;flex:1}
.registered-grid>.panel{display:flex;flex-direction:column;margin:0;overflow:hidden;min-height:0;min-width:0}
header{padding:11px var(--ri-gutter);min-height:60px;border-bottom:1px solid var(--line);flex:none;flex-wrap:wrap}
header .ant-input-affix-wrapper{width:43%}
header small{color:var(--muted);font-weight:400;margin-left:6px;font-variant-numeric:tabular-nums}
.launch header .ant-btn{color:var(--muted);font-size:13px}
.rows,.config{overflow:auto;overscroll-behavior:contain;flex:1;min-height:0}
.rows button,.columns{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr) minmax(0,.6fr) 18px;gap:14px;align-items:center;width:100%;padding:21px var(--ri-gutter);color:var(--text);text-align:left;line-height:1.5;overflow-wrap:anywhere}
.columns{position:sticky;top:0;background:var(--canvas);z-index:1;color:var(--muted);padding-block:11px;font-size:13px}
.rows button{border-bottom:1px solid var(--line);font-size:14px}
.rows button:hover{background:var(--canvas)}
.rows button[aria-pressed=true]{background:var(--soft);box-shadow:inset 3px 0 var(--accent);color:var(--tint)}
.rows button[aria-pressed=true] b,.rows button>.anticon{color:var(--tint)}
.project-name{display:flex;gap:13px;align-items:center}
.project-name b{color:var(--ink);font-size:15px}
.metric-icon{padding:10px;border-radius:10px;color:var(--tint);background:var(--soft);font-size:20px}
.rows button[aria-pressed=true] .metric-icon{background:#fff}
.metric{text-wrap:balance;font-size:13px;color:var(--tint);font-weight:500}
.rows small{display:block;color:var(--muted);font-size:13px;margin-top:4px;font-variant-numeric:tabular-nums}
.rows i{width:16px;height:16px;border:1px solid #b9c7da;border-radius:50%;justify-self:center}
.rows button>.anticon{font-size:17px}
.registered-grid .config{padding:20px var(--ri-gutter);display:flex;flex-direction:column;gap:18px;overflow-wrap:anywhere}
.config>*{flex:none}
.pick{text-align:center;margin:auto;padding:8px 0;max-width:290px}
.pick img{width:74px;height:74px;object-fit:contain}
.pick b{display:block;font-size:17px;color:var(--ink);margin:12px 0 7px}
.pick .ri-meta,.protocol{margin:0}
.selection{background:var(--canvas);border-radius:8px;padding:13px 16px;line-height:1.7;font-size:13px;color:var(--text)}
.selection b{font-size:15px;color:var(--ink)}
.selection details{margin-top:9px;padding:8px 0 0}
.selection details[open] summary{margin-bottom:7px}
.reuse{margin:6px 0 0;color:var(--muted);font-size:13px}
label[for=study-goal]{display:flex;align-items:center;justify-content:space-between;font-weight:500;margin-bottom:8px}
label small{font-weight:400;font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums}
summary{cursor:pointer;color:var(--tint);font-size:13px}
.compute{scroll-margin-block:14px;margin:0;padding:0;border-top:1px solid var(--line);font-size:13px;color:var(--text)}
.compute summary{display:flex;align-items:center;gap:9px;padding-top:16px;font-size:14px;color:var(--ink)}
.compute summary:hover,.compute summary .anticon:first-child{color:var(--accent)}
.compute .limits{margin-left:auto;text-align:right;color:var(--muted);font-size:13px}
.compute summary .anticon:last-child{font-size:12px;color:var(--muted)}
.compute[open] summary .anticon:last-child{transform:rotate(90deg)}
.compute[open] .row{flex-wrap:wrap}
.compute[open] .row .grow{min-width:100px}
.compute .fields{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:16px 0}
.fields label{display:grid;align-content:space-between;gap:6px;min-width:0}
.fields .ant-input-number{width:100%}
footer{padding:15px var(--ri-gutter);border-top:1px solid var(--line);flex:none}
footer .ant-alert{margin-bottom:10px;max-height:92px;overflow:auto}
@media(max-height:820px){.rows button{padding-block:16px}.registered-grid .config{gap:12px;padding-block:14px}.compute summary{padding-top:13px}}
@media(max-width:1250px){.metric-icon{display:none}.rows button,.columns{gap:10px;padding-inline:16px}}
</style>
