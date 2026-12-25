<script setup lang="ts">
import {computed,ref,watch} from 'vue'
import {Alert,Button,Checkbox,Input,InputNumber,Segmented,Select,Switch} from 'ant-design-vue'
import {ApiOutlined,ArrowLeftOutlined,CloudServerOutlined,DesktopOutlined,FieldTimeOutlined,NodeIndexOutlined} from '@ant-design/icons-vue'
import {errorText} from '../api'
import {t} from '../i18n'
import ProjectScan from './ProjectScan.vue'
import ResearchModes from '../lab/ResearchModes.vue'
import {intake,compatible,dimensions,limits,resourceIssue,size,type Capacity,type Direction,type Draft,type Execution} from './client'

const props=defineProps<{draft:Draft,goal:Direction,plan:Execution,capacity?:Capacity,busy:boolean}>()
const emit=defineEmits<{back:[],refresh:[]}>()
const r=computed(()=>props.plan.resources)
const max=computed(()=>limits(props.capacity,r.value))
const issue=computed(()=>resourceIssue(r.value,props.capacity,props.draft.dataset!=='npz'))
const remote=computed(()=>r.value.location==='ssh')
const analysis=computed(()=>props.goal.kind==='analyze')
const device=computed(()=>props.capacity?.gpus?.[0])
const modelReady=computed(()=>compatible(props.draft,analysis.value))
const hasModel=computed(()=>props.draft.materials.some(m=>m.kind==='model'))
const codeShape=computed(()=>dimensions(props.draft.facts?.code_shape))
const project=computed(()=>props.draft.facts?.project)
const checking=ref(false)
const checked=ref<{available:boolean,detail:string}>()
let key=0
watch(r,()=>{checked.value=undefined;key++},{deep:true})
watch(()=>[r.value.host,r.value.location,props.plan.use_model,props.plan.use_code],()=>{props.plan.cloud_confirmed=false})
function initialize(source:'code'|'model'|'project',checked:boolean){
  props.plan.use_code=source==='code'&&checked
  props.plan.use_model=source==='model'&&checked
  props.plan.use_project=source==='project'&&checked
  if(!props.plan.use_project)props.plan.native_entry=''
  props.plan.training_target=undefined
  if(props.plan.use_project)train(true)
}
function train(v:boolean){
  r.value.torch=v
  if(!v){r.value.gpu=false;initialize('model',false)}
  else if(r.value.memory_mb<1536)r.value.memory_mb=2048
}
async function check(){
  const current=key
  checking.value=true
  try{
    const result=await intake.check(r.value)
    if(current===key)checked.value=result
  }catch(e){
    if(current===key)checked.value={available:false,detail:errorText(e)}
  }finally{checking.value=false}
}
</script>
<template>
 <div class="ri-compute" :inert="busy||undefined">
  <button type="button" class="text-link ri-back" @click="emit('back')"><ArrowLeftOutlined/> {{t('返回讨论','Back to discussion','Retour à la discussion')}}</button>
  <ResearchModes v-model="plan.research_mode"/>
  <h3>{{t('计算环境','Compute environment','Environnement de calcul')}}</h3>
  <div class="ri-machines">
    <button v-for="site in (['local','ssh'] as const)" :key="site" type="button" :disabled="site==='ssh'&&plan.use_project" :aria-pressed="site===r.location" @click="r.location=site">
      <component :is="site==='local'?DesktopOutlined:CloudServerOutlined"/>
      <span><strong>{{site==='local'?t('我的电脑','This computer','Cet ordinateur'):t('远程服务器','Remote server','Serveur distant')}}</strong>
       <small>{{site==='local'?'Docker · Linux':'Docker · SSH'}}</small></span>
    </button>
  </div>
  <template v-if="remote">
    <label class="ri-host">{{t('SSH 主机别名','SSH host alias','Alias SSH')}}
      <Input v-model:value="r.host" :maxlength="120" placeholder="lab-gpu" autocomplete="off" spellcheck="false"/>
    </label>
    <p class="ri-meta">{{t('先在本机配置 SSH 别名和密钥登录。远端需有 Docker 和实验镜像，请勿在此填写密码或密钥。','Configure an SSH alias and key authentication locally. The server needs Docker and the experiment image. Never paste credentials here.','Configurez localement l’alias SSH et l’accès par clé. Docker et l’image doivent être installés sur le serveur. Ne saisissez aucun secret ici.')}}</p>
   <Checkbox v-model:checked="plan.cloud_confirmed" class="ri-send-approval" :disabled="!r.host.trim()">
    {{t('我允许将本次实验所需的代码与输入数据传送到','I authorize sending the experiment code and inputs to','J’autorise le transfert du code et des données nécessaires vers')}} <strong>{{r.host||'SSH'}}</strong>
   </Checkbox>
  </template>
  <div v-else class="ri-capacity">
    <span v-if="!capacity">{{t('检测本机资源…','Checking local resources…','Détection des ressources locales…')}}</span>
    <span v-else-if="capacity.cpus">{{capacity.cpus}} CPU · {{size(capacity.memory_mb)}} RAM<span v-if="device"> · {{device.name}} ({{size(device.memory_mb)}})</span></span>
    <Button type="link" size="small" @click="emit('refresh')">{{t('重新检测','Refresh','Actualiser')}}</Button>
  </div>
  <Alert v-if="!remote&&capacity&&!capacity.available" type="warning" show-icon :message="capacity.detail"/>
  <section v-if="project" class="ri-takeover" :class="{selected:plan.use_project}">
    <Checkbox :checked="plan.use_project" :disabled="remote||analysis" @change="e=>initialize('project',e.target.checked)">
     <strong>{{t('接管 PyTorch 工程','Take over PyTorch project','Prendre en charge le projet PyTorch')}}</strong>
    </Checkbox>
    <ProjectScan :facts="project"/>
    <p v-if="analysis||remote" class="ri-meta">{{t('仅本机训练可接管工程。请选择本机及优化或干预目标。','Takeover requires local training and a performance or intervention goal.','La prise en charge exige un entraînement local et un objectif de performance ou d’intervention.')}}</p>
    <template v-else>
     <div class="ri-route" v-if="plan.use_project">
      <strong>{{t('原生训练','Native training','Entraînement natif')}}</strong>
       <p>{{t('Agent 在拟合区调用工程的训练入口，跟踪加载器、反向传播与优化器。请提供完整的本地训练依赖。','The agent runs your training entry on the fit split and traces loaders, backward passes and optimizer steps. Provide local dependencies.','L’agent exécute l’entrée sur la partition d’entraînement et suit chargement, rétropropagation et optimisation. Fournissez les dépendances locales.')}}</p>
       <template v-if="draft.task==='restoration'">
        <strong>{{t('原工程的训练目标','Original training target','Cible de l’entraînement initial')}}</strong>
        <Select v-model:value="plan.training_target" :placeholder="t('待核对','To review','À vérifier')" :options="[
          {value:'paired',label:t('配对监督','Paired labels','Paires supervisées')},
          {value:'input',label:t('自重建','Input only','Entrée seule')}]"/>
        <p>{{plan.training_target==='input'
          ?t('隔离干净标签。训练、内验、探查与校准仅接收输入。','Clean labels stay out of training, validation, probing and calibration.','Les cibles propres restent hors entraînement, validation, analyse et calibrage.')
          :plan.training_target==='paired'
          ?t('以提供的目标数组监督训练。','Train against the supplied paired labels.','Entraînement supervisé par les cibles fournies.')
          :t('请核对原工程使用的训练目标。','Check the original training target.','Vérifiez la cible d’entraînement initiale.')}}</p>
       </template>
       <label>{{t('入口与训练条件（可选，将发送给模型）','Entry and training notes (optional, sent to model)','Entrée et consignes (facultatives, transmises au modèle)')}}
        <Input.TextArea v-model:value="plan.native_entry" :maxlength="600" :auto-size="{minRows:2,maxRows:5}" autocomplete="off" spellcheck="false"
          :placeholder="t('例如 train.main，输入为 1×28×28，保留原调度。留空由 Agent 定位。','e.g. train.main, input 1×28×28, keep scheduler. Leave blank for auto-detection.','Ex. train.main, entrée 1×28×28, conserver le planificateur. Laissez vide pour la détection automatique.')"/>
       </label>

     </div>
     <p class="ri-meta">{{t('仅在本机隔离 Docker 内运行。在线研究员可见结构、调用签名、控制流摘要、统计与生成代码。原始源码留在本机。','Runs in isolated local Docker. The agent receives structure, signatures, control flow summaries, statistics and generated code. Original source stays local.','Exécution dans Docker local isolé. L’agent reçoit structure, signatures, flux de contrôle résumés, statistiques et code généré. Les sources restent locales.')}}</p>
     <p class="ri-meta">{{project.checkpoint?t('严格加载所附权重。请确保它们未接触评估样本。','Strictly load the attached weights. Use only weights unexposed to evaluation data.','Chargement strict des poids joints. Utilisez des poids non exposés aux données d’évaluation.'):t('使用工程自身的初始化。','Initialize weights with the project’s own code.','Initialisation des poids par le projet.')}}</p>
    </template>
  </section>
  <section class="ri-setup">
   <h3><NodeIndexOutlined/>{{t('允许哪些计算？','Which computations are allowed?','Quels calculs autoriser ?')}}</h3>
   <p v-if="analysis" class="ri-meta">{{t('表征分析只观察已有结构，使用 CPU，不训练或更新权重。','Representation analysis uses the CPU and leaves the weights unchanged.','L’analyse des représentations utilise le CPU et conserve les poids existants.')}}</p>
   <template v-else>
    <div class="ri-option">
     <div><b>{{t('神经网络训练','Neural network training','Entraînement de réseaux')}}</b>
      <p class="ri-meta">{{r.torch?t('在隔离环境中使用 PyTorch 训练。','Train with PyTorch in isolation.','Entraînement PyTorch en environnement isolé.'):t('关闭时仅运行常规数值实验。','Off for standard numerical experiments.','Désactivez pour les expériences numériques classiques.')}}</p></div>
     <Switch :disabled="plan.use_project" :checked="r.torch" :aria-label="t('神经网络训练','Neural network training','Entraînement de réseaux')" @change="v=>train(!!v)"/>
    </div>
    <div v-if="r.torch" class="ri-option">
     <div><b>{{t('训练设备','Device','Appareil')}}</b>
      <p class="ri-meta" v-if="!device&&!remote">{{t('未检测到可用显卡。','No GPU detected.','Aucun GPU détecté.')}}</p></div>
     <Segmented :value="r.gpu?'cuda':'cpu'" :options="[{value:'cpu',label:'CPU'},{value:'cuda',label:'GPU',disabled:!remote&&!device}]" @change="v=>r.gpu=v==='cuda'"/>
    </div>
    <Alert v-if="!remote&&r.torch&&capacity&&!capacity.torch" type="warning" show-icon :message="t('本机还未准备好训练镜像，请先检查环境。','Check the runtime before training.','Vérifiez l’environnement avant l’entraînement.')"/>
   </template>
   <div v-if="hasModel&&!plan.use_project&&(!project?.checkpoint||modelReady)" class="ri-model">
    <Checkbox v-if="modelReady&&(analysis||r.torch)" :checked="plan.use_model" @change="e=>initialize('model',e.target.checked)">
     {{analysis?t('使用导入权重提取表征','Extract representations using imported weights','Extraire les représentations avec les poids importés'):t('从导入的检查点开始训练','Train from the imported checkpoint','Démarrer avec les poids importés')}}
     <small v-if="!analysis&&draft.facts?.shape.length" class="ri-shape">{{dimensions(draft.facts.shape)}}</small>
    </Checkbox>
    <p class="ri-meta" v-if="!modelReady">{{t('检查点与本任务不兼容，保留为分析材料。','The checkpoint is incompatible and will only inform the discussion.','Le modèle incompatible est conservé à titre documentaire.')}}</p>
    <p v-else-if="!analysis&&!r.torch" class="ri-meta">{{t('启用训练后可选择从导入权重开始。','Enable training to start from imported weights.','Activez l’entraînement pour utiliser les poids importés.')}}</p>
    <p v-else class="ri-meta">{{t('只使用未接触过评估样本的权重。若无法确认，请保留未勾选状态。','Only use weights that have never seen the evaluation data. If uncertain, leave unchecked.','Utilisez uniquement des poids jamais exposés aux données d’évaluation. En cas de doute, ne cochez pas.')}}</p>
   </div>
   <div v-if="!analysis&&r.torch&&codeShape&&!plan.use_project" class="ri-code">
    <Checkbox :checked="plan.use_code" @change="e=>initialize('code',e.target.checked)">
     {{t('按代码中的网络结构初始化','Initialize from the structure in the code','Initialiser selon la structure du code')}} <small class="ri-shape">{{codeShape}}</small>
    </Checkbox>
    <p class="ri-meta">{{t('仅采用静态识别的层宽，使用新初值。上传的源码不会执行。','Use the detected layer widths with fresh weights. Uploaded code is never executed.','Seules les dimensions identifiées sont reprises, avec de nouveaux poids. Le code fourni ne sera pas exécuté.')}}</p>
   </div>
  </section>
  <section class="ri-setup">
   <div class="ri-check">
     <h3><FieldTimeOutlined/>{{t('最多可使用多少资源？','What are the limits?','Quelles limites fixer ?')}}</h3>
     <Button size="small" :loading="checking" :disabled="!!issue" @click="check"><ApiOutlined/>{{t('检查运行环境','Check runtime','Tester l’environnement')}}</Button>
     <span v-if="checked" role="status" :class="checked.available?'ri-ok':'ri-error'">{{checked.detail}}</span>
   </div>
   <div class="ri-numbers">
    <label>{{t('CPU 核数','CPU cores','Cœurs CPU')}}<InputNumber v-model:value="r.cpus" :min="1" :max="max.cpus" :precision="0"/></label>
    <label>{{t('内存','RAM','RAM')}}<InputNumber v-model:value="r.memory_mb" :min="max.minMemory" :max="max.memory" :step="512" :precision="0" addon-after="MiB"/></label>
    <label v-if="r.torch">{{t('原训练轮次','Source epochs','Époques initiales')}}<InputNumber v-model:value="r.epochs" :placeholder="draft.dataset==='npz'?t('待核对','To review','À vérifier'):t('沿用示例','Use example','Selon l’exemple')" :min="1" :max="500" :precision="0"/></label>
    <label v-if="r.gpu">{{t('显存','GPU memory','Mémoire GPU')}}<InputNumber v-model:value="r.gpu_memory_mb" :min="512" :max="max.gpu" :step="512" :precision="0" addon-after="MiB"/></label>
    <label>{{t('单次运行','Per execution','Par exécution')}}<InputNumber v-model:value="r.timeout" :min="15" :max="1800" :step="15" :precision="0" addon-after="s"/></label>
    <label>{{t('探索轮数','Rounds','Tours')}}<InputNumber v-model:value="plan.rounds" :min="1" :max="32" :precision="0"/></label>
    <label>{{t('探索时限','Exploration time','Durée totale')}}<InputNumber :value="plan.max_minutes??undefined" @change="v=>plan.max_minutes=typeof v==='number'?v:null" :min="1" :max="1440" :precision="0" addon-after="min" :placeholder="t('不限','No limit','Illimitée')"/></label>
   </div>
   <p class="ri-meta">{{t('每轮可修订研究计划。探索时限在步骤之间检查，已开始的步骤和留出验证可继续完成。','Plans may change each round. Time is checked between steps. Active steps and holdout validation can finish.','Le plan peut évoluer à chaque tour. Le temps est vérifié entre les étapes. Le calcul en cours et la validation peuvent se terminer.')}}</p>
   <Alert v-if="issue" type="warning" show-icon :message="issue"/>
  </section>
 </div>
</template>
<style scoped>
.ri-machines button:disabled{opacity:.5;cursor:not-allowed}
.ri-takeover{border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:14px 0}
.ri-takeover.selected{border-color:var(--accent);background:color-mix(in srgb,var(--soft) 32%,white)}
.ri-takeover .ri-meta{margin-bottom:0}
.ri-route{margin:12px 0;padding:12px 14px;background:white;border:1px solid var(--halo);border-radius:8px}
.ri-route label,.ri-route p{display:block;margin-top:10px;line-height:1.7;font-size:13px}
.ri-route :deep(textarea){margin-top:5px}
</style>
