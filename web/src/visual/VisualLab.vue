<script setup lang="ts">
import Article from '../components/Article.vue'
import {computed, ref, watch} from 'vue'
import {Alert, Button, Drawer, Empty, Input, Select, Spin, Tooltip} from 'ant-design-vue'
import {ApartmentOutlined, DotChartOutlined, BarChartOutlined, FunctionOutlined,
  NodeIndexOutlined, RobotOutlined, ArrowRightOutlined, ReadOutlined, ExperimentOutlined, SendOutlined} from '@ant-design/icons-vue'
import type {Run} from '../api'
import {experiments,isView,views,actionTitle,nextView,type MethodPanel,type GuideAction,type View,type VisualData,type VisualBrief} from './model'
import {t} from '../i18n'
import Trace from './Trace.vue'
import Structure from './Structure.vue'
import Cloud from './Cloud.vue'
import Probability from './Probability.vue'
import Method from './Method.vue'
import './visual.css'

const props=withDefaults(defineProps<{
  data:VisualData
  run?:Run
  busy?:boolean
  selected?:string
  brief?:VisualBrief|null
  guiding?:boolean
  guideError?:string
  allowGuide?:boolean
}>(),{allowGuide:true})
const emit=defineEmits<{select:[id:string],guide:[question:string]}>()
const modes={trace:NodeIndexOutlined,model:ApartmentOutlined,representation:DotChartOutlined,probability:BarChartOutlined,method:FunctionOutlined}
const view=ref<View>('model')
const panel=ref<MethodPanel>('basis')
const spatialPanel=ref('orbit')
const tour=ref<number>()
const journey=computed(()=>props.brief?.actions?.filter(action=>actionTitle(action,props.data))??[])
const available=computed(()=>Object.keys(views).filter(isView).filter(v=>v!=='trace'||props.data.layers.every(l=>l.neighborhood)))
function navigate(key:View){
 view.value=key
 agentOpen.value=false
 tour.value=undefined
}
function launch(action:GuideAction,i:number){
 const destination=nextView(action,props.data)
 if(!destination)return
 navigate(destination.view)
 tour.value=i
 if(destination.layer){
  layerId.value=destination.layer
  spatialPanel.value=action.kind==='layer'?'plane':action.kind
 }
 if(destination.panel)panel.value=destination.panel
 if(destination.id!==undefined)sampleId.value=destination.id
}
const model=()=>props.data.layers.find(l=>l.id===props.data.card.site)??props.data.layers[0]
const layerId=ref(model()?.id ?? '')
const layer=computed(()=>props.data.layers.find(l=>l.id===layerId.value)??model())
const sampleId=ref<number>()
const agentOpen=ref(false)
const composing=ref(false)
const question=ref('')
const studies=computed(()=>experiments(props.run))
const selectedId=computed(()=>props.selected??props.data.method?.experiment_id??'')
const options=computed(()=>[
  {value:'',label:t('初始化 · 原模型','Original model','Modèle initial')},
  ...studies.value.map(e=>{
    const specialist=e.protocol.methods?.specialist
    const name=props.run?.routes.find(r=>r.hypothesis_id===e.hypothesis_id)?.candidates.find(c=>c.id===specialist)?.title
    return {value:e.id,label:[(e.id===props.run?.selection?.evidence?'✓ ':'')+e.id,e.protocol.rank && (e.protocol.rank+' D'),name||specialist].filter(Boolean).join(' · ')}
  })
])
const suggestions=computed<Record<View,string>>(()=>({
  trace:t('各层近邻同类率如何变化？请建议应该追踪哪类样本。','How does class agreement change between layers? Which example should I follow?','Comment évolue la concordance entre couches ? Quel exemple suivre ?'),
  model:t('哪一层最值得观察？它怎样影响分类输出？','Which layer should I inspect and why?','Quelle couche examiner et pourquoi ?'),
  representation:t('请比较这一层二维与三维的解释方差，带我查看三维分布和原始通道。','Compare 2D and 3D variance. Show the 3D view and channels.','Comparez la variance en 2D et 3D. Montrez la vue 3D et les canaux.'),
  probability:t('预测中是否存在过度自信的迹象？','Do these predictions suggest overconfidence?','Ces prédictions suggèrent-elles un excès de confiance ?'),
  method:t('二维投影是否掩盖了变化？请比较全维误差与概率总变差，带我查看变化最大的样本。','What is hidden by the 2D view? Compare reconstruction error with TV and show the largest change.','Que masque la vue 2D ? Comparer erreur et variation totale, puis montrer le plus grand écart.')
}))
const linkViews=computed(()=>[...new Set(props.brief?.views.filter(isView))].filter(key=>key!=='method'||props.data.method))
function openAgent(){
  question.value=''
  composing.value=!props.brief
  agentOpen.value=true
}
function ask(){
  if(!props.allowGuide||props.guiding||!question.value.trim())return
  const scope=views[view.value]+(view.value==='representation'||view.value==='model'?' · '+layer.value?.title:'')
  emit('guide','['+scope+'] '+question.value.trim())
}
function inspect(id:number){
  sampleId.value=id
  view.value='probability'
}
watch(()=>props.run?.id,()=>{layerId.value=model()?.id??'';view.value='model';sampleId.value=undefined})
watch(()=>props.brief,brief=>{tour.value=undefined;if(brief){question.value='';composing.value=false}})
watch(()=>props.data,()=>{
  tour.value=undefined
  if(panel.value==='impact'&&!props.data.method?.impact)panel.value='basis'
  if(!props.data.layers.some(l=>l.id===layerId.value)) layerId.value=model()?.id??''
  if(sampleId.value!==undefined&&!props.data.probabilities.samples.some(s=>s.id===sampleId.value)) sampleId.value=undefined
})
</script>

<template>

  <div class="vis-lab">
   <div class="vl-toolbar">
    <div class="vl-tabs" role="group" :aria-label="t('可视化视角','Views','Vues')">
     <button v-for="k in available" :title="views[k]" :key="k" type="button"
       :class="{chosen:view===k}" :aria-pressed="view===k" @click="navigate(k)">
      <component :is="modes[k]"/><span>{{ views[k] }}</span>
     </button>
    </div>
    <div class="vl-controls">
     <Select v-if="studies.length" :aria-label="t('切换诊断实验','Select experiment','Choisir une expérience')" :value="selectedId" :options="options"
       :disabled="busy||guiding" :dropdown-match-select-width="false" class="vl-exp" @change="id=>emit('select',String(id))"/>
     <Button v-if="allowGuide||brief" class="vl-agent" @click="openAgent">
      <RobotOutlined/>{{guiding?t('正在解读','Reading','Analyse'):brief?t('Agent 解读','Guide','Guide'):t('可视化 Agent','Visual agent','Assistant')}}
     </Button>
    </div>
   </div>
   <div class="vl-journey" v-if="journey.length">
    <span><RobotOutlined/> {{t('跟随解读','Guided tour','Visite guidée')}}</span>
    <button v-for="(action,i) in journey" :key="action.kind+i" @click="launch(action,i)" :aria-pressed="tour===i"><b>{{i+1}}</b>{{actionTitle(action,data)}}</button>
   </div>
   <Spin :spinning="!!busy" :delay="160">
    <Structure v-if="view==='model'&&layer" :data="data" :layer="layer" :sample-id="sampleId" @choose="id=>sampleId=id" @select="id=>layerId=id" @inspect="view='representation'"/>
    <Cloud v-else-if="view==='representation'&&layer" v-model:panel="spatialPanel" :data="data" :layer="layer" :sample-id="sampleId" @choose="id=>sampleId=id" @select="id=>layerId=id" @inspect="inspect"/>
    <Trace v-else-if="view==='trace'&&available.includes('trace')" :data="data" :sample-id="sampleId"
      @choose="id=>sampleId=id" @inspect="inspect" @locate="id=>{layerId=id;navigate('representation')}"/>
    <Probability v-else-if="view==='probability'" :key="String(tour)" :data="data" @trace="id=>{sampleId=id;navigate('trace')}" :sample-id="sampleId" @choose="id=>sampleId=id"/>
    <Method v-else-if="view==='method'&&data.method" :data="data" :method="data.method" v-model:panel="panel" :sample-id="sampleId" @choose="id=>sampleId=id" @inspect="inspect"/>
    <div v-else class="vl-wait">
     <Empty :image="Empty.PRESENTED_IMAGE_SIMPLE">
      <template #description>
       <strong>{{t('查看数学方法怎样改变表征','Inspect the transformation','Examiner la transformation')}}</strong>
       <p v-if="studies.length">{{t('选择一项诊断实验，比较投影前后的样本位置与方向权重。','Select a diagnostic experiment to compare sample positions and axis weights before and after projection.','Choisissez une expérience pour comparer positions et poids avant et après projection.')}}</p>
       <p v-else>{{t('先完成一项诊断实验，这里就会显示实际的投影矩阵和表征变化。','Run a diagnostic to inspect its projection matrix and representation changes.','Lancez un diagnostic pour voir la matrice et les changements de représentation.')}}</p>
      </template>
      <Button v-if="studies.length" type="primary" :disabled="busy||guiding" @click="emit('select',studies[0].id)">
       <ExperimentOutlined/>{{t('查看变换','View transformation','Voir la transformation')}} · {{studies[0].id}}
      </Button>
      <Button v-else @click="view='representation'">{{t('先查看初始表征','View original','Voir les données initiales')}} <ArrowRightOutlined/></Button>
     </Empty>
    </div>
   </Spin>
   <div class="vl-source">
    <Tooltip :title="t('各层降维仅在拟合集上拟合。所有预测与投影均来自诊断集，目标留出集未参与这些图表。','Layer projections are fitted on the fitting split. All plots show diagnostic samples and exclude holdout data.','Les projections sont ajustées sur le jeu d’ajustement. Seuls les exemples de diagnostic sont affichés.')">
      <span><ReadOutlined/> {{t('数据范围','Scope','Périmètre')}}</span>
    </Tooltip>
    <span>{{t('拟合','Fit','Ajustement')}} {{ data.card.splits.train.toLocaleString() }}</span>
    <span>{{t('诊断','Diagnostic','Diagnostic')}} {{ data.card.splits.diagnostic.toLocaleString() }}</span>
    <span>{{t('图中不含留出样本','Held-out data excluded','Jeu réservé exclu')}}</span>
   </div>
   <Drawer v-if="agentOpen" open :width="510" :title="t('可视化 Agent','Visual agent','Assistant visuel')" @close="agentOpen=false">
    <div class="vl-guide">
     <div v-if="brief" class="vl-guide-head">
      <strong><RobotOutlined/> {{selectedId||t('原模型','Original','Original')}} · {{t('图表解读','Analysis','Analyse')}}</strong>
      <Button v-if="allowGuide" size="small" :disabled="guiding" @click="composing=!composing">{{composing?t('收起','Close','Fermer'):t('再次提问','Ask again','Autre question')}}</Button>
     </div>
     <template v-if="allowGuide&&(!brief||composing)">
      <h4>{{t('你希望从图中了解什么？','What should we examine?','Que souhaitez-vous explorer ?')}}</h4>
      <Input.TextArea v-model:value="question" :aria-label="t('可视化问题','Visual question','Question visuelle')" :maxlength="500" :rows="4"
       :placeholder="t('输入关于当前视图的问题，Ctrl + Enter 发送','Ask about this view. Ctrl + Enter to send.','Posez une question sur cette vue. Ctrl + Entrée pour envoyer.')" @keydown.ctrl.enter.prevent="ask"/>
      <button type="button" class="vl-suggest" @click="question=suggestions[view]">{{ suggestions[view] }}</button>
      <p>{{t('只发送问题和统计摘要。原始样本、代码、权重及逐例预测留在本机。','Only your question and aggregate statistics leave this computer.','Seules la question et les statistiques agrégées quittent cet ordinateur.')}}</p>
      <Button type="primary" :loading="guiding" :disabled="!question.trim()" @click="ask"><SendOutlined/>{{t('发送','Send','Envoyer')}}</Button>
     </template>
     <Alert v-if="guideError" :message="guideError" type="warning" show-icon/>
     <article v-if="brief" aria-live="polite">
      <Article v-if="brief.question" class="guide-caption" :content="brief.question"/>
      <h3>{{brief.title}}</h3>
      <div v-if="journey.length" class="vl-tour">
       <h4>{{t('建议的观察顺序','Suggested steps','Étapes proposées')}}</h4>
       <button v-for="(action,i) in journey" :key="action.kind+i" @click="launch(action,i)"><b>{{i+1}}</b>{{actionTitle(action,data)}}<ArrowRightOutlined/></button>
      </div>
      <div v-else class="vl-links">
       <Button v-for="key in linkViews" :key="key" size="small" @click="navigate(key)">{{views[key]}}<ArrowRightOutlined/></Button>
      </div>
      <Article v-if="!journey.length" :content="brief.focus"/>
      <h4 v-else>{{t('实测记录','Measurements','Mesures')}}</h4>
      <ol><li v-for="(text,i) in brief.observations" :key="i"><Article :content="text"/></li></ol>
      <Article class="vl-caution" :content="brief.caution"/>
      <details v-if="journey.length"><summary>{{t('模型观察建议 · 原文','Original model notes','Notes du modèle')}}</summary><Article :content="brief.focus"/></details>
      <small><template v-if="brief.usage">{{brief.usage.requests}} {{t('次请求','requests','requêtes')}} · {{brief.usage.tokens.toLocaleString()}} tokens<br/></template>{{t('正式结论以独立审计为准。','The independent audit determines the result.','L’audit indépendant détermine le résultat.')}}</small>
     </article>
    </div>
   </Drawer>
  </div>

</template>
