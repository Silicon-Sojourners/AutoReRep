<script setup lang="ts">
import {computed,ref} from 'vue'
import {Button,Empty,Select} from 'ant-design-vue'
import {ApartmentOutlined,ArrowRightOutlined,BarChartOutlined,BookOutlined,DotChartOutlined,ExperimentOutlined,FunctionOutlined,FundOutlined,LineChartOutlined,PartitionOutlined,ReadOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import type {Run} from '../api'
import Article from '../components/Article.vue'
import {decimal,intervention,nativeCoverage,tone,verdict,type LabCard,type Trial} from './model'
import {hasScores,projectionCloud} from './views'
import ScienceDesk from './ScienceDesk.vue'
import ForkChart from './ForkChart.vue'
import {fitSignals,formalLinks,sourceOf,hasWorkspace} from './inquiry'
import ProbeTransfer from './ProbeTransfer.vue'
import FitSignals from './FitSignals.vue'
import ProbeReport from './ProbeReport.vue'
import {lossPath} from './sandbox'
import EntryTrace from './EntryTrace.vue'
import LayerFlow from './LayerFlow.vue'
import FitProjection from './FitProjection.vue'
import TrainingCard from './TrainingCard.vue'
import TrueClass from './TrueClass.vue'
import ObservedLoss from './ObservedLoss.vue'
import Scores from './Scores.vue'
import NativeMetrics from './NativeMetrics.vue'
import TaskSignals from './TaskSignals.vue'
import Localization from './Localization.vue'
import {localizationOf} from './research'
import '../visual/visual.css'

const props=defineProps<{run:Run,trial?:Trial,mode?:string}>()
const emit=defineEmits<{visit:[view:string,id?:string,mode?:string],knowledge:[id:string]}>()
const model=computed(()=>props.run.lab?.takeover)
const signals=computed(()=>fitSignals(model.value))
const sources=computed(()=>props.trial?formalLinks(props.run,props.trial):[])
const origin=computed(()=>sourceOf(props.run,props.trial))
const study=computed(()=>props.trial?.task_study||origin.value?.task_study)
const localization=computed(()=>localizationOf(props.run,props.trial))
const inquiry=computed(()=>origin.value?.inquiry)
const audit=computed(()=>props.trial?.audit)
const plan=computed(()=>props.trial?.plan)
const card=computed(()=>props.run.card as LabCard|null)
const training=computed(()=>props.run.lab?.training?.[props.trial?.id??''])
const scored=computed(()=>hasScores(props.trial))
const modes=computed(()=>[
 {key:'layers',label:t('内部表征与训练','Activations & training','Activations et entraînement'),icon:LineChartOutlined,available:props.run.lab?.observations},
 {key:'localization',label:t('表征替换','Activation patching','Substitution'),icon:PartitionOutlined,available:localization.value},
 {key:'workspace',label:t('自由探究','Open inquiry','Exploration'),icon:ReadOutlined,available:inquiry.value&&hasWorkspace(origin.value)},
 {key:'dynamics',label:t('训练分叉','Training forks','Trajectoires'),icon:PartitionOutlined,available:inquiry.value?.dynamics?.arms},
 {key:'diagnosis',label:t('瓶颈探查','Bottleneck','Diagnostic'),icon:FundOutlined,available:signals.value},
 {key:'probe',label:t('机制预检','Fit probe','Micro-test'),icon:ExperimentOutlined,available:inquiry.value&&(!inquiry.value.no_probe||inquiry.value.history?.length)},
 {key:'model',label:t('前向传播','Forward pass','Propagation'),icon:ApartmentOutlined,available:model.value?.layers.length},
 {key:'representation',label:t('层表征','Layers','Couches'),icon:DotChartOutlined,available:projectionCloud(model.value?.projection)},
 {key:'training',label:t('训练轨迹','Training','Entraînement'),icon:LineChartOutlined,available:training.value||model.value?.native_trace},
 {key:'method',label:t('数学机制','Mechanism','Mécanisme'),icon:FunctionOutlined,available:plan.value&&!plan.value.observation_only},
 {key:'probability',label:t('预测概率','Probability','Probabilités'),icon:FundOutlined,available:scored.value&&audit.value?.metric==='log_loss'},
 {key:'effects',label:t('配对结果','Paired results','Résultats appariés'),icon:BarChartOutlined,available:scored.value},
 {key:'data',label:t('数据划分','Splits','Partitions'),icon:PartitionOutlined,available:card.value?.splits}
].filter(v=>v.available))
const requested=ref('')
function selectMode(key:string){
 if(props.trial)emit('visit','visual',props.trial.id,key)
 else requested.value=key
}
const view=computed(()=>modes.value.find(v=>v.key===(props.mode||requested.value))?.key||
  (scored.value&&!model.value?.layers.length?'effects':modes.value[0]?.key))
const groups=computed(()=>[
 {label:t('探索与验证','Investigation','Exploration'),keys:['layers','localization','workspace','dynamics','diagnosis','probe']},
 {label:t('模型与数据','Model & data','Modèle et données'),keys:['model','representation','training','data']},
 {label:t('方法与结果','Results','Résultats'),keys:['method','probability','effects']}
].map(g=>({...g,options:modes.value.filter(m=>g.keys.includes(m.key))})).filter(g=>g.options.length))
const activeGroup=computed(()=>groups.value.find(g=>g.keys.includes(view.value||''))||groups.value[0])
const groupOptions=computed(()=>groups.value.map(g=>({value:g.options[0].key,label:g.label})))
const exploratory=computed(()=>['workspace','dynamics','probe','diagnosis'].includes(view.value!))
const scope=computed(()=>{
 if(['workspace','dynamics','layers','localization'].includes(view.value!))return t('拟合区探索','Fit exploration','Exploration sur entraînement')
 if(['model','representation','training','diagnosis','probe'].includes(view.value!))return t('拟合区','Fit split','Entraînement')
 if(view.value==='effects'||view.value==='probability')return props.trial?.id===props.run.lab?.target?.id?
  t('已评分的独立留出区','Scored holdout','Réserve évaluée'):t('诊断区','Diagnostic split','Diagnostic')
 return view.value==='method'?t('登记方案与前提记录','Plan & premise checks','Plan et prémisses'):t('任务卡','Study card','Fiche')
})
const counter=computed(()=>training.value?.counterexample_value)
const splitLabels=computed<Record<string,string>>(()=>({
 fit:t('拟合','Fit','Entraînement'),pilot:t('先导','Pilot','Essai'),diagnosis:t('诊断','Diagnostic','Diagnostic'),target:t('留出','Holdout','Réserve')
}))
</script>
<template>
 <section class="vis-lab notebook-visual">
  <div class="vl-toolbar" v-if="modes.length">
   <Select v-if="groups.length>1" class="visual-group" :value="activeGroup.options[0].key" :options="groupOptions" :aria-label="t('视图类别','View category','Catégorie')" @change="selectMode(String($event))"/>
   <div class="vl-tabs" role="group" :aria-label="t('可视化视角','Views','Vues')">
    <button v-for="v in activeGroup.options" :key="v.key" type="button" :class="{chosen:view===v.key}" :aria-pressed="view===v.key" @click="selectMode(v.key)">
     <component :is="v.icon"/>{{v.label}}
    </button>
   </div>
  </div>
  <TaskSignals v-if="view==='layers'&&run.lab?.observations" :observations="run.lab.observations" :trial="trial"/>
  <Localization v-else-if="view==='localization'&&localization" class="vl-display" :probe="localization"/>
  <ScienceDesk @knowledge="emit('knowledge',$event)" v-else-if="view==='workspace'&&origin&&inquiry" :trial="origin" :inquiry="inquiry" @visit="(v,id,m)=>emit('visit',v,id,m)"/>
  <ForkChart v-else-if="view==='dynamics'&&origin&&inquiry?.dynamics" :trial="origin.id" :data="inquiry.dynamics" :inquiry="inquiry"/>
  <FitSignals v-else-if="view==='diagnosis'&&signals" :key="trial?.id" :data="signals" :curve="model?.train_curve" :site="plan?.site"/>
  <div class="vl-stage" v-else-if="view==='probe'&&trial&&inquiry">
   <section class="vl-display">
    <ProbeReport :key="trial.id" :inquiry="inquiry" :trial="trial.from||trial.id" :plan="trial.plan" @knowledge="emit('knowledge',$event)"/>
   </section>
   <aside class="vl-aside">
    <h3>{{t('病因假设','Bottleneck hypothesis','Cause supposée')}}</h3><Article :content="inquiry.diagnosis"/>
    <div class="vl-part"><h3>{{t('竞争解释','Alternative','Alternative')}}</h3><Article :content="inquiry.alternative"/></div>
    <div class="vl-part"><h3>{{t('证伪条件','Falsifier','Réfutation')}}</h3><Article :content="inquiry.falsifier"/></div>
    <button class="vl-link" @click="emit('visit','design',trial.id)">{{t('完整研究设计','Study design','Plan de recherche')}} <ArrowRightOutlined/></button>
   </aside>
  </div>
  <LayerFlow v-else-if="view==='model'&&model" :model="model" :plan="plan" @inspect="emit('visit','project',trial?.id)"/>
  <FitProjection v-else-if="view==='representation'&&model?.projection" :projection="model.projection"/>
  <section class="vl-display activity" v-else-if="view==='training'">
   <TrainingCard v-if="training&&trial" :key="trial.id" :training="training" :id="trial.id"/>
   <template v-else-if="model?.native_trace">
    <EntryTrace :entry="model.entry" :trace="model.native_trace"/>
    <div class="probe" v-if="model.train_curve?.length">
     <h3>{{t('试运行损失','Probe run loss','Perte de l’essai')}}</h3>
     <p>{{model.train_curve.length}} {{t('轮','epochs','époques')}} · {{decimal(model.train_curve[0])}} → {{decimal(model.train_curve.at(-1))}}</p>
     <svg v-if="model.train_curve.length>1" viewBox="0 0 300 48" preserveAspectRatio="none">
      <path :d="lossPath(model.train_curve)" stroke="var(--accent)" vector-effect="non-scaling-stroke" stroke-width="3" fill="none"/>
     </svg>
    </div>
    <p class="vl-note">{{t('本轮没有正式训练记录。仅展示接管时对原程序的初始试运行。','No formal training for this round. Only the original entry probe is shown.','Aucun entraînement enregistré pour ce tour. Seul l’essai initial apparaît.')}}</p>
   </template>
  </section>
  <div v-else-if="view==='method'&&trial&&plan" class="vl-stage">
   <section class="vl-display">
    <div class="vl-head"><h3>{{plan.title}}</h3></div>
    <ProbeTransfer v-if="inquiry" :inquiry="inquiry" :plan="plan"/>
    <div class="origin" v-for="u in sources" :key="u.unit_id+'-'+u.method_id">
     <button class="source" @click="emit('knowledge',u.unit_id)"><small><ReadOutlined/> {{u.unit_id}}</small><b>{{u.unit_title}}</b></button>
     <ArrowRightOutlined/>
     <button class="source" @click="emit('knowledge',u.method_id)"><small><BookOutlined/> {{u.method_id}}</small><b>{{u.method_title}}</b></button>
     <template v-if="plan.site"><ArrowRightOutlined/><button class="source installed" @click="emit('visit','project',trial.id)"><small>{{intervention(plan.mode)}}</small><b>{{plan.site}}</b></button></template>
    </div>
    <div class="registered"><b>{{study?t('登记预测','Registered prediction','Prévision enregistrée'):t('登记算式','Registered formula','Formule enregistrée')}}</b><Article :content="study?.prediction||plan.math" :formula="!study?.prediction"/></div>
    <div class="paired">
     <div><h3><ExperimentOutlined/> {{t('候选机制','Candidate','Candidat')}}</h3><Article :content="plan.invention||plan.adaptation"/></div>
     <div><h3><ExperimentOutlined/> {{t('机制对照','Mechanism control','Témoin')}}</h3><Article :content="plan.control"/></div>
    </div>
   </section>
   <aside class="vl-aside">
    <h3>{{study?t('检验量','Witness','Grandeur à mesurer'):t('必要前提','Prerequisite','Prémisse')}}</h3>
    <Article :content="study?plan.witness:plan.prerequisite"/>
    <Article v-if="study?.observed" :content="study.observed"/>
    <div class="criteria" v-if="plan.threshold!=null">
     <span>{{t('要求','Threshold','Seuil')}}<b>{{plan.operator}} {{decimal(plan.threshold)}}</b></span>
     <span>{{t('实测','Observed','Observé')}}<b>{{decimal(trial.diagnostics?.probe)}}</b></span>
     <span v-if="counter!=null">{{t('反例','Counterexample','Contre-exemple')}}<b>{{decimal(counter)}}</b></span>
    </div>
    <details v-if="plan.counterexample"><summary>{{t('反例设计','Counterexample','Contre-exemple')}}</summary><Article :content="plan.counterexample"/></details>
    <div class="vl-part">
     <h3>{{study?t('竞争解释','Alternative','Autre explication'):t('适用边界','Limitations','Limites')}}</h3><Article :content="study?plan.alternative:plan.limit"/>
     <button class="vl-link" @click="emit('visit','design',trial.id)">{{t('展开研究设计','Study design','Plan de recherche')}} <ArrowRightOutlined/></button>
    </div>
   </aside>
  </div>
  <TrueClass v-else-if="view==='probability'&&trial&&audit?.n" :run="run.id" :trial="trial.id" :n="audit.n"/>
  <div v-else-if="view==='effects'&&trial&&audit?.n" class="paired result">
   <NativeMetrics v-if="run.lab?.kind==='taskbench'" class="native-panel" :audit="audit"/>
   <ObservedLoss v-else :key="trial.id" :run="run.id" :trial="trial.id" :n="audit.n" :metric="audit.metric"/>
   <Scores :trial="trial"/>
  </div>
  <div class="vl-stage" v-else-if="view==='data'&&card">
   <section class="vl-display">
    <div class="vl-head"><h3>{{t('数据去向','Data allocation','Répartition des données')}}</h3><span>{{card.n_samples}} × {{card.n_features}}</span></div>
    <div class="split" v-for="(n,k) in card.splits" :key="k">
     <span>{{splitLabels[k]||k}}</span><i><em :class="k" :style="{width:100*n/card.n_samples+'%'}"/></i><b>{{n}}</b>
    </div>
    <p class="vl-note">{{card.description}}</p>
    <div v-if="card.panel_sizes" class="vl-part">
     <h3>{{t('各诊断批次','Diagnostic panels','Lots de diagnostic')}}</h3>
     <div class="panels"><span v-for="(n,i) in card.panel_sizes" :key="i">E{{i+1}} · {{n}}</span></div>
    </div>
   </section>
   <aside class="vl-aside">
    <h3>{{t('研究目标','Objective','Objectif')}}</h3>
    <Article :content="run.brief?.objective||run.question"/>
    <p v-if="card.duplicate_rows">{{t('重复行','Duplicate rows','Doublons')}} · {{card.duplicate_rows}}</p>
    <p v-if="model?.native_trace" class="vl-part">{{nativeCoverage(model.native_trace)}}</p>
   </aside>
  </div>
  <Empty v-else :description="t('等待材料分析，实测数据就绪后显示视图。','Waiting for measurements.','En attente des mesures.')"/>
  <div v-if="view" class="vl-source">
   <span><ReadOutlined/> {{scope}}</span>
   <template v-if="origin&&exploratory">
    <span>{{origin.id}} · {{view==='dynamics'?inquiry?.dynamics?.site:inquiry?.site||origin.plan.site}}</span>
    <Button type="link" size="small" @click="emit('visit','hub',origin.id)">Evidence Hub <ArrowRightOutlined/></Button>
   </template>
   <template v-else-if="trial">
    <span>{{trial.id}} · {{trial.plan.site||trial.plan.unit_id}}</span>
    <span v-if="audit" class="ol-verdict" :class="tone(audit)">{{verdict(audit)}}</span>
    <Button type="link" size="small" @click="emit('visit','hub',trial.id)">Evidence Hub <ArrowRightOutlined/></Button>
    <Button v-if="audit" type="link" size="small" @click="emit('visit','evidence',trial.id)">{{t('核对判据','Inspect audit','Vérifier')}} <ArrowRightOutlined/></Button>
   </template>
  </div>
 </section>
</template>
<style scoped>
.result .native-panel{padding:0;margin:0;border:0}
.notebook-visual{overflow:hidden;overflow-wrap:anywhere}
.notebook-visual .vl-toolbar{justify-content:flex-start;flex-wrap:wrap;gap:10px}.visual-group{min-width:160px}.notebook-visual .vl-tabs{flex-wrap:wrap;flex:1 1 400px}
.notebook-visual .vl-tabs button{white-space:normal;text-align:left}
.vl-aside .kb-article{margin-top:10px;color:var(--text)}
.origin,.criteria,.summary,.panels{display:flex;align-items:center;gap:12px}
.origin{color:var(--accent)}
.origin+.origin{margin-top:10px}
.origin>.anticon{font-size:18px;flex:none}
.source{padding:13px;flex:1;min-width:0;border:1px solid var(--line);border-radius:8px;align-self:stretch}
.source small,.source b{display:block;font-size:13px;overflow-wrap:anywhere}
.source b{margin-top:7px}
.source.installed,.source:hover{background:var(--soft);border-color:var(--halo)}
.registered{margin:20px 0;padding:15px 18px;background:#f8faff;border-radius:8px}
.registered>b,.criteria span{font-size:13px;color:var(--muted)}
.paired{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}
.paired h3,.registered>b{margin-bottom:8px;display:flex}
.paired .anticon{color:var(--accent)}
.criteria{margin-top:15px;gap:12px 22px;flex-wrap:wrap}
.criteria b{display:block;font-size:17px;color:var(--tint)}
.vl-link{margin-top:14px}
.result{padding:var(--vl-pad);gap:var(--vl-pad);align-items:start}
.result :deep(.ol-observed){padding:0;border:0;box-shadow:none}
.result :deep(.ol-scores){padding-left:var(--vl-pad);border-left:1px solid var(--line)}
.activity :deep(.train-curve svg){height:clamp(135px,22vh,310px)}
.activity :deep(.sb-training){margin:0;padding:0;border:0;box-shadow:none}
.probe{margin-top:20px}
.probe svg{width:100%;height:140px}
.split{display:grid;grid-template-columns:minmax(86px,20%) 1fr 58px;gap:10px;align-items:center;padding:12px 0}
.split b{text-align:right}
.split i,.split em{display:block;height:16px;border-radius:4px;background:#eff3f9}
.split .fit{background:var(--accent)}.split .pilot{background:#a9b7d3}.split .diagnosis{background:#00a297}.split .target{background:#dca148}
.panels{margin-top:12px;flex-wrap:wrap;font-size:13px;color:var(--text)}
.panels span{background:var(--canvas);padding:4px 8px;border-radius:4px}
@container lab (max-width:960px){.result{grid-template-columns:1fr}.result :deep(.ol-scores){border:0;border-top:1px solid var(--line);padding:var(--vl-pad) 0 0}.origin{gap:6px}.source{padding:8px}.paired{grid-template-columns:1fr}}
</style>
