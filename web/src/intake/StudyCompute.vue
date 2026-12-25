<script setup lang="ts">
import {computed} from 'vue'
import {Button,InputNumber,Select,Switch} from 'ant-design-vue'
import {CloudServerOutlined,ReloadOutlined} from '@ant-design/icons-vue'
import {ui,t,tongues} from '../i18n'
import {measure} from '../lab/model'
import {localBounds,size,type Capacity,type Execution,type StudyMetric} from './client'
import {reviewLabel,splitRows,type SourceProtocol} from '../projects/protocol'
const props=defineProps<{plan:Execution,capacity?:Capacity,goal:string,sample?:boolean,defaultMetric?:StudyMetric,protocol?:SourceProtocol,unsupportedMetric?:boolean}>()
defineEmits<{refresh:[]}>()
const metric=defineModel<StudyMetric>('metric')
const resource=computed(()=>props.plan.resources)
const bounds=computed(()=>localBounds(props.capacity))
const gpu=computed(()=>bounds.value.gpu)
const original=computed(()=>props.protocol?.inputs?.split_origin==='provided'&&!!props.protocol.inputs.rows?.target&&!props.protocol.inputs.rows.pilot)
const restriction=computed(()=>{
 const p=props.protocol
 if(!original.value||!p)return ''
 if(props.goal==='analyze')return t('分析目标不打开测试集。','Analysis does not open the test set.','L’analyse ne consulte pas le jeu de test.')
 if(!p.inputs?.reference_interface)return t('未找到原模型入口和独立权重。完整对比需提供 pretrained.py 和权重。','For a full comparison, supply pretrained.py and the original checkpoint.','Pour comparer, fournissez pretrained.py et les poids initiaux.')
 if(p.status!=='confirmed')return t('请先在右侧核对并登记原协议，才能启用完整对比。','Review and register the original protocol to enable a full comparison.','Vérifiez et enregistrez le protocole initial pour permettre la comparaison.')
 const primary=p.constraints?.metric?.toLowerCase()
 if(!primary)return t('原评测指标待核对。','Original metric unverified.','Indicateur d’origine à vérifier.')
 if(props.unsupportedMetric||(metric.value&&metric.value!==primary))return t('选择的指标与原评测不一致。','The endpoint differs from the original.','L’indicateur diffère de celui d’origine.')
 if(p.constraints?.test_batch_size==null)return t('请核对原评测的测试批大小。','Check the original test batch size.','Vérifiez la taille des lots de test.')
 return ''
})
const mode=computed(()=>{
 if(!restriction.value)return t('指定测试分区 · 一次对比','Selected test split · one comparison','Partition de test · comparaison unique')
 if(props.goal==='analyze'||!props.protocol?.inputs?.reference_interface)return t('仅训练集探索','Training data only','Exploration sur entraînement')
 return t('评测配置待核对','Review evaluation settings','Vérifiez l’évaluation')
})
const metrics=computed(()=>['accuracy','mae','mse','psnr','miou'].map(value=>({value,label:measure(value)})))
</script>
<template>
 <section class="study-compute">
  <div class="row">
   <h3><CloudServerOutlined/>{{t('本机沙箱','Local sandbox','Bac à sable local')}}</h3>
   <div class="grow"/>
   <Button type="text" @click="$emit('refresh')"><ReloadOutlined/> {{t('检测环境','Check runtime','Vérifier')}}</Button>
  </div>
  <p class="ri-meta">{{t('Agent 先核对任务、模型和数据，再自行规划路线、编写观测工具并运行实验。','The agent inspects the task, model and data before planning, writing probes and running experiments.','L’agent examine la tâche, le modèle et les données avant de planifier, de créer les sondes et de lancer les expériences.')}}</p>
  <section v-if="original&&protocol" class="native-scope">
   <header class="row">
    <b>{{mode}}</b>
    <div class="grow"/>
    <span v-for="r in splitRows(protocol)" :key="r.label">{{r.label}} <b>{{r.n}}</b></span>
   </header>

   <p v-if="restriction">{{restriction}}</p>
   <p v-else>{{t('仅用提供的训练样本探索。候选冻结后，在同一测试分区独立评测原模型和候选各一次。','Only supplied training examples are explored. After freeze, the scorer evaluates each predictor once on the same test split.','Seuls les exemples fournis servent à l’exploration. Après gel, chaque prédicteur passe une fois sur la même partition de test.')}}</p>
   <p>{{t('原训练轮次','Source epochs','Époques initiales')}} {{protocol.constraints?.epochs??reviewLabel()}} · {{t('训练批','Train batch','Lot initial')}} {{protocol.constraints?.batch_size??reviewLabel()}} · {{t('测试批','Test batch','Lot de test')}} {{protocol.constraints?.test_batch_size??reviewLabel()}} · {{t('种子','Seed','Graine')}} {{protocol.constraints?.seed??protocol.inputs?.seed??reviewLabel()}}<span v-if="!restriction"> · {{t('沿用权重，不追加训练轮次','No extra training epochs','Aucune époque supplémentaire')}}</span></p>
  </section>
  <div class="limits" :class="{triple:original}">
   <label>{{t('CPU 核数','CPU cores','Cœurs CPU')}}<InputNumber v-model:value="resource.cpus" :min="1" :max="bounds.cpus" :precision="0"/></label>
   <label>{{t('内存上限','Memory limit','Mémoire max.')}} · MiB<InputNumber v-model:value="resource.memory_mb" :min="1536" :max="bounds.memory" :step="512" :precision="0"/></label>
   <label>{{t('时间预算','Time budget','Budget temps')}} · min<InputNumber :value="plan.max_minutes??undefined" @change="v=>plan.max_minutes=typeof v==='number'?v:null" :min="1" :max="1440" :precision="0"/></label>
   <label v-if="!original">{{t('诊断批次上限','Diagnostic batches','Lots de diagnostic')}}<InputNumber v-model:value="plan.rounds" :min="1" :max="32" :precision="0"/></label>
  </div>
  <div class="row device">
   <div class="grow"><b>GPU</b><p class="ri-meta">{{gpu?gpu.name+' · '+size(gpu.memory_mb):t('未检测到 GPU','No GPU detected','Aucun GPU détecté')}}</p></div>
   <Switch v-model:checked="resource.gpu" :disabled="!gpu" aria-label="GPU"/>
  </div>
  <div class="limits">
   <label v-if="goal!=='analyze'">{{t('主指标','Primary metric','Indicateur principal')}}
    <div class="fixed-metric" v-if="defaultMetric">{{measure(defaultMetric)}} <small>{{t('已登记','Registered','Enregistré')}}</small></div>
    <Select v-else-if="sample" v-model:value="metric" :disabled="unsupportedMetric" :options="metrics" allow-clear :placeholder="t('沿用示例','Use example settings','Selon l’exemple')"/>
    <div class="fixed-metric" v-else>{{t('请在实验协议中核对','Review in the protocol','À vérifier dans le protocole')}}</div>
    <span v-if="unsupportedMetric" class="metric-note">{{t('暂不支持已登记指标，请核对原协议。','The registered metric is unsupported. Review the source protocol.','Indicateur non pris en charge. Vérifiez le protocole initial.')}}</span>
   </label>
   <label>{{t('单次命令时限','Command timeout','Durée par commande')}} · s<InputNumber v-model:value="resource.timeout" :min="15" :max="1800" :precision="0"/></label>
   <label v-if="gpu&&resource.gpu">{{t('显存预算','VRAM budget','Budget VRAM')}} · MiB<InputNumber v-model:value="resource.gpu_memory_mb" :min="512" :max="gpu.memory_mb" :step="512" :precision="0"/></label>
  </div>
  <p v-if="original" class="ri-meta">{{t('验证集保持封存，不额外划分诊断集。性能对比无法单独验证干预机制。','Validation remains sealed. No diagnostic split is created. A comparison alone cannot validate a mechanism.','Validation scellée, sans partition diagnostique ajoutée. Une comparaison seule ne valide pas un mécanisme.')}}</p>
  <p class="ri-meta" v-else-if="goal==='intervene'">{{t('假设检验 P 和干预评测 E 使用相互独立的数据。先获得支持假设的功能证据，再设计正式干预。最终结论还需独立留出验证。','Hypothesis tests (P) and intervention assessments (E) use separate data. A formal intervention needs supporting functional evidence first, then independent holdout validation.','Les tests d’hypothèses (P) et les évaluations d’intervention (E) utilisent des données distinctes. Une intervention exige des preuves fonctionnelles, puis une validation indépendante.')}}</p>
  <p v-else class="ri-meta">{{t('仅进行观测与假设检验，不进行正式干预验证。','Observations and hypothesis tests only. No formal intervention validation.','Observations et tests d’hypothèses uniquement, sans validation d’intervention.')}}</p>
  <p class="ri-meta lang">{{t('研究原文使用英语。执行摘要语言','Research text in English. Executive summary','Texte de recherche en anglais. Langue de la synthèse')}} · {{tongues[ui.primary]}}</p>
 </section>
</template>
<style scoped>
.study-compute{max-width:800px;margin-inline:auto;container-type:inline-size}
@container(min-width:560px){.study-compute .limits.triple{grid-template-columns:repeat(3,minmax(0,1fr))}}
.study-compute h3{font-size:17px}
.study-compute>.ri-meta{margin-top:10px}
.limits{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px 22px;margin:20px 0}
label{display:flex;flex-direction:column;gap:7px;font-size:13px;color:var(--text)}
.ant-input-number,.ant-select{width:100%}
.device{padding:13px 15px;background:var(--canvas);border-radius:8px;margin-bottom:18px}
.device p{margin-top:3px}
.lang{padding-top:10px}
.fixed-metric{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:5px 12px;min-height:34px;background:var(--canvas);border-radius:7px}
.fixed-metric small{color:var(--muted);font-size:12px}
.metric-note{color:var(--tint)}
.native-scope{border:1px solid var(--line);border-radius:9px;background:var(--canvas);padding:15px 18px;margin-top:16px;color:var(--muted);font-size:13px;line-height:1.65}
.native-scope header{gap:10px 18px;flex-wrap:wrap}
.native-scope header>b{font-size:15px;color:var(--accent)}
.native-scope span b{color:var(--text);font-variant-numeric:tabular-nums}
.native-scope p{margin:7px 0 0}
</style>
