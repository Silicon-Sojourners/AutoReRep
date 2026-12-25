<script setup lang="ts">
import {computed} from 'vue'
import {BranchesOutlined,DatabaseOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {decimal,nativeCoverage,type NativeTrace} from './model'
import {lossPath} from './sandbox'

const props=defineProps<{trace:NativeTrace,entry?:string}>()
const stats=computed(()=>[
 [t('训练轮次','Epochs','Époques'),props.trace.epochs],
 [t('训练前向','Forward passes','Passes avant'),props.trace.batches],
 [t('反向传播','Backward passes','Rétropropagations'),props.trace.backward],
 [t('优化器更新','Optimizer steps','Mises à jour'),props.trace.steps],
 ...(!props.entry&&props.trace.interventions!=null?[[t('干预调用','Intervention calls','Interventions'),props.trace.interventions]]:[])
])
const lr=computed(()=>props.trace.learning_rates??[])
</script>
<template>
 <section class="panel trace57">
  <header v-if="entry">
   <h3><BranchesOutlined/>{{t('原程序试运行','Native trial run','Essai natif')}} <code>{{entry}}</code></h3>
   <span>{{t('仅对应接管探查，正式数据见训练轨迹','Probe only. See training for formal traces.','Essai uniquement. Traces définitives dans l’entraînement.')}}</span>
  </header>
  <div class="lineage">
   <div class="loaders">
    <strong><DatabaseOutlined/> {{t('数据加载','Data loading','Chargement')}}</strong>
    <code v-for="s in trace.loaders" :key="s">{{s}}</code>
    <small v-if="!trace.loaders?.length">{{t('未观测到 PyTorch DataLoader','No PyTorch DataLoader observed','Aucun DataLoader PyTorch observé')}}</small>
    <small>{{nativeCoverage(trace)}}
     <template v-if="trace.forward_rows!=null"> · {{t('前向含重复','Rows with repeats','Lignes avec répétitions')}} {{trace.forward_rows}}</template>
     <template v-if="trace.workers!=null"> · workers {{trace.workers}}</template></small>
   </div>
   <div class="steps">
    <div v-for="[text,n] in stats" :key="text"><span>{{text}}</span><b>{{n}}</b></div>
   </div>
   <div class="rate" v-if="lr.length">
    <span>{{trace.scheduler||t('学习率','Learning rate','Taux d’apprentissage')}}</span>
    <svg v-if="lr.length>1" viewBox="0 0 300 48" preserveAspectRatio="none" :aria-label="t('首个参数组的学习率','Learning rate, first group','Taux du premier groupe')">
     <path :d="lossPath(lr)" vector-effect="non-scaling-stroke" stroke-width="2.6" stroke="var(--accent)" fill="none" stroke-linejoin="round"/>
    </svg>
    <small v-if="trace.scheduler_steps">{{t('调度调用','Schedule calls','Appels de planification')}} × {{trace.scheduler_steps}}</small>
    <small>{{decimal(lr[0])}} → {{decimal(lr.at(-1))}} <template v-if="lr.length!==trace.steps"> · {{lr.length}} / {{trace.steps}}</template></small>
   </div>
  </div>
  <div class="measurements" v-if="trace.loss_target||trace.checkpoint_restores!=null">
   <span v-if="trace.loss_target">{{t('损失目标','Loss target','Cible de la perte')}} · <b>{{trace.loss_target==='input'?t('与输入相同','Matches input','Identique à l’entrée'):t('工程提供的目标','Project target','Cible du projet')}}</b></span>
   <span v-if="trace.checkpoint_restores!=null">{{t('训练中恢复权重','Checkpoint restores','Restaurations des poids')}} · <b>{{trace.checkpoint_restores}}</b></span>
  </div>
  <details><summary>{{t('训练路径摘要','Training path summary','Résumé du parcours d’entraînement')}} · {{trace.calls.length}}
   <template v-if="trace.amp!=null">　AMP {{trace.amp?t('开启','on','activé'):t('未观测到','not observed','non observé')}}</template>
   <template v-if="trace.best_epoch!=null">　{{t('选中轮次','Selected epoch','Époque retenue')}} {{trace.best_epoch}}</template></summary>
   <div class="functions"><code v-for="call in trace.calls" :key="call">{{call}}</code></div>
   <details v-if="trace.invoked?.length">
    <summary>{{t('试运行实测的工程 Python 函数','Project Python functions observed during the probe','Fonctions Python du projet observées pendant l’essai')}} · {{trace.invoked.length}}</summary>
    <p>{{t('按首次调用排序，最多显示 200 个不同函数。','First call order, up to 200 distinct functions.','Par ordre du premier appel, 200 fonctions distinctes au maximum.')}}</p>
    <div class="functions"><code v-for="call in trace.invoked" :key="call">{{call}}</code></div>
   </details>
  </details>
 </section>
</template>
<style scoped>
.trace57{padding:17px var(--pad) 13px;min-width:0;container:trace / inline-size}
.trace57 header,.trace57 h3,.trace57 .steps,.functions{display:flex;gap:9px 14px;align-items:center;flex-wrap:wrap;justify-content:space-between}
.trace57 header{margin-bottom:13px}
.trace57 h3{justify-content:flex-start}
.trace57 h3 .anticon,.loaders .anticon{color:var(--accent)}
.trace57 h3 code,.functions code{background:var(--soft);color:var(--tint);font:13px/1.6 Consolas,monospace;border-radius:6px;padding:2px 8px}
.trace57 span,.trace57 small{color:var(--muted);font-size:12px;line-height:1.65}
.lineage{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(270px,1.3fr) minmax(160px,.72fr);align-items:center;gap:20px;overflow-wrap:anywhere}
.loaders,.rate{display:grid;gap:4px}
.loaders code{font-size:12px;color:var(--text)}
.rate svg{width:100%;height:35px}
.steps{border-left:1px solid var(--line);border-right:1px solid var(--line);padding:4px 20px}
.steps b{display:block;font-size:clamp(17px,1.4vw,23px);font-weight:550}
.trace57 details{margin-top:12px;padding:9px 0 0}
.functions{justify-content:flex-start;margin-top:10px}
.functions code{overflow-wrap:anywhere;min-width:0}
.measurements{display:flex;flex-wrap:wrap;gap:5px 22px;margin-top:10px}
.trace57 details details{margin-left:15px}
.trace57 details p{font-size:12px;color:var(--muted);margin-top:8px}
@container trace (max-width:820px){.lineage{grid-template-columns:1fr 1fr;gap:14px}.loaders{grid-column:1/-1}.steps{border-left:0;padding-left:0}}
</style>
