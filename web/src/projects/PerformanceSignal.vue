<script setup lang="ts">
import {computed} from 'vue'
import {t} from '../i18n'
import {measure} from '../lab/model'
import {domain,evidenceLabel,gain,score,type Evidence} from './model'
import {panelReading,checkLabel} from './performance'
const props=defineProps<{evidence:Evidence}>()
const signal=computed(()=>props.evidence.performance)
const reading=computed(()=>panelReading(props.evidence))
const exposure=computed(()=>props.evidence.task_scores?.control_exposure??[])
const magnitude=(value:number)=>value===0?'0':Number(value.toPrecision(4)).toString()
const taskRows=computed(()=>{
 const task=props.evidence.task_scores
 if(!task||props.evidence.kind!=='hypothesis')return []
 const extra=task.metric==='accuracy'?['balanced_accuracy']:[]
 return Array.from(new Set([task.metric,...extra,...Object.keys(task.gains)])).flatMap(key=>{
  const method=task.scores.specialist[key],rival=task.scores.baseline[key]
  const macro=key==='balanced_accuracy'
  const delta=macro?method-rival:task.gains[key]
  if(![method,rival,delta].every(Number.isFinite))return []
  const format=macro?'accuracy':key
  return [{key,label:macro?t('宏召回率','Macro recall','Rappel macro'):(key==='accuracy'?'Top-1 ': '')+measure(key),
   guard:key!==task.metric&&Object.hasOwn(task.gains,key),
   decline:task.guard_declines.includes(key),method:score(format,method),rival:score(format,rival),gain:gain(format,delta)}]
 })
})
const position=computed(()=>{
 const s=signal.value
 return domain(s?[{against:'rival',low:Math.min(s.low,s.minimum),high:Math.max(s.high,s.minimum),delta:s.effect}]:[])
})
const conclusion=computed(()=>{
 const s=signal.value
 if(!s)return ''
 if(s.low>0&&s.low<=s.minimum)return t('区间全为正，但下界还没有超过登记门槛。','The interval is positive, but its lower bound does not clear the registered minimum.','L’intervalle est positif, mais sa borne basse ne dépasse pas le seuil enregistré.')
 if(s.low>0)return t('区间下界超过登记门槛。','The lower bound clears the registered minimum.','La borne basse dépasse le seuil enregistré.')
 if(s.high<0)return t('区间全为负，竞争方法占优。','The interval favors the rival.','L’intervalle favorise la méthode concurrente.')
 return t('区间包含零，尚不能排除没有增益的可能。','The interval includes zero. No gain remains plausible.','L’intervalle inclut zéro. Une absence de gain reste possible.')
})
</script>
<template>
 <div v-if="reading||taskRows.length" class="probe-signal" :class="signal?.status">
  <div v-if="signal&&reading" class="contrast">
   <header>
    <span>{{reading.label}} · {{t('相对竞争方法的增益','Gain over rival','Gain sur la concurrente')}}</span>
    <b>{{reading.status}}</b>
   </header>
   <div class="estimate">
    <strong>{{reading.effect}}<small>{{reading.unit}}</small></strong>
    <span>{{t('校正区间','Adjusted interval','Intervalle ajusté')}} {{reading.interval}}</span>
   </div>
   <div class="scale" aria-hidden="true">
    <div class="band" :style="{left:position(signal.low)+'%',width:position(signal.high)-position(signal.low)+'%'}"/>
    <i :style="{left:position(0)+'%'}"/>
    <i v-if="signal.minimum!==0" class="minimum" :style="{left:position(signal.minimum)+'%'}"/>
    <em :style="{left:position(signal.effect)+'%'}"/>
   </div>
   <div class="legend">
    <span>{{t('无增益','No gain','Gain nul')}} · 0</span>
    <span :class="{min:signal.minimum!==0}">{{t('登记门槛','Minimum','Seuil')}} · {{reading.minimum}}{{reading.unit}}</span>
   </div>
   <p>{{conclusion}}</p>
   <div v-if="reading.rival&&reading.method" class="arms">
    <span>{{t('主方法','Method','Méthode')}} <b>{{reading.method}}</b></span>
    <span>{{t('竞争方法','Rival','Concurrente')}} <b>{{reading.rival}}</b></span>
   </div>
  </div>
  <div v-if="taskRows.length" class="task">
   <table>
    <caption>{{t('任务指标 · 事后统计','Task metrics · Post hoc','Mesures de la tâche · A posteriori')}}</caption>
    <thead><tr>
     <th>{{t('指标','Metric','Mesure')}}</th>
     <th>{{t('主方法','Method','Méthode')}}</th>
     <th>{{t('竞争方法','Rival','Concurrente')}}</th>
     <th>{{t('增益','Gain','Gain')}}</th>
    </tr></thead>
    <tbody>
     <tr v-for="r in taskRows" :key="r.key">
      <th scope="row">{{r.label}} <small v-if="r.guard">{{t('约束','Guard','Contrainte')}}</small></th>
      <td>{{r.method}}</td><td>{{r.rival}}</td>
      <td :class="{decline:r.decline}">{{r.gain}} <b v-if="r.decline">{{t('退化','Decline','Baisse')}}</b></td>
     </tr>
    </tbody>
   </table>
   <p>{{t('用同批已锁定预测复算，正值表示优于竞争方法。比较对象以该批次的实验方案为准，事后统计不计入正式判定。','Recomputed from the same locked predictions. Positive gains favor the method over the registered rival. Post-hoc metrics do not determine the formal verdict.','Calcul sur les mêmes prédictions figées. Un gain positif favorise la méthode face à la concurrente enregistrée. Les mesures a posteriori ne déterminent pas la décision formelle.')}}</p>
  </div>
  <div class="mechanism">
   <strong>{{t('机制归因','Attribution','Attribution')}} · {{evidenceLabel(evidence)}}</strong>
   <span>{{t('原始判定','Original decision','Décision initiale')}} {{evidence.validity}}</span>
  </div>
  <details v-if="evidence.design?.action||evidence.design?.issues?.length">
   <summary>{{t('设计诊断与下一步','Design review and next step','Protocole et prochaine étape')}}</summary>
   <template v-if="exposure.length">
    <p><b>{{t('对照实际改变了多少输出','Measured change in control outputs','Écart de sortie entre témoins')}}</b></p>
    <div v-for="(c,i) in exposure" :key="c.name">
     {{t('对照','Pair','Paire')}} {{i+1}} · {{t('平均绝对差','Mean absolute difference','Écart absolu moyen')}} {{magnitude(c.mean_abs_change)}} · {{t('最大值','Max','Max')}} {{magnitude(c.max_abs_change)}}
     <b v-for="(role,side) in c.exact_matches" :key="side"> · {{side}} = {{checkLabel(role)}}</b>
    </div>
    <p>{{t('按预测原单位比较两臂。差值接近零时，还需确认对照能否反映预期扰动。','Raw prediction units. Near-identical outputs need a sensitivity check.','Unité de prédiction. Vérifier la sensibilité des sorties presque identiques.')}}</p>
   </template>
   <p v-if="evidence.design.issues?.length">{{t('未通过的检查','Unmet checks','Critères non remplis')}} · {{evidence.design.issues.map(checkLabel).join(' / ')}}</p>
   <p v-if="evidence.design.action">{{evidence.design.action}}</p>
  </details>
 </div>
</template>
<style scoped>
.probe-signal{--tone:#445da4;color:var(--text);line-height:1.6;overflow-wrap:anywhere;font-size:13px;font-variant-numeric:tabular-nums}
.probe-signal.supported{--tone:#087772}
.probe-signal.negative{--tone:#654ba1}
.contrast{background:color-mix(in srgb,var(--tone) 5%,white);border-radius:10px;padding:15px 18px}
header,.estimate,.legend,.mechanism,.arms{display:flex;align-items:center;flex-wrap:wrap;gap:4px 16px;justify-content:space-between}
header b,.estimate strong{color:var(--tone)}
.estimate{margin-top:8px;justify-content:flex-start;align-items:baseline}
.estimate strong{font-size:25px;line-height:1.35;letter-spacing:-.02em}
.estimate small{font-size:14px;letter-spacing:normal}
.scale{height:24px;position:relative;margin:10px 0 6px;background:linear-gradient(transparent 11px,#c9d7e5 11px 13px,transparent 13px)}
.scale>*{position:absolute}
.band{background:color-mix(in srgb,var(--tone) 65%,white);top:8px;height:8px;min-width:2px;border-radius:6px}
.scale i{top:0;bottom:0;background:#667c95;width:2px}
.scale em{background:var(--tone);top:5px;width:14px;height:14px;border:2px solid white;border-radius:50%;margin-left:-7px}
.legend{font-size:12px;justify-content:flex-start}
.legend span:before{display:inline-block;content:'';width:3px;height:10px;margin-right:6px;background:#667c95}
.scale .minimum,.legend span.min:before{background:#6953ad}
.contrast p{margin-top:8px}
.arms{border-top:1px solid color-mix(in srgb,var(--tone) 15%,white);margin-top:12px;padding-top:10px;justify-content:flex-start;gap:8px 24px}
.arms b{margin-left:5px}
.task{padding:12px 0;border-bottom:1px solid var(--line);font-size:12px}
.task table{width:100%;border-collapse:collapse;table-layout:fixed;text-align:right}
.task caption{caption-side:top;font-weight:600;text-align:left;font-size:13px;color:var(--ink);padding:0 0 5px}
.task th,.task td{padding:4px 6px;font-weight:500}
.task th:first-child{text-align:left;width:31%}
.task th:last-child{width:28%}
.task thead{background:var(--canvas)}
.task td{color:var(--ink)}
.task small,.task p{font-size:12px;color:var(--muted)}
.task .decline,.task .decline b{color:#634a9a}
.task p{margin-top:5px;line-height:1.55}
.mechanism{margin-top:13px}
.mechanism strong{font-size:14px;color:#43558e}
.mechanism span{color:var(--muted);font-size:12px}
details{margin-top:8px;border-top:0;padding:0}
details summary{color:var(--accent);font-weight:500}
details p{margin:9px 0 0}
</style>
