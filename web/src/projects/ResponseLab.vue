<script setup lang="ts">
import {computed,ref,watch} from 'vue'
import {ArrowRightOutlined,ExperimentOutlined,FundOutlined,RadarChartOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {type Benchmark,trialProfile,fitAccuracy} from './benchmark'
import FitProfile from './FitProfile.vue'
import SeedReview from './SeedReview.vue'
import {change} from './insights'

const props=defineProps<{benchmark:Benchmark,selection:string}>()
defineEmits<{visit:[tab:string,id?:string]}>()
const trials=computed(()=>props.benchmark.inquiry?.trials??[])
const saved=computed(()=>props.benchmark.prospective?.choice??props.benchmark.inquiry?.selection?.id)
const pick=ref('')
watch(()=>props.selection,id=>{pick.value=id},{immediate:true})
const trial=computed(()=>trials.value.find(t=>t.id===pick.value)??trials.value.find(t=>t.id===saved.value)??trials.value.at(-1))
const profile=computed(()=>props.benchmark.inquiry&&trialProfile(props.benchmark.inquiry,trial.value))
const forecast=computed(()=>{
 const {prospective,inquiry}=props.benchmark,d=trial.value
 if(!d)return
 return prospective?prospective.forecasts?.[d.id]:inquiry?.forecasts?.[d.id]??d.forecast
})
const risk=computed(()=>forecast.value?.generalization)
const rows=computed(()=>{
 const d=trial.value,g=risk.value,f=forecast.value
 if(!d)return []
 return [
  {label:t('靠近邻点','Toward neighbor','Rapprochement'),value:g?.inward_delta},
  {label:t('原始位置','Original position','Position initiale'),value:d.stats.delta,key:'origin'},
  {label:t('远离邻点','Away from neighbor','Éloignement'),value:g?.outward_delta},
  {label:t('通道乱序','Shuffled channels','Canaux permutés'),value:g?.control_delta??d.operator?.effect.null?.delta},
  {label:t('反向位移','Reversed shift','Déplacement inverse'),value:d.operator?.effect.reverse?.delta},
  {label:t('事前预测','Forecast','Prévision'),value:f?.point,key:'forecast'}
 ].flatMap(({label,value,key})=>value!=null&&Number.isFinite(value)?[{label,value,key}]:[])
})
const maximum=computed(()=>Math.max(...rows.value.map(r=>Math.abs(r.value)))||.01)
const outcomes=computed(()=>{
 const d=trial.value,g=risk.value
 if(!d)return []
 return [
  {label:t('纠正','Fixed','Corrigés'),count:d.stats.improved,stable:g?.stable_fixes},
  {label:t('误伤','New errors','Nouvelles erreurs'),count:d.stats.harmed,stable:g?.stable_harms}
 ]
})
const denominator=computed(()=>Math.max(1,...outcomes.value.map(r=>r.count)))
const area=computed(()=>{
 const g=risk.value
 if(!g)return []
 const n=g.errors+g.correct
 return [
  {label:t('邻域分歧','Local disagreement','Désaccord local'),n:g.vulnerable_n,value:g.vulnerable_delta},
  {label:t('邻域一致','Local agreement','Accord local'),n:n-g.vulnerable_n,value:g.agreement_delta},
  {label:t('远端样本','Distant','Éloignés'),n:g.tail_n,value:g.tail_delta},
  {label:t('其余样本','Remaining','Autres'),n:n-g.tail_n,value:g.core_delta},
 ]
})
</script>
<template>
 <section v-if="trial" class="panel response">
  <header class="row box-head">
   <h3><RadarChartOutlined/>{{t('干预响应','Intervention response','Réponse à l’intervention')}}</h3>
   <span class="tag-state">{{t('仅训练折','Training folds only','Plis d’entraînement')}}</span>
   <div class="grow"/>
   <button class="text-link" @click="$emit('visit','hub',trial.id)">{{trial.id}} · Evidence Hub <ArrowRightOutlined/></button>
  </header>
  <div class="strip">
   <button type="button" v-for="d in trials" :key="d.id" :title="d.title" :aria-pressed="d.id===trial.id" @click="pick=d.id">
    <b>{{d.id}}</b> <span v-if="d.id===saved">{{t('入选','Selected','Retenu')}}</span>
    {{change(d.stats.delta)}} {{t('个百分点','pp','points')}}
   </button>
  </div>
  <div class="plot-scroll" :key="trial.id">
   <div class="identity">
    <b>{{trial.title}}</b>
     <div><code>{{trial.site}}</code><span>{{t('训练折准确率','Training-fold accuracy','Exactitude sur les plis d’entraînement')}}</span> <strong>{{fitAccuracy(trial.stats.baseline)}} → {{fitAccuracy(trial.stats.candidate)}}</strong></div>
   </div>
   <div class="axis-head">
    <b><ExperimentOutlined/> {{t('干预相对基线的收益','Change from baseline','Variation par rapport à la référence')}}</b>
    <span>{{t('准确率增益（百分点）','Accuracy gain (pp)','Gain d’exactitude (points)')}}</span>
   </div>
   <div class="chart">
    <div class="line" v-for="r in rows" :key="r.label" :class="r.key">
     <span>{{r.label}}</span>
     <div class="axis" aria-hidden="true">
      <i :class="{negative:r.value<0}" :style="{left:50+Math.min(r.value,0)*46/maximum+'%',width:Math.abs(r.value)*46/maximum+'%'}"/>
      <em :style="{left:50+r.value*46/maximum+'%'}"/>
     </div>
     <b>{{change(r.value)}}</b>
    </div>
    <div class="ticks"><span>{{change(-maximum)}}</span><span>0</span><span>{{change(maximum)}}</span></div>
   </div>
   <p v-if="risk">{{t('以最近邻为参照，表征向内或向外移动间距的 20%，重新运行基线与干预。假设标签不变。','Both models are rerun after shifting the representation 20% of the gap toward or away from its nearest neighbor, assuming unchanged labels.','Déplacement de 20 % de la distance vers le voisin le plus proche ou dans la direction opposée, à étiquettes fixes. Les deux modèles sont réévalués.')}}</p>
   <div class="diagnosis">
    <article>
     <b><FundOutlined/> {{t('样本变化','Changed cases','Cas modifiés')}}</b>
     <div v-for="(a,i) in outcomes" :key="a.label" class="impact" :class="{harm:i}">
      <span>{{a.label}}</span>
      <div aria-hidden="true"><i :style="{width:100*a.count/denominator+'%'}"/><em :style="{width:100*(a.stable??a.count)/denominator+'%'}"/></div>
      <b>{{a.stable!=null?a.stable+' / ':''}}{{a.count}}</b>
     </div>
     <p v-if="risk">{{t('深色为两次移动后都保留的样本，分母为原始数量。','Darker bars count cases retained under both shifts, out of the original total.','Les barres foncées comptent les cas conservés après les deux déplacements, rapportés au total initial.')}}</p>
    </article>
    <article v-if="area.length">
     <b>{{t('按表征邻域分组','By neighborhood','Par voisinage')}}</b>
     <div class="area" v-for="a in area" :key="a.label">
      <span>{{a.label}}</span><small>n = {{a.n}}</small>
      <b>{{change(a.value??null)}}</b>
     </div>
    </article>
   </div>
   <SeedReview v-if="trial.seed_evidence" :training="trial.seed_evidence"/>
   <FitProfile v-if="profile" :profile="profile" :classes="benchmark.classes"/>
  </div>
 </section>
</template>
<style scoped>
.response{height:100%;min-height:0;display:flex;flex-direction:column;color:var(--text);font-size:13px;font-variant-numeric:tabular-nums}
header,.strip{flex:none}
.strip{display:flex;gap:8px;overflow:auto;padding:12px var(--gutter);border-bottom:1px solid var(--line)}
.strip button{display:flex;gap:8px;align-items:center;white-space:nowrap;padding:6px 12px;border:1px solid var(--line);border-radius:7px;color:var(--text)}
.strip button:hover,.strip button[aria-pressed=true]{background:var(--soft);border-color:var(--accent);color:var(--tint)}
.strip span{color:#08766a;font-size:12px}
.plot-scroll{overflow:auto;flex:1;min-height:0;scrollbar-gutter:stable;padding:16px var(--gutter)}
.identity,.axis-head,.area{display:flex;align-items:center;justify-content:space-between;gap:6px 12px;flex-wrap:wrap}
.identity{padding-bottom:15px;border-bottom:1px solid var(--line);margin-bottom:15px;overflow-wrap:anywhere}
.identity b{font-size:15px;font-weight:560}
.identity>div{display:flex;gap:5px 9px;align-items:baseline;flex-wrap:wrap}
.identity strong{font-size:14px;font-weight:550}
.identity code{color:var(--tint);font-size:12px;padding-right:10px;border-right:1px solid var(--line)}
.axis-head span,.identity span,p,small{font-size:12px;color:var(--muted)}
.chart{margin:12px 0;--name:clamp(132px,18%,190px);--gain:76px}
.line{display:grid;grid-template-columns:var(--name) minmax(0,1fr) var(--gain);align-items:center;min-height:35px;border-radius:6px}
.line:hover{background:var(--canvas)}
.line>span{padding-left:10px}
.line>b{text-align:right;padding-right:9px;font-weight:540}
.origin,.forecast{background:var(--canvas)}
.forecast{color:var(--tint);font-weight:550}
.axis{position:relative;height:100%;background:linear-gradient(var(--line),var(--line)) center/100% 1px no-repeat}
.axis:before{content:'';position:absolute;top:0;bottom:0;left:50%;border-left:1px solid #a2b0c6}
.axis i,.axis em{position:absolute;top:50%;border-radius:6px}
.axis i{height:11px;transform:translateY(-50%);background:#16978e}
.axis i.negative{background:#7967bf}
.axis em{height:7px;width:7px;transform:translate(-50%,-50%);background:white;border:2px solid #50648b}
.forecast .axis i{background:var(--accent)}
.forecast .axis em{transform:translate(-50%,-50%) rotate(45deg);border:2px solid white;background:var(--accent);border-radius:2px;width:14px;height:14px}
.ticks{margin:4px var(--gain) 0 var(--name);display:grid;grid-template-columns:1fr 1fr 1fr;text-align:center;font-size:12px;color:var(--muted)}
.ticks span:first-child{text-align:left}
.ticks span:last-child{text-align:right}
.diagnosis{display:grid;grid-template-columns:1fr 1fr;gap:18px;border-top:1px solid var(--line);padding:16px 0;margin-top:15px}
.diagnosis>article+article{border-left:1px solid var(--line);padding-left:16px}
.diagnosis article:only-child{grid-column:1/-1}
.diagnosis article>b{display:block;margin-bottom:9px}
.anticon{color:var(--accent)}
.area{padding-block:4px;gap:6px}
.area b{min-width:56px;text-align:right}
.area small{margin-left:auto}
.impact{display:grid;grid-template-columns:auto minmax(50px,1fr) auto;gap:10px;align-items:center;margin:11px 0;--bar:#168d8a}
.impact.harm{--bar:#7860b6}
.impact div{height:9px;border-radius:5px;background:var(--canvas);position:relative}
.impact i,.impact em{position:absolute;top:0;height:100%;background:var(--bar);border-radius:5px}
.impact i{opacity:.28}
@container(max-width:1050px){.chart{--name:137px;--gain:63px}.diagnosis{gap:12px}.diagnosis>article+article{padding-left:12px}}
</style>
