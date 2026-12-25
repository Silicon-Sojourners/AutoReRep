<script setup lang="ts">
import MathLabel from '../components/MathLabel.vue'
import {computed,ref,watch} from 'vue'
import {Select,Segmented} from 'ant-design-vue'
import {t} from '../i18n'
import {decimal,signed,intervention} from './model'
import {armLabel,forkDelta,type Inquiry,type Dynamics,type TrainingMetric} from './inquiry'

const props=defineProps<{inquiry:Inquiry,trial:string,data:Dynamics}>()
const origin=computed(()=>props.inquiry.workspace?.findLast(w=>w.tool==='dynamics'&&!w.error))
const metric=ref<TrainingMetric>('loss'),cursor=ref<number>()
const scale=ref<'raw'|'difference'>('difference')
const highlight=ref('')
const comparison=computed(()=>metric.value==='loss'
 ?t('原模型损失 − 分支损失。正值表示损失下降，负值表示损失上升。','Original loss − branch loss. Positive means lower loss, negative means higher.','Perte initiale − perte de la branche. Une valeur positive indique une baisse, une valeur négative une hausse.')
 :t('分支 − 原模型。正值表示该指标较大，负值表示较小，不代表优劣。','Branch − original. Positive means a larger value and negative a smaller one. This is not a quality score.','Branche − modèle initial. Les valeurs positives indiquent une hausse, les négatives une baisse, sans jugement de qualité.'))
const metrics=computed(()=>[
 {value:'loss',label:t('训练损失','Training loss','Perte d’entraînement')},
 {value:'gradient_norm',label:t('梯度范数','Gradient norm','Norme du gradient')},
 {value:'gradient_cosine',label:t('梯度余弦','Gradient cosine','Cosinus des gradients')},
 {value:'gradient_relative',label:t('梯度相对偏差','Relative gradient gap','Écart relatif du gradient')},
 {value:'update_norm',label:t('更新范数','Update norm','Norme du pas')},
 {value:'update_cosine',label:t('更新余弦','Update cosine','Cosinus des pas')},
 {value:'update_relative',label:t('更新相对偏差','Relative update gap','Écart relatif du pas')},
 {value:'lr',label:t('学习率','Learning rate','Taux d’apprentissage')}
])
const arms=computed(()=>(['baseline','candidate','a_only','b_only','control'] as const).flatMap((key,i)=>{
 const arm=props.data.arms?.[key]
 if(!arm)return []
 const name=key==='candidate'?t('分叉候选','Test branch','Branche testée'):armLabel(key,props.inquiry)
 const points=new Map((arm.trajectory||[]).filter(v=>Number.isFinite(v.step)).map(v=>[v.step,v[metric.value]]))
 return [{key,name,points,arm,color:['#52677e','var(--accent)','#3579db','#bd7f1c','#935ac5'][i]}]
}))
const paired=computed(()=>{
 const baseline=arms.value.find(s=>s.key==='baseline')?.points
 if(!baseline)return []
 return arms.value.filter(s=>s.key!=='baseline').map(s=>({...s,points:new Map(
   [...s.points].map(([k,v])=>[k,forkDelta(metric.value,v,baseline.get(k))] as const))}))
   .filter(s=>[...s.points.values()].some(v=>v!=null))
})
const delta=computed(()=>scale.value==='difference'&&paired.value.length>0)
const series=computed(()=>delta.value?paired.value:arms.value)
const scaleOptions=computed(()=>[
 {value:'raw',label:t('原值','Values','Valeurs')},
 {value:'difference',label:t('相对基线差值','Difference vs. baseline','Écart à la base'),disabled:!paired.value.length}
])
function read(v?:number|null){return delta.value&&v!=null&&Number.isFinite(v)?signed(v):decimal(v)}
const x=(i:number)=>ticks.value.length<=1?460:86+758*i/(ticks.value.length-1)
const ticks=computed(()=>[...new Set(arms.value.flatMap(s=>[...s.points.keys()]))].sort((a,b)=>a-b))
const index=computed(()=>cursor.value??ticks.value.length-1)
watch(()=>props.data,()=>{cursor.value=undefined})
const plot=computed(()=>{
 const values=series.value.flatMap(s=>[...s.points.values()]).filter((v):v is number=>v!=null&&Number.isFinite(v))
 if(!values.length)return
 let min=Math.min(...values),max=Math.max(...values)
 if(delta.value){min=Math.min(min,0);max=Math.max(max,0)}
 const y=(v:number)=>min===max?108:22+172*(max-v)/(max-min)
 const paths=series.value.map(s=>{
  const points=ticks.value.map((k,i)=>{
   const v=s.points.get(k)
   return v==null||!Number.isFinite(v)?null:{x:x(i),y:y(v)}
  })
  return {...s,path:points.map((p,i)=>p?((points[i-1]?'L':'M')+p.x+' '+p.y):'').join(' '),points}
 })
 const labels=min===max?[min]:[0,.25,.5,.75,1].map(p=>min+(max-min)*p)
 if(delta.value&&!labels.includes(0)){
  const close=labels.findIndex(v=>Math.abs(y(v)-y(0))<16)
  if(close<0)labels.push(0)
  else labels[close]=0
 }
 const overlap=paths.some((s,i)=>paths.slice(0,i).some(other=>s.points.some((p,k)=>{
  const q=other.points[k]
  return p&&q&&Math.abs(p.y-q.y)<3
 })))
 return {paths,overlap,grid:labels.map(value=>({value,y:y(value)}))}
})
function move(e:PointerEvent){
 const box=(e.currentTarget as SVGElement).getBoundingClientRect(),ratio=(860*(e.clientX-box.left)/box.width-86)/758
 cursor.value=Math.round(Math.min(1,Math.max(0,ratio))*(ticks.value.length-1))
}
</script>
<template>
 <section class="fork-view">
  <header>
   <div><h3>{{t('训练分叉','Training forks','Trajectoires parallèles')}}</h3>
    <p>{{trial}} · {{data.site}} <template v-if="data.mode">· {{intervention(data.mode)}}</template> <template v-if="data.optimizer">· {{data.optimizer}}</template> · {{t('拟合前缀','Fit prefix','Préfixe d’entraînement')}} n = {{data.rows}} <template v-if="data.warmup">· {{t('预热','Warm-up','Préchauffage')}} {{data.warmup}}</template> · {{data.steps}} {{t('步','steps','pas')}}</p></div>
   <div class="scale-controls">
    <Segmented :options="scaleOptions" :value="delta?'difference':'raw'" @change="scale=$event==='raw'?'raw':'difference'"/>
    <Select v-model:value="metric" :options="metrics" :aria-label="t('单步指标','Per-step metric','Mesure par pas')" popup-class-name="metric-popup"/>
   </div>
  </header>
  <p v-if="origin" class="intent"><b><MathLabel :text="origin.hypothesis"/></b> <MathLabel :text="origin.question"/></p>
  <figure v-if="plot">
   <div class="fork-values">
    <strong>{{t('步','Step','Pas')}} {{ticks[index]}}</strong>
    <button v-for="s in series" :key="s.key" type="button" @focus="highlight=s.key" @blur="highlight=''"
     @pointerenter="highlight=s.key" @pointerleave="highlight=''" :class="{highlight:highlight===s.key}">
     <i :style="{background:s.color}"/>{{s.name}} <b>{{read(s.points.get(ticks[index]))}}</b>
    </button>
   </div>
   <svg viewBox="0 0 860 231" @pointermove="move" @pointerleave="cursor=undefined" role="img" :aria-label="metrics.find(m=>m.value===metric)?.label">
    <g v-for="(g,i) in plot.grid" :key="i">
      <path :d="'M86 '+g.y+' H844'" :stroke="delta&&g.value===0?'var(--muted)':'var(--line)'" :stroke-width="delta&&g.value===0?1.8:1"/>
      <text x="76" :y="g.y+4" text-anchor="end">{{read(g.value)}}</text>
    </g>
    <g v-for="(tick,i) in ticks" :key="tick">
     <text v-if="i%Math.ceil(ticks.length/12)===0" :x="x(i)" y="220" text-anchor="middle">{{tick}}</text>
    </g>
    <path :d="'M'+x(index)+' 16 V200'" stroke="var(--muted)" stroke-opacity=".5"/>
    <g v-for="s in plot.paths" :key="s.key" :opacity="highlight&&highlight!==s.key?0.12:1">
     <path :d="s.path" fill="none" :stroke="s.color" stroke-width="3.5" stroke-linejoin="round" stroke-linecap="round"/>
     <template v-for="(p,i) in s.points" :key="i">
      <circle v-if="p" :cx="p.x" :cy="p.y" :r="index===i?5:3" :fill="s.color" stroke="white" stroke-width="1.5"/>
     </template>
    </g>
   </svg>
   <input v-if="ticks.length>1" class="step-picker" type="range" min="0" :max="ticks.length-1" :value="index" :aria-label="t('选择训练步','Select training step','Choisir le pas')" @input="cursor=Number(($event.target as HTMLInputElement).value)">
   <figcaption><strong v-if="delta">{{comparison}} </strong><span v-if="plot.overlap">{{t('部分曲线重叠，悬停图例可单独查看。','Curves overlap. Hover a legend item to isolate one.','Courbes superposées. Survolez la légende pour isoler une branche.')}} </span>{{t('曲线记录每步训练批。余弦和相对偏差以原模型同一步的更新或梯度为参照。','Per-step values on training batches. Cosine and gap compare updates or gradients to the original at that step.','Chaque pas porte sur un lot. Le cosinus et l’écart comparent les pas ou gradients au modèle initial.')}}</figcaption>
  </figure>
  <p v-else>{{t('该指标没有单步记录。','No step data for this metric.','Aucune donnée pour cette mesure.')}}</p>
  <template v-if="arms.some(({arm})=>arm.inference_benefit!=null)">
   <h4>{{t('算子贡献拆分','Operator effects','Effets de l’opérateur')}}</h4>
   <div class="fork-table"><table>
    <thead><tr><th>{{t('分支','Branch','Branche')}}</th><th>{{t('仅训练','Training only','Entraînement')}}</th><th>{{t('仅推理','Inference only','Inférence')}}</th><th>{{t('联合','Joint','Ensemble')}}</th><th>{{t('交互项','Interaction','Interaction')}}</th></tr></thead>
    <tbody><template v-for="{key,arm,color,name} in arms" :key="key">
     <tr v-if="key!=='baseline'&&arm.inference_benefit!=null">
      <th><i :style="{background:color}"/>{{name}}</th>
      <td v-for="field in (['learned_benefit','inference_benefit','benefit','interaction_benefit'] as const)" :key="field">{{arm[field]!=null&&Number.isFinite(arm[field])?signed(arm[field]!):'—'}}</td>
     </tr>
    </template></tbody>
   </table></div>
   <p>{{t('降幅均相对原模型。仅训练指推理前移除算子，仅推理指直接装到未经干预的模型。交互项等于联合降幅减去两个单独降幅。','Loss reductions use the same baseline. Train-only removes the operator at inference. Inference-only applies it to the baseline. Interaction = joint − training − inference.','Baisses par rapport au même témoin. Entraînement seul sans opérateur à l’inférence. Inférence seule sur le témoin. Interaction = ensemble − entraînement − inférence.')}}</p>
  </template>
  <h4>{{t('末步对照','Final comparison','Comparaison finale')}}</h4>
  <div class="fork-table"><table>
    <thead><tr><th>{{t('分支','Branch','Branche')}}</th><th>{{t('损失','Loss','Perte')}}</th><th>{{t('损失降幅','Loss drop','Baisse')}}</th><th>{{t('移除后损失','Removed loss','Perte après retrait')}}</th><th>{{t('移除后降幅','Drop after removal','Baisse après retrait')}}</th><th>{{t('累计更新范数','Total update norm','Norme cumulée')}}</th><th>{{t('累计余弦','Total cosine','Cosinus cumulé')}}</th><th>{{t('相对偏差','Relative gap','Écart relatif')}}</th><th>{{t('表征差','Activation','Activation')}} RMS</th><th>{{t('输出差','Output','Sortie')}} RMS</th></tr></thead>
    <tbody><tr v-for="{key,arm,color,name} in arms" :key="key">
      <th><i :style="{background:color}"/>{{name}}</th><td>{{decimal(arm.loss)}}</td><td>{{arm.benefit!=null&&Number.isFinite(arm.benefit)?signed(arm.benefit):'—'}}</td>
      <td>{{decimal(arm.without_operator_loss)}}</td><td>{{arm.learned_benefit!=null&&Number.isFinite(arm.learned_benefit)?signed(arm.learned_benefit):'—'}}</td><td>{{decimal(arm.update_norm)}}</td><td>{{decimal(arm.update_cosine)}}</td><td>{{decimal(arm.update_relative)}}</td><td>{{decimal(arm.activation_rms)}}</td><td>{{decimal(arm.output_rms)}}</td>
    </tr></tbody>
  </table></div>
  <p>{{t('同一固定拟合批上，降幅 = 原模型损失 − 分支损失。更新按全程累计。移除算子后再次推理，观察表征差与损失降幅是否保留。这里只检验机制，独立留出结果另计。','Loss drop = original − branch loss on a fixed fit batch. Updates are cumulative. The removal test measures activation and loss without the operator. Mechanism checks are separate from holdout evidence.','Baisse = perte initiale − perte de la branche sur un lot fixe. Pas cumulés. On remesure la perte et les activations après retrait de l’opérateur. Ce test du mécanisme est distinct de la validation indépendante.')}}</p>
 </section>
</template>
<style scoped>
.fork-view{padding:clamp(14px,2vw,28px);background:#fff;border:1px solid var(--line);border-radius:14px;min-width:0}
header,.fork-values,.scale-controls{display:flex;align-items:center;flex-wrap:wrap;gap:12px}
header{justify-content:space-between}
header .ant-select{min-width:188px}
p,figcaption{margin-top:6px;font-size:13px;color:var(--muted)}
.intent{font-size:14px;color:var(--text);margin-top:12px;overflow-wrap:anywhere}
figure{margin:18px 0 0;background:var(--canvas);border-radius:12px;padding:15px 20px}
.fork-values{font-size:13px;gap:12px 24px}
.fork-values button{white-space:nowrap;border-radius:6px;padding:4px 8px}
.fork-values button.highlight{background:white;box-shadow:0 1px 4px #364e6b15}
.fork-values strong{font-weight:500}
figcaption strong{font-weight:500;color:var(--tint)}
.fork-values b{margin-left:5px}
i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:7px}
svg{display:block;width:100%;touch-action:pan-y}
svg text{font-size:12px;fill:var(--muted)}
.step-picker{display:block;width:88%;margin:6px 2% 12px auto;accent-color:var(--accent);height:6px;cursor:pointer}
.fork-table{overflow:auto;margin-bottom:12px}
.fork-table table{border-collapse:collapse;width:100%;text-align:right;font-size:13px}
th,td{border-bottom:1px solid var(--line);padding:10px 12px;white-space:nowrap}
th{font-weight:500;color:var(--text)}
th:first-child{text-align:left}
thead th{background:var(--canvas);font-size:12px}
h4{margin:24px 0 8px;font-size:15px}
</style>
