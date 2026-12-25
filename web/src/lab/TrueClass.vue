<script setup lang="ts">
import {computed,ref,watch} from 'vue'
import {InputNumber,Segmented,Spin} from 'ant-design-vue'
import {api,errorText} from '../api'
import {t} from '../i18n'
import {percent} from '../visual/model'
import {scoreName,type Observations,type Comparator} from './model'
import {probabilityPairs} from './views'
const props=defineProps<{run:string,trial:string,n:number}>()
const raw=ref<Observations>()
const issue=ref(''),against=ref<Comparator>('baseline'),row=ref(1)
const options=computed(()=>['baseline','control','reference'].map(value=>({label:scoreName(value),value})))
const data=computed(()=>raw.value&&probabilityPairs(raw.value.arms.candidate,raw.value.arms[against.value]))
const selected=computed(()=>data.value?.pairs[row.value-1])
const range=computed(()=>{
 const max=data.value?.pairs.reduce((m,p)=>Math.max(m,p.candidate,p.other),0)??1
 return Math.min(1,Math.max(.1,Math.ceil(10*max)/10))
})
const x=(p:number)=>54+p/range.value*330
const y=(p:number)=>354-p/range.value*330
const dots=computed(()=>{
 const plot={up:'',down:'',tie:''}
 for(const pair of data.value?.pairs??[]){
  const key=pair.candidate>pair.other?'up':pair.candidate<pair.other?'down':'tie'
  plot[key]+='M'+x(pair.other).toFixed(2)+' '+y(pair.candidate).toFixed(2)+'h.01'
 }
 return plot
})
function choose(event:PointerEvent){
 const parent=(event.currentTarget as SVGSVGElement)
 const point=parent.createSVGPoint()
 point.x=event.clientX;point.y=event.clientY
 const matrix=parent.getScreenCTM()
 if(!matrix)return
 const cursor=point.matrixTransform(matrix.inverse())
 let distance=Infinity
 for(const pair of data.value?.pairs??[]){
  const d=(cursor.x-x(pair.other))**2+(cursor.y-y(pair.candidate))**2
  if(d<distance){row.value=pair.row;distance=d}
 }
}
watch(()=>[props.run,props.trial,props.n],async(_,__,cleanup)=>{
 let current=true;cleanup(()=>{current=false})
 issue.value='';raw.value=undefined;row.value=1
 try{
  const result=await api.observations(props.run,props.trial)
  if(!current)return
  if(result.task!=='classification'||result.metric!=='log_loss'||result.arms.candidate.length!==props.n)throw Error(t('评分不一致。','Score mismatch.','Scores incohérents.'))
  raw.value=result
 }catch(e){if(current)issue.value=errorText(e)}
},{immediate:true})
</script>
<template>
 <div class="vl-stage" v-if="data&&selected">
  <section class="vl-display">
   <div class="vl-head">
    <h3>{{t('真实类别的预测概率','True-class probability','Probabilité de la vraie classe')}}</h3>
    <Segmented v-model:value="against" :options="options"/>
   </div>
   <div class="plane">
    <svg viewBox="0 0 416 404" @pointerdown="choose" role="img" :aria-label="t('候选与参照的配对概率','Paired probabilities','Probabilités appariées')">
     <path d="M54 24H384L54 354Z" fill="#f1faf8"/><path d="M384 24V354H54Z" fill="#fff6f2"/>
     <g v-for="i in [0,1,2,3,4,5]" :key="i">
      <line x1="54" x2="384" :y1="354-66*i" :y2="354-66*i" stroke="#deE6f0"/>
      <line y1="24" y2="354" :x1="54+66*i" :x2="54+66*i" stroke="#dee6f0"/>
      <text :x="54+66*i" y="371" text-anchor="middle">{{percent(i*range/5,0)}}</text>
      <text x="45" :y="358-66*i" text-anchor="end">{{percent(i*range/5,0)}}</text>
     </g>
     <path d="M54 354L384 24" stroke="#91a6c2" stroke-width="2"/>
     <path v-for="(d,key) in dots" :key="key" :d="d" :class="key" stroke="currentColor" stroke-width="6" stroke-linecap="round" opacity=".7"/>
     <circle :cx="x(selected.other)" :cy="y(selected.candidate)" r="8" fill="none" stroke="var(--ink)" stroke-width="2"/>
     <text x="54" y="15">↑ {{scoreName('candidate')}}</text>
     <text x="219" y="395" text-anchor="middle">{{scoreName(against)}} →</text>
    </svg>
    <div class="annotation">
     <div class="up">{{t('候选更高','Higher','Supérieure')}}<b>{{percent(data.better/n)}}</b>{{data.better}} / {{n}}</div>
     <div class="tie">{{t('相同','Unchanged','Identique')}}<b>{{percent((n-data.better-data.worse)/n)}}</b>{{n-data.better-data.worse}} / {{n}}</div>
     <div class="down">{{t('候选更低','Lower','Inférieure')}}<b>{{percent(data.worse/n)}}</b>{{data.worse}} / {{n}}</div>
    </div>
   </div>
  </section>
  <aside class="vl-aside">
   <h3>{{t('配对样本','Paired sample','Exemple apparié')}}</h3>
   <p>{{t('单击散点查看同一例在两种条件下的预测。','Select a point to compare the same observation in both arms.','Sélectionnez un point pour comparer cet exemple dans les deux groupes.')}}</p>
   <label class="row">#<InputNumber :value="row" :min="1" :max="n" :precision="0" @change="v=>{if(typeof v==='number'&&data?.pairs[v-1])row=v}"/> / {{n}}</label>
   <div v-for="key of (['candidate','other'] as const)" :key="key" class="prob">
    <span>{{scoreName(key==='other'?against:key)}} <b>{{percent(selected[key],3)}}</b></span>
    <i><em :style="{width:100*selected[key]+'%'}"/></i>
   </div>
   <div class="vl-part">
    <h3>{{t('如何读图','Reading the plot','Interprétation')}}</h3>
    <p>{{t('对角线上方表示候选给真实类别的概率更高。由逐例对数损失还原，最低显示概率为 10⁻¹⁵。','Above the diagonal, the candidate assigns more probability to the true label. Recovered from log loss with a 10⁻¹⁵ floor.','Au-dessus de la diagonale, le candidat attribue plus de probabilité à la vraie classe. Calcul depuis la perte log avec un plancher de 10⁻¹⁵.')}}</p>
    <p>{{t('图中比例描述样本变化，不能代替正确率或独立检验。','Descriptive fractions only. They do not measure accuracy or replace an independent test.','Ces proportions descriptives ne mesurent pas l’exactitude et ne remplacent pas un test indépendant.')}}</p>
   </div>
  </aside>
 </div>
 <div v-else class="vl-wait"><Spin v-if="!issue&&!raw"/><span v-else>{{issue||t('无法计算此视图。','View unavailable.','Vue indisponible.')}}</span></div>
</template>
<style scoped>
.plane{display:flex;align-items:center;justify-content:center;gap:clamp(12px,3vw,58px)}
svg{height:clamp(320px,42vh,580px);width:min(75%,600px);cursor:crosshair}
text{fill:var(--muted);font-size:11px}
.up{color:#07876e}.tie{color:#758aa8}.down{color:#c25740}
.annotation{display:grid;gap:22px;font-size:12px;min-width:85px}
.annotation b{display:block;color:inherit;font-size:clamp(19px,1.7vw,30px)}
label{margin:20px 0}
.prob{font-size:13px;margin:14px 0}
.prob span{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}
.prob i,.prob em{display:block;height:9px;background:var(--line);margin-top:5px;border-radius:3px}
.prob em{background:var(--accent)}
</style>
