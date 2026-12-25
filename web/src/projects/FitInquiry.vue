<script setup lang="ts">
import {computed,nextTick,ref,watch} from 'vue'
import {ArrowRightOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {fitAccuracy,fitChange,fitInterval,trialProfile,type Benchmark} from './benchmark'
import FitProfile from './FitProfile.vue'
import TrialDetail from './TrialDetail.vue'

const props=defineProps<{benchmark:Benchmark,runId?:string,selection?:string}>()
defineEmits<{visit:[tab:string,id?:string],knowledge:[id:string]}>()
const element=ref<HTMLElement>(),pick=ref('')
const inquiry=computed(()=>props.benchmark.inquiry)
const trials=computed(()=>inquiry.value?.trials??[])
const chosen=computed(()=>props.benchmark.prospective?.choice??inquiry.value?.selection?.id)
const current=computed(()=>trials.value.find(d=>d.id===pick.value)??trials.value.find(d=>d.id===chosen.value)??trials.value.at(-1))
const profile=computed(()=>inquiry.value&&trialProfile(inquiry.value,current.value))
const zeroScale=computed(()=>Math.max(0,...trials.value.flatMap(d=>[d.stats.low,d.stats.high,d.stats.delta]).filter(Number.isFinite).map(Math.abs))||1)
const x=(v:number)=>(50+47*v/zeroScale.value)+'%'
function reveal(){
 nextTick(()=>element.value?.scrollIntoView({block:'start'}))
}
defineExpose({reveal})
watch(()=>trials.value.find(d=>d.id===props.selection)?.id,id=>{
 if(id){
  pick.value=id
  reveal()
 }
},{immediate:true})
</script>
<template>
 <section class="fit-inquiry" ref="element">
  <header class="row">
   <h3>{{t('训练集内诊断','Training diagnostics','Diagnostics sur l’entraînement')}} <span class="note" v-if="trials.length">· {{trials.length}}</span></h3>
   <div class="grow"/>
   <button type="button" v-if="current" class="text-link" @click="$emit('visit','hub',current.id)">{{current.id}} · Evidence Hub <ArrowRightOutlined/></button>
  </header>
  <p class="note">{{t('这些比较用于选择候选。原权重可能见过训练样本，诊断结果不能代替独立测试。','These comparisons guide selection. The original model may have seen the training examples. Independent testing is still required for performance claims.','Ces essais guident la sélection. Le modèle initial a pu voir les exemples d’entraînement. Un test indépendant reste nécessaire pour évaluer les performances.')}}</p>
  <FitProfile v-if="profile" :profile="profile" :classes="benchmark.classes"/>
  <template v-if="current">
   <div class="trial-list">
    <div class="trial-row labels">
     <span>{{t('诊断与修订','Trial and revision','Essai et révision')}}</span>
     <span>{{t('折外对照 · 首种子','Out-of-fold · primary seed','Hors pli · graine principale')}} S{{benchmark.seed}}<br>{{t('基线 → 候选','Baseline → candidate','Référence → candidat')}}</span>
     <span>{{t('准确率增益（百分点）','Accuracy gain (pp)','Gain d’exactitude (points)')}}</span>
     <span>{{t('95% 区间','95% interval','Intervalle à 95 %')}}</span>
     <span>{{t('类别占比压力区间','Class mix bounds','Bornes par composition')}}</span>
    </div>
    <button type="button" class="trial-row" v-for="d in trials" :key="d.id" :data-trial="d.id" :aria-pressed="current.id===d.id" @click="pick=d.id">
     <span class="name">
      <span><b>{{d.id}}</b><span v-if="d.parent"> · {{t('修订自','Revises','Révision de')}} {{d.parent}}</span>
       <strong v-if="chosen===d.id">{{t('已选','Selected','Retenu')}}</strong>
      </span>
      <span class="clip" :title="d.title">{{d.title}}</span>
     </span>
     <span>{{fitAccuracy(d.stats.baseline)}} → {{fitAccuracy(d.stats.candidate)}}</span>
     <span class="interval">
      <span class="range" aria-hidden="true">
       <i v-if="Number.isFinite(d.stats.low)&&Number.isFinite(d.stats.high)" :style="{left:x(d.stats.low),right:x(-d.stats.high)}"/>
       <em v-if="Number.isFinite(d.stats.delta)" :style="{left:x(d.stats.delta)}"/>
      </span>
      <b>{{fitChange(d.stats.delta)}}</b>
     </span>
     <span>{{fitInterval(d.stats.low,d.stats.high)}}</span>
     <span :class="{reversal:d.stats.stress_reversal}">{{fitInterval(d.stats.stress_low,d.stats.stress_high)}}</span>
    </button>
   </div>
   <p v-if="inquiry?.frontier?.length&&trials.length>1" class="note frontier">
    <b>{{t('非支配候选','Nondominated trials','Essais non dominés')}} · {{inquiry.frontier.join(' / ')}}</b>
    {{t('同时考虑准确率增益、压力下界、最差折增益与对数损失。最终选择见下方依据。','Compared on accuracy gain, stress lower bound, worst fold gain and log loss. See the selected trial for the rationale.','Comparaison du gain d’exactitude, de la borne basse, du gain minimal par pli et de la perte logarithmique. Voir le motif dans l’essai retenu.')}}
   </p>
   <div class="row trial-header">
    <b>{{current.id}} · {{current.title}}</b>
    <code v-if="current.site">{{current.site}}</code>
    <button type="button" class="text-link" @click="$emit('visit','hub',current.hypothesis)">{{t('研究假设','Hypothesis','Hypothèse')}} {{current.hypothesis}} <ArrowRightOutlined/></button>
    <button type="button" v-if="current.parent" class="text-link" @click="pick=current.parent">{{t('回看','Compare with','Revoir')}} {{current.parent}}</button>
    <span v-if="chosen===current.id">{{t('已选候选','Selected candidate','Candidat retenu')}}</span>
    <button v-else-if="chosen" type="button" class="text-link" @click="pick=chosen">{{t('查看选中方案','View selected trial','Voir l’essai retenu')}} · {{chosen}}</button>
   </div>
   <TrialDetail :key="current.id" :run-id="runId" :benchmark="benchmark" :trial="current" @knowledge="$emit('knowledge',$event)"/>
  </template>
 </section>
</template>
<style scoped>
.fit-inquiry{scroll-margin:16px;min-width:0;line-height:1.65}
.fit-inquiry header,.trial-header{flex-wrap:wrap}
.fit-inquiry h3{font-size:15px;margin:0!important}
.fit-inquiry>p{margin:6px 0}
.trial-list{margin-top:5px;font-variant-numeric:tabular-nums;overflow:auto}
.frontier b{margin-right:10px}
.trial-row{display:grid;width:100%;grid-template-columns:minmax(0,1.25fr) 1fr 1.25fr .9fr .9fr;gap:12px;align-items:center;padding:10px 14px;border-bottom:1px solid var(--line);text-align:right;font-size:13px;color:var(--text)}
.trial-row>:first-child{text-align:left;min-width:0}
.labels{font-size:12px;color:var(--muted);background:var(--canvas)}
button.trial-row:hover{background:var(--canvas)}
button.trial-row[aria-pressed=true]{background:var(--soft);box-shadow:inset 3px 0 var(--accent)}
.name{display:grid;grid-template-columns:minmax(0,1fr);gap:3px}
.name b{color:var(--tint)}
.name>span:first-child{color:var(--muted);font-size:12px}
.name strong,.trial-header>span{color:#126b66;margin-left:9px;font-size:12px}
.interval{display:grid;grid-template-columns:minmax(40px,1fr) 55px;gap:5px;align-items:center}
.range{position:relative;height:14px;background:linear-gradient(var(--line),var(--line)) center/100% 1px no-repeat;color:var(--tint)}
.range:before,.range i,.range em{position:absolute;top:50%;transform:translateY(-50%)}
.range:before{content:'';height:21px;width:1px;background:#8a9dbe;left:50%}
.range i{height:3px;border-radius:2px;background:currentColor}
.range em{height:9px;width:9px;border-radius:50%;background:currentColor;transform:translate(-50%,-50%)}
.reversal{color:#6252a4}
.trial-header{margin:18px 0 10px;gap:6px 14px}
.trial-header code{font:12px Consolas,monospace;color:var(--muted)}
.trial-header>span{margin-left:auto}
@container(max-width:1000px){.trial-row{gap:8px;font-size:12px;padding:9px 10px}.interval{grid-template-columns:1fr}.range{display:none}}
</style>
