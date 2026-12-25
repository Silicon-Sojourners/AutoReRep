<script setup lang="ts">
import {computed} from 'vue'
import {ArrowRightOutlined,FundOutlined} from '@ant-design/icons-vue'
import {t,locale} from '../i18n'
import {measure} from '../lab/model'
import type {Study} from './model'
import {decisionFor,roleText,validationLabel,verdictText} from './hub'
import DecisionRecord from './DecisionRecord.vue'
import GainInterval from './GainInterval.vue'
import {bounds,change,effect,fitReading,gainUnit,measured,outcomeLabels,readingScope,reuseNote,testLabel,type StudyResults} from './studyResults'

const props=defineProps<{results:StudyResults,study?:Study,compact?:boolean}>()
defineEmits<{open:[],decision:[id:string]}>()
const closed=computed(()=>!props.results.final&&(props.study?.hub?.status==='closed'||props.study?.status==='completed'))
const trial=computed(()=>props.results.selected?props.results.trials.find(d=>d.id===props.results.selected):closed.value?undefined:props.results.trials.at(-1))
const decision=computed(()=>props.study&&decisionFor(props.study,props.results.final?
  props.study.evaluations?.find(e=>e.stage==='target')?.id:trial.value?.id))
const reading=computed(()=>props.results.final??(trial.value&&fitReading(trial.value,decision.value)))
const candidates=computed(()=>!closed.value||!props.compact||trial.value?[]:props.results.trials.map(d=>{
 const j=props.study&&decisionFor(props.study,d.id)
 const r=fitReading(d,j)
 return {d,j,r,delta:effect(r,props.results.higher)}
}))
const extent=computed(()=>candidates.value.reduce((max,{r,delta})=>{
 for(const n of [delta,...(r.interval??[])])if(Number.isFinite(n))max=Math.max(max,Math.abs(n))
 return max
},0))
const gain=computed(()=>reading.value&&effect(reading.value,props.results.higher))
</script>
<template>
 <section class="run-score" :class="{panel:compact}">
  <header class="row">
   <h3><FundOutlined/>{{results.final?testLabel():t('训练集探索','Training exploration','Exploration sur entraînement')}}</h3>
   <span v-if="reading" class="note"><template v-if="compact">{{measure(results.metric)}} {{results.higher?'↑':'↓'}} · </template><template v-if="trial?.id">{{trial.id}} <template v-if="trial.role">{{roleText(trial.role)}}</template> · </template>{{readingScope(reading,results.final?results.test_count:results.train_count)}}</span>
   <span class="note" v-else-if="closed">{{measure(results.metric)}} {{results.higher?'↑':'↓'}} · n = {{results.train_count.toLocaleString(locale())}}</span>
   <div class="grow"/>
   <button v-if="compact" class="text-link" @click="$emit('open')">{{t('研究结果','Results','Résultats')}} <ArrowRightOutlined/></button>
  </header>
  <div class="fit-summary" v-if="candidates.length">
   <div class="head">
    <span>{{t('方案','Trial','Essai')}}</span>
    <span>{{t('基线 → 候选','Baseline → Candidate','Référence → Candidat')}}</span>
    <span>{{t('改善量','Gain','Gain')}}<template v-if="results.unit"> ({{gainUnit(results.unit)}})</template></span>
    <span>{{t('配对增益区间','Paired gain interval','Intervalle du gain apparié')}}</span>
    <span>{{t('审阅结论','Decision','Décision')}}</span>
   </div>
   <div class="measurements">
    <button v-for="{d,j,r,delta} in candidates" :key="d.id" :title="d.title" @click="j?$emit('decision',j.id):$emit('open')">
     <b>{{d.id}} · {{roleText(d.role)||d.hypothesis}}</b>
     <span>{{measured(r.baseline,results.unit)}} → {{measured(r.candidate,results.unit)}}</span>
     <strong :class="{up:delta>0,loss:delta<0}" :title="change(delta,results.unit)">{{change(delta,'')}}</strong>
     <span class="paired" :title="bounds(r,results.unit)"><GainInterval :limits="r.interval" :gain="delta" :extent="extent"/>{{bounds(r,'').trim()}}</span>
     <span>{{j?verdictText(j):'—'}} <ArrowRightOutlined/></span>
    </button>
   </div>
  </div>
  <div v-if="compact&&reading&&gain!=null" class="score-comparison">
   <div class="score-pair">
    <div><span>{{t('原始基线','Baseline','Référence')}}</span><b>{{measured(reading.baseline,results.unit)}}</b></div>
    <ArrowRightOutlined/>
    <div><span>{{t('候选方案','Candidate','Candidat')}}</span><b>{{measured(reading.candidate,results.unit)}}</b></div>
   </div>
   <div class="score-gain" :class="{up:gain>0,loss:gain<0}">
    <span>{{t('相对基线改善','Gain vs baseline','Gain sur la référence')}}</span>
    <b>{{change(gain,'')}} <small>{{gainUnit(results.unit)}}</small></b>
   </div>
   <div class="pair-range">
    <span>{{t('配对增益区间','Paired gain interval','Intervalle du gain apparié')}}</span>
    <b>{{bounds(reading,results.unit)}}</b>
    <GainInterval :gain="gain" :limits="reading.interval"/>
   </div>
  </div>
  <div class="scale" v-else-if="reading&&gain!=null">
   <div><span>{{t('原始基线','Baseline','Référence')}} · {{measure(results.metric)}} {{results.higher?'↑':'↓'}}</span><b>{{measured(reading.baseline,results.unit)}}</b></div>
   <div><span>{{t('候选方案','Candidate','Candidat')}}</span><b>{{measured(reading.candidate,results.unit)}}</b></div>
   <div><span>{{t('相对基线改善','Gain vs baseline','Gain sur la référence')}}</span><b :class="{loss:gain<0,up:gain>0}">{{change(gain,results.unit)}}</b></div>
  </div>
  <footer v-if="reading&&!compact" class="row">
   <span v-if="reading.interval">{{t('配对增益区间','Paired gain interval','Intervalle du gain apparié')}} <b>{{bounds(reading,results.unit)}}</b></span>
   <span v-else-if="results.final">{{bounds(reading,results.unit)}}</span>
   <span v-if="!results.final&&!closed&&!study?.hub">{{t('尚无冻结后测试结果','No post-freeze result yet','Test après gel en attente')}}</span>
   <span class="grow"/>
   <span>{{outcomeLabels(reading)[0]}} <b>{{reading.wins?.toLocaleString(locale())??'—'}}</b></span>
   <span>{{outcomeLabels(reading)[1]}} <b>{{reading.losses?.toLocaleString(locale())??'—'}}</b></span>
  </footer>
  <p v-else-if="!reading&&!closed" class="note">{{t('尚无已测候选，进度见运行轨迹。','No candidate measured yet. See activity for progress.','Aucun candidat mesuré. Consultez le journal pour suivre l’avancement.')}}</p>
  <div v-if="study" class="scope row">
   <b>{{validationLabel(study)}}</b>
   <span v-if="compact&&reading" class="outcome">
    <span>{{outcomeLabels(reading)[0]}} <b>{{reading.wins?.toLocaleString(locale())??'—'}}</b></span>
    <span>{{outcomeLabels(reading)[1]}} <b>{{reading.losses?.toLocaleString(locale())??'—'}}</b></span>
   </span>
   <span v-if="study.hub&&results.final&&study.hub.status!=='validated'">{{t('性能改善不能单独证明机制成立。','A score gain alone cannot establish the mechanism.','Un gain seul ne valide pas le mécanisme.')}}</span>
  </div>
  <DecisionRecord v-if="decision&&!compact" compact :decision="decision" :unit="results.unit" @open="$emit('decision',$event)"/>
  <p v-if="results.reused_benchmark!==false&&results.final" class="note">{{reuseNote()}}</p>
 </section>
</template>
<style scoped>
.run-score{container-type:inline-size;padding:17px var(--gutter);font-variant-numeric:tabular-nums}
.run-score.panel{flex:none;max-height:49%;overflow:auto;padding:clamp(17px,2.1vh,24px) var(--gutter)}
.run-score.panel header{column-gap:12px}
.run-score.panel header h3{font-size:16px}
.score-comparison{display:grid;grid-template-columns:1.13fr .78fr 1fr;align-items:center;gap:clamp(14px,2.2cqi,32px);padding:clamp(14px,2vh,24px) 0}
.score-pair{display:flex;align-items:center;gap:clamp(10px,1.6cqi,20px)}
.score-pair .anticon{color:#8a9bb5;font-size:17px;flex:none;margin-top:26px}
.score-comparison>div,.score-pair>div{min-width:0}
.score-pair>div>span,.score-gain>span,.pair-range>span:first-child{font-size:13px;line-height:1.55;color:var(--muted);display:block}
.score-pair b,.score-gain b{display:block;font-size:clamp(22px,3cqi,32px);line-height:1.24;letter-spacing:-.03em;margin-top:7px;font-weight:600;overflow-wrap:anywhere}
.score-pair>div:first-child b{color:var(--text);font-weight:500}
.score-gain b{color:inherit}
.score-gain small{font-size:13px;letter-spacing:0;font-weight:500;white-space:nowrap}
.pair-range{padding-left:clamp(14px,2.5cqi,30px);border-left:1px solid var(--line)}
.pair-range b{display:block;font-size:13px;line-height:1.5;margin-top:3px;font-weight:550}
.panel .scope{align-items:center;column-gap:11px;row-gap:5px}
.score-comparison~.scope{padding-top:13px;border-top:1px solid var(--line);margin-top:0}
.outcome{order:2;display:flex;align-items:center;gap:14px;margin-left:auto}
.outcome b{color:var(--text);margin-left:2px}
.run-score.panel .scope>b{color:var(--ink);font-weight:600}
.paired{display:grid;grid-template-columns:minmax(0,1fr) 135px;gap:6px;align-items:center;justify-content:flex-end}
.paired:not(:has(.interval-plot)){display:block}
.paired .interval-plot{width:100%;max-width:155px;justify-self:end}
@container(max-width:680px){
 .score-comparison{gap:12px;grid-template-columns:1.2fr .74fr 1fr}
 .score-pair{gap:7px}
 .score-pair b,.score-gain b{font-size:20px}
 .score-gain small,.pair-range b{font-size:12px}
 .paired .interval-plot{display:none}
}
.run-score.panel:has(.fit-summary){display:flex;flex-direction:column}
.run-score.panel:has(.fit-summary)>:is(header,.scope){flex:none}
.run-score h3{font-size:15px}
.scope{font-size:13px;color:var(--muted);margin-top:10px;line-height:1.55;flex-wrap:wrap}
.scope b{color:var(--ink);font-weight:550}
.decision-record{margin-top:10px}
.fit-summary{margin:12px 0 4px;min-height:95px;overflow:auto;overscroll-behavior:contain;scroll-padding-top:50px;border-radius:8px;border:1px solid var(--line)}
.fit-summary :is(.head,button){display:grid;grid-template-columns:.85fr 1.65fr 1.1fr 2.1fr 1.2fr;align-items:center;gap:10px;width:100%;min-width:590px;padding:9px 12px;font-size:13px;line-height:1.5;text-align:right;color:var(--text);overflow-wrap:anywhere}
.fit-summary :is(.head,button)>:first-child{text-align:left}
.fit-summary button{border-top:1px solid var(--line)}
.fit-summary .head{position:sticky;top:0;z-index:1;font-size:12px;background:var(--canvas);color:var(--muted);padding-block:7px;font-weight:500}
.fit-summary button:focus-visible{outline-offset:-2px}
.fit-summary button:hover{background:var(--soft)}
.fit-summary button>span:last-child{color:var(--tint);text-align:right;display:flex;align-items:center;gap:5px;justify-content:end}
.fit-summary strong{font-weight:600}
.fit-summary button>b{font-size:13px}
@container(min-width:900px){.fit-summary :is(.head,button){grid-template-columns:1fr 1.6fr 1fr 2.6fr 1.4fr}}
@container(max-width:710px){.fit-summary .paired{display:block}.fit-summary .paired .interval-plot{display:none}.fit-summary :is(.head,button){grid-template-columns:.9fr 1.65fr .95fr 1.65fr 1.25fr}}
@container(max-width:735px){.fit-summary :is(.head,button){font-size:12px;padding-inline:8px;gap:6px}}
@media(max-height:820px){.fit-summary :is(.head,button){padding-block:6px}.fit-summary .head{padding-block:5px}.fit-summary{margin-top:9px}}
html[data-dual=true] .fit-summary .paired{display:block}
html[data-dual=true] .fit-summary .paired .interval-plot{display:none}
html[data-dual=true] .fit-summary :is(.head,button){padding-block:6px;line-height:1.4;font-size:12px}
.scale{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));margin:14px 0 13px;background:var(--canvas);border:1px solid var(--line);border-radius:10px;padding:17px 0}
.scale div{padding-inline:clamp(12px,2cqi,25px);display:flex;flex-direction:column;gap:6px;justify-content:space-between;min-width:0}
.scale div+div{border-left:1px solid #d9e1ed}
.scale span,footer{color:var(--text);font-size:13px;line-height:1.6}
.run-score>header,.run-score>footer{flex-wrap:wrap;row-gap:4px}
.run-score>header .text-link{white-space:nowrap}
.run-score>p.note{margin-top:7px;font-size:12px}
.scale div:last-child b{font-size:clamp(17px,2.5cqi,27px)}
.scale b{font-size:clamp(19px,3cqi,28px);line-height:1.3;letter-spacing:-.02em;overflow-wrap:anywhere}
.up{color:#087b71}.loss{color:#6651a3}
footer b{font-weight:550}
.run-score p{margin-top:12px}
@media(max-height:950px){.run-score{padding-block:14px}.scale{margin-block:11px;padding:12px 0}}
@media(max-height:805px){
 .run-score{padding-block:11px}
 .run-score.panel{max-height:51%;padding-block:13px}
 .score-comparison{padding-block:11px}
 .score-comparison~.scope{padding-top:10px}
 .scale{margin-block:9px;padding-block:10px}
 .scope{margin-top:6px}
}
</style>
