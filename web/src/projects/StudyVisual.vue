<script setup lang="ts">
import MathLabel from '../components/MathLabel.vue'
import {computed,ref,watch} from 'vue'
import {ArrowRightOutlined,DotChartOutlined,PictureOutlined,ZoomInOutlined,ZoomOutOutlined} from '@ant-design/icons-vue'
import {Button,Empty} from 'ant-design-vue'
import {locale,t} from '../i18n'
import {measure} from '../lab/model'
import {bounds,change,effect,fitReading,gainUnit,measured,measurement,outcomeLabels,readingScope,resultNode,reuseNote,testLabel,trialFor,trialTitle,type StudyResults} from './studyResults'
import {decisionFor} from './hub'
import type {Study} from './model'
const props=defineProps<{results:StudyResults,study:Study,selection:string}>()
const emit=defineEmits<{visit:[section:string,id?:string]}>()
const rows=computed(()=>{
 const r=props.results
 const list=r.trials.map(d=>({id:d.id,name:trialTitle(d),test:false,result:fitReading(d,decisionFor(props.study,d.id))}))
 if(r.final)list.push({id:resultNode(props.study)??'',name:testLabel()+(r.selected?' · '+r.selected:''),test:true,result:r.final})
 return list.map(row=>({...row,gain:effect(row.result,r.higher)}))
})
// A single large effect can obscure all the paired intervals near zero.
// Keep the full range by default. In close-up, mark clipped endpoints explicitly.
const zoom=ref(false)
watch(()=>props.study.id,()=>{zoom.value=false})
const magnitudes=computed(()=>rows.value.map(row=>Math.max(0,...[row.gain,...(row.result.interval??[])].filter(Number.isFinite).map(Math.abs))).filter(Boolean).sort((a,b)=>b-a))
const closeRange=computed(()=>magnitudes.value[1]>0&&magnitudes.value[0]>5*magnitudes.value[1]?magnitudes.value[1]:0)
const extent=computed(()=>{
 const range=(zoom.value&&closeRange.value)||magnitudes.value[0]||1
 const step=10**Math.floor(Math.log10(range))
 return Math.ceil(range/step)*step
})
const pos=(x:number)=>50+44*Math.max(-1,Math.min(1,x/extent.value))
const segment=(a:number,b:number)=>({left:pos(a)+'%',width:pos(b)-pos(a)+'%'})
const active=computed(()=>rows.value.find(r=>r.id===props.selection)??rows.value.at(-1))
const method=computed(()=>trialFor(props.study,active.value?.id))
</script>
<template>
 <section class="panel study-visual">
  <header class="row box-head">
   <h3><DotChartOutlined/> {{t('候选表现','Candidate performance','Résultats des candidats')}}</h3>
   <span class="note">{{measure(results.metric)}} {{results.higher?'↑':'↓'}} · {{gainUnit(results.unit)}}</span>
   <div class="grow"/>
   <button class="text-link" @click="emit('visit','evidence',active?.id)">{{t('研究结果','Results','Résultats')}} <ArrowRightOutlined/></button>
  </header>
  <Empty v-if="!active" :description="study.hub?.status==='closed'?t('已收束，没有候选读数。','Closed without a measured candidate.','Étude close sans mesure.'):t('正在等待第一项测量','Awaiting the first measurement','En attente de la première mesure')"/>
  <div v-else class="canvas">
   <div class="legend">
    <b>{{t('相对基线改善','Gain vs baseline','Gain sur la référence')}}</b>
    <span class="key"><i/>{{t('配对区间','Paired interval','Intervalle apparié')}} · {{t('向右表示改善','Right is better','Gain vers la droite')}}</span>
    <Button v-if="closeRange" size="small" :aria-pressed="zoom" @click="zoom=!zoom">
     <ZoomOutOutlined v-if="zoom"/><ZoomInOutlined v-else/>
     {{zoom?t('全范围','Full range','Vue complète'):t('放大零点附近','Zoom near zero','Zoom autour de zéro')}}
    </Button>
   </div>
   <div class="plot">
    <div class="axis-title">
     <span>{{t('候选方案','Candidate','Candidat')}}</span>
     <span class="ticks" aria-hidden="true"><span v-for="n in [-1,0,1]" :key="n" :style="{left:pos(n*extent)+'%'}">{{n===1?'+':''}}{{measurement(n*extent)}}</span></span>
     <span>{{t('增益','Gain','Gain')}}</span>
    </div>
    <button v-for="r in rows" :key="r.id" :aria-pressed="active.id===r.id" :class="{test:r.test,loss:r.gain<0,neutral:r.gain===0}" @click="emit('visit','visual',r.id)">
     <span class="name"><code>{{r.id}}</code><MathLabel class="clip-two" :title="r.name" :text="r.name"/></span>
     <span v-if="Number.isFinite(r.gain)" class="axis" aria-hidden="true">
      <i :style="segment(Math.min(0,r.gain),Math.max(0,r.gain))"/>
      <em v-if="r.result.interval" :style="segment(r.result.interval[0],r.result.interval[1])"/>
      <strong v-if="Math.abs(r.gain)<=extent" :style="{left:pos(r.gain)+'%'}"/>
      <ArrowRightOutlined v-if="Math.min(r.gain,r.result.interval?.[0]??0)<-extent" class="low"/>
      <ArrowRightOutlined v-if="Math.max(r.gain,r.result.interval?.[1]??0)>extent" class="high"/>
     </span>
     <span v-else/>
     <b>{{change(r.gain,results.unit)}}</b>
    </button>
   </div>
   <div class="scope-key">
    <span v-if="results.trials.length">{{t('训练候选','Training candidates','Candidats sur entraînement')}} · n = {{results.train_count.toLocaleString(locale())}}</span>
    <span v-if="results.final">{{testLabel()}} · n = {{results.test_count.toLocaleString(locale())}}</span>
    <span v-if="closeRange&&zoom">{{t('箭头表示超出刻度','Arrows indicate off-scale values','Flèches hors échelle')}}</span>
   </div>
   <section class="focus" :key="active.id">
    <header class="row">
     <b>{{active.test?testLabel():t('训练集','Training','Entraînement')}} · {{active.id}}</b>
     <span>{{readingScope(active.result,active.test?results.test_count:results.train_count)}}</span>
     <div class="grow"/>
     <button v-if="active.id" class="text-link" @click="emit('visit','hub',active.id)">Evidence Hub <ArrowRightOutlined/></button>
    </header>
    <p v-if="method"><MathLabel :text="trialTitle(method)"/></p>
    <div class="metrics">
     <div><span>{{t('基线 → 候选','Baseline → candidate','Référence → candidat')}}</span><b>{{measured(active.result.baseline,results.unit)}} → {{measured(active.result.candidate,results.unit)}}</b></div>
     <div><span>{{outcomeLabels(active.result)[0]}}</span><b>{{active.result.wins?.toLocaleString(locale())??'—'}}</b></div>
     <div><span>{{outcomeLabels(active.result)[1]}}</span><b>{{active.result.losses?.toLocaleString(locale())??'—'}}</b></div>
    </div>
    <p class="note" v-if="active.result.interval||active.test">
     <template v-if="active.result.interval">{{t('配对增益区间','Paired gain interval','Intervalle du gain apparié')}} · </template>
     {{bounds(active.result,results.unit)}}
    </p>
    <button v-if="active.test&&results.sample_count" class="text-link samples" @click="emit('visit','gallery')"><PictureOutlined/> {{t('查看测试样本','View test samples','Exemples de test')}} <ArrowRightOutlined/></button>
    <p v-if="active.test&&results.reused_benchmark!==false" class="note">{{reuseNote()}}</p>
   </section>
  </div>
 </section>
</template>
<style scoped>
.study-visual{height:100%;display:flex;flex-direction:column;color:var(--text);font-size:14px;overflow-wrap:anywhere;min-height:0;font-variant-numeric:tabular-nums}
.study-visual>header{flex:none}
.study-visual>.ant-empty{margin:auto}
.canvas{overflow:auto;overscroll-behavior:contain;padding:16px var(--gutter);scrollbar-gutter:stable}
.legend,.scope-key{display:flex;gap:6px 16px;flex-wrap:wrap;align-items:center}
.legend{margin-bottom:12px;min-height:26px}
.key{display:flex;gap:8px;align-items:center;margin-left:auto}
.key i{height:3px;width:26px;display:grid;place-items:center;border-radius:3px;background:#098278}
.key i:after{content:'';width:8px;height:8px;background:inherit;border:2px solid white;border-radius:50%;box-shadow:0 0 0 1px #098278;transform:translateY(-4px)}
.legend span,.focus header span,.metrics span{font-size:13px;color:var(--muted)}
.axis-title,.plot button{display:grid;grid-template-columns:minmax(115px,35%) minmax(90px,1fr) minmax(115px,18%);gap:12px;align-items:stretch;width:100%;padding:0 12px;font-size:13px;line-height:1.5;border-radius:6px}
[data-dual=true] .axis-title,[data-dual=true] .plot button{grid-template-columns:minmax(115px,34%) minmax(90px,1fr) minmax(155px,20%)}
.axis-title{padding-block:7px;color:var(--text);background:var(--canvas);font-weight:500}
.axis-title>span:last-child{text-align:right}
.ticks{position:relative;color:var(--muted);font-size:12px}
.ticks span{position:absolute;top:50%;transform:translate(-50%,-50%);white-space:nowrap}
.plot button{--mark:#087c72;min-height:54px;color:var(--text)}
.plot .test{border-top:1px solid var(--line);border-radius:0}
.plot .loss{--mark:#7354ad}
.plot .neutral{--mark:var(--muted)}
.plot button:hover{background:var(--canvas)}
.plot button[aria-pressed=true]{box-shadow:inset 3px 0 var(--accent);background:color-mix(in srgb,var(--soft) 70%,white)}
.name{display:flex;gap:9px;align-items:center;margin-block:8px}
.name code{color:var(--tint);font-weight:600;white-space:nowrap;flex:none;background:var(--soft);padding:2px 6px;border-radius:5px;font-size:12px}
.plot button[aria-pressed=true] code{color:white;background:var(--accent)}
.plot button>b{color:var(--mark);text-align:right;align-self:center}
.axis{position:relative;background:linear-gradient(var(--line),var(--line)) center/88% 1px no-repeat}
.axis:before,.axis:after{content:'';position:absolute;inset:0 50%;border-left:1px solid #8496b6}
.axis:after{inset-inline:6%;border-inline:1px solid var(--line)}
.axis>*{position:absolute;top:50%;transform:translateY(-50%);background:var(--mark);border-radius:6px;z-index:1}
.axis .anticon{color:var(--mark);background:none;font-size:16px}
.axis .low{left:6%;transform:translate(-50%,-50%) rotate(180deg)}
.axis .high{right:6%;transform:translate(50%,-50%)}
.axis i{height:13px;opacity:.22}
.axis em{height:3px}
.axis strong{width:12px;height:12px;transform:translate(-50%,-50%);border:2px solid white;box-shadow:0 0 0 1px var(--mark)}
.scope-key{color:var(--muted);font-size:12px;margin:10px 0}
.scope-key>span+span{border-left:1px solid var(--line);padding-left:16px}
.focus{margin-top:14px;border-top:1px solid var(--line);padding-top:14px}
.focus p{margin:8px 0;line-height:1.6}
.metrics{display:grid;grid-template-columns:2fr 1fr 1fr;padding:12px 16px;background:var(--canvas);border-radius:8px;gap:15px}
.metrics>div+div{padding-left:14px;border-left:1px solid var(--line)}
.metrics b{display:block;font-size:16px;margin-top:6px}
.samples{margin-top:4px}
@media(max-height:820px){
 .canvas{padding-block:10px}
 .legend{margin-bottom:8px}
 .plot button{min-height:43px}
 .name{margin-block:4px}
 .focus,.scope-key{margin-top:8px}
 .focus{padding-top:9px}
 .metrics{padding-block:8px}
 .metrics b{margin-top:2px}
}
</style>
