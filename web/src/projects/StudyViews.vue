<script setup lang="ts">
import MathLabel from '../components/MathLabel.vue'
import {computed} from 'vue'
import {Button,Empty,Select} from 'ant-design-vue'
import {ArrowRightOutlined,RightOutlined,PictureOutlined,ExperimentOutlined,EyeOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {arm,assessmentLabel,gain,hypothesisTests,latestEvidence,primary,score,stage,type Study} from './model'
import {batchName,canInspect,galleryBatches} from './samples'
import SampleViewer from './SampleViewer.vue'
import ResponseLab from './ResponseLab.vue'
import StudyVisual from './StudyVisual.vue'
import FitProfile from './FitProfile.vue'
import GroupBreakdown from './GroupBreakdown.vue'
import ProbeResults from './ProbeResults.vue'
import Narrative from './Narrative.vue'
const props=defineProps<{study:Study,selection:string,gallery:boolean}>()
const emit=defineEmits<{visit:[tab:string,id?:string]}>()
const eligible=computed(()=>props.study.retired?[]:props.study.evaluations.filter(canInspect))
const active=computed(()=>eligible.value.find(e=>e.id===props.selection)??latestEvidence(eligible.value))
const options=computed(()=>eligible.value.map(e=>({label:e.id+' · '+stage(e)+' · '+assessmentLabel(props.study,e),value:e.id})))
const batches=computed(()=>galleryBatches(props.study))
const batch=computed(()=>batches.value.find(e=>e.id===props.selection)??batches.value.findLast(e=>e.stage==='benchmark'||e.stage==='target')??batches.value.at(-1))
const batchOptions=computed(()=>batches.value.map(e=>({value:e.id,label:e.id+' · '+batchName(e)+' · '+e.n})))
const rows=computed(()=>{
 const e=active.value
 if(!e)return []
 const candidate=e.scores.candidate
 return ['baseline','control','reference'].flatMap(k=>{
  const row=e.comparisons.find(c=>c.against===k)
  return row&&Number.isFinite(row.delta)?[{...row,score:e.scores[k],candidate}]:[]
 })
})
const max=computed(()=>Math.max(...rows.value.map(r=>Math.abs(r.delta)))||1)
const probes=computed(()=>hypothesisTests(props.study))
const observations=computed(()=>props.study.grounding?.observations??[])
const responses=computed(()=>{
 const b=props.study.benchmark
 if(!props.gallery&&!props.study.retired&&b?.metric==='accuracy'&&b.inquiry?.trials.length)return b
})
const profile=computed(()=>!props.gallery&&!props.study.retired&&!responses.value&&props.study.benchmark?.inquiry?.profile)
const recorded=computed(()=>!props.gallery&&!props.study.retired?props.study.study_results:undefined)
const supportedBy=(id:string)=>props.study.hypotheses?.filter(h=>h.observations.includes(id))??[]
</script>
<template>
 <div :class="responses||profile||recorded?'visual-grid':'visual-pages'">
 <StudyVisual v-if="recorded" :study="study" :results="recorded" :selection="selection" @visit="(tab,id)=>emit('visit',tab,id)"/>
 <ResponseLab v-else-if="responses" :benchmark="responses" :selection="selection" @visit="(tab,id)=>emit('visit',tab,id)"/>
 <section v-else-if="profile" class="panel initial-profile">
  <FitProfile :profile="profile" :classes="study.benchmark?.classes" open/>
 </section>
 <section v-if="!gallery&&observations.length&&!study.retired" class="panel observations">
  <header class="box-head row">
   <h3><EyeOutlined/>{{t('观测记录','Measurements','Observations')}} <span class="note count">{{observations.length}}</span></h3>
   <div class="grow"/>
   <button class="text-link" @click="emit('visit','trace')">{{t('执行轨迹','Activity','Journal')}} <ArrowRightOutlined/></button>
  </header>
  <details v-for="(o,i) in observations" :key="o.id" :open="i===0">
   <summary><code>{{o.id}}</code><MathLabel :text="o.title"/><RightOutlined/></summary>
   <Narrative :content="o.finding"/>
     <div v-if="o.sites?.length" class="site note">
      <span>{{t('观测位置','Sites','Sites')}}</span>
      <code v-for="(site,j) in o.sites" :key="j">{{site}}</code>
     </div>
     <footer v-if="supportedBy(o.id).length" class="row">
      <span class="note">{{t('关联假设','Linked hypotheses','Hypothèses liées')}}</span>
    <Button size="small" v-for="h in supportedBy(o.id)" :key="h.id" @click="emit('visit','hub',h.id)">{{h.id}} <ArrowRightOutlined/></Button>
   </footer>
  </details>
 </section>
 <section v-if="gallery" class="panel readings gallery-batches">
  <header class="box-head row">
   <h3><PictureOutlined/>{{t('样本展厅','Sample gallery','Galerie')}} <span class="note"> · {{batches.length}} {{batches.length===1?t('个批次','batch','lot'):t('个批次','batches','lots')}}</span></h3>
   <div class="grow"/>
   <template v-if="batch">
    <Select :value="batch.id" :options="batchOptions" :aria-label="t('选择批次','Choose batch','Choisir un lot')" @change="v=>emit('visit','gallery',String(v))"/>
    <button v-if="batch.stage==='fit'" class="text-link" @click="emit('visit','overview')">{{t('原模型概览','Baseline overview','Modèle initial')}} <ArrowRightOutlined/></button>
    <button v-else class="text-link" @click="emit('visit','evidence',batch.id)">{{t('批次结果','Batch results','Résultats du lot')}} <ArrowRightOutlined/></button>
   </template>
  </header>
  <SampleViewer v-if="batch" :key="study.id+batch.id" :study="study" :evaluation="batch" embedded/>
  <Empty v-else :description="study.retired?t('研究已撤回。','Study withdrawn.','Étude retirée.'):t('还没有保存逐样本预测的已评分批次。','No scored batches with saved predictions yet.','Aucun lot évalué avec des prédictions enregistrées.')"/>
 </section>
 <ProbeResults v-else-if="!recorded&&probes.length&&!active" :study="study" :selection="selection" :probes="probes" @select="emit('visit','visual',$event)" @open="emit('visit','hub',$event)" @samples="emit('visit','gallery',$event)"/>
 <section v-else-if="!recorded&&((!responses&&!profile)||active)" class="panel readings">
  <header class="box-head row">
   <h3><ExperimentOutlined/>{{t('候选与对照','Candidate and controls','Candidat et témoins')}}</h3>
   <div class="grow"/>
   <Select v-if="active" :value="active.id" :options="options" :aria-label="t('选择评测','Choose evaluation','Choisir une évaluation')" @change="v=>emit('visit','visual',String(v))"/>
  </header>
  <Empty v-if="!active" :description="study.retired?t('研究已撤回，无正式证据。','Withdrawn. No formal evidence.','Étude retirée sans preuve formelle.'):t('完成评分与独立复算后，可在此查看对照。','Comparisons appear after scoring and independent review.','La comparaison sera disponible après notation et vérification indépendante.')"/>
  <div v-else class="plot">
   <header class="row">
    <b>{{primary(active.metric)}}</b>
    <span>{{arm('candidate')}} · {{score(active.metric,active.scores.candidate)}}</span>
    <div class="grow"/>
    <button class="text-link" @click="emit('visit','evidence',active.id)">{{t('结果与区间','Results and intervals','Résultats et intervalles')}} <ArrowRightOutlined/></button>
   </header>
   <div class="paired" v-if="rows.length">
    <div class="note">{{t('对照','Comparator','Comparateur')}}</div>
    <div class="note">{{t('分数','Score','Score')}}</div>
    <div class="row note">{{t('退化','Worse','Dégradation')}}<div class="grow"/>{{t('改善','Better','Amélioration')}}</div>
    <div class="note">{{t('候选增益','Gain','Gain')}}</div>
    <template v-for="row in rows" :key="row.against">
     <span>{{arm(row.against)}}</span>
     <b>{{score(active.metric,row.score)}}</b>
     <div class="track"><i :class="{negative:row.delta<0}" :style="{left:50+Math.min(0,row.delta)*49/max+'%',width:Math.abs(row.delta)*49/max+'%'}"/></div>
     <strong>{{gain(active.metric,row.delta)}}</strong>
    </template>
   </div>
   <GroupBreakdown v-if="active.descriptive" :data="active.descriptive" :metric="active.metric" expanded/>
   <footer class="row">
    <div class="grow"/>
    <Button @click="emit('visit','gallery',active.id)"><PictureOutlined/>{{t('逐例对照','Inspect samples','Voir les exemples')}}</Button>
   </footer>
  </div>
 </section>
 </div>
</template>
<style scoped>
.visual-pages,.visual-grid{height:100%;min-height:0}
.visual-grid{display:grid;gap:var(--gap);grid-template-columns:minmax(0,1fr) var(--rail);grid-template-rows:100%;overflow:auto}
.visual-grid>.panel:only-child{grid-column:1/-1}
.visual-grid>.initial-profile{overflow:auto;padding:10px var(--gutter)}
.initial-profile :deep(details.fit-profile){border-top:0;margin:0}
.visual-grid>.observations{margin:0;overflow:auto}
.visual-grid>.observations header{position:sticky;top:0;background:white;z-index:1}
.visual-grid>.panel:nth-child(n+3){grid-column:1/-1;margin-top:0}
.visual-grid>.observations .note{font-size:12px}
.visual-grid>.observations details[open]{background:color-mix(in srgb,var(--soft) 24%,white)}
.visual-pages:has(.gallery-batches){overflow:auto}
.gallery-batches{height:100%;display:flex;flex-direction:column;min-height:338px}
.gallery-batches>.box-head{flex:none}
.gallery-batches :deep(.embedded){min-height:0;overflow:auto;flex:1;padding-block:14px;scrollbar-gutter:stable}
.gallery-batches :deep(.sample-replay>header){position:sticky;top:-14px;z-index:3;background:#fff;margin:0 0 14px;padding:3px 0 14px}
.gallery-batches :deep(.identity){display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.gallery-batches :deep(.identity h3){margin:0 8px 0 0;font-size:16px}
.gallery-batches :deep(.sample-strip){margin-bottom:16px;overflow:auto;flex-wrap:nowrap}
.gallery-batches :deep(.sample-strip button){flex:1 0 auto;max-width:150px;justify-content:center;padding:5px 7px;gap:9px}
.gallery-batches :deep(.sample-strip canvas){width:48px;height:48px}
.ant-select{width:clamp(220px,28vw,390px)}
.observations .count{font-variant-numeric:tabular-nums;padding:1px 6px;background:var(--canvas);border-radius:5px}
.observations details{padding:0 var(--gutter) 16px;margin:0}
.observations details:first-of-type{border:0}
.observations details:not([open]){padding-bottom:0}
summary{padding:16px 0;font-size:14px;color:var(--ink);line-height:1.5;overflow-wrap:anywhere;display:flex;align-items:center;gap:10px;font-weight:500}
summary .anticon{margin-left:auto;font-size:11px;color:var(--muted)}
details[open] summary .anticon{transform:rotate(90deg)}
summary:hover,summary:hover .anticon{color:var(--accent)}
summary code{color:var(--tint);background:var(--soft);border-radius:5px;font-weight:600;padding:2px 6px;font-size:12px}
.observations .site,.observations footer{display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-top:12px}
.observations .site>span,.observations footer>span{margin-right:3px}
.observations .site code{overflow-wrap:anywhere;font-family:Consolas,monospace;color:var(--text);background:white;border:1px solid var(--line);padding:2px 6px;border-radius:5px}
.observations footer .ant-btn{font-size:12px}
.plot{padding:var(--gutter);font-size:14px;color:var(--text)}
.plot header span{padding-left:10px}
.paired{display:grid;grid-template-columns:18% 14% 1fr 19%;gap:16px 14px;align-items:center;margin:22px 0 28px;font-size:13px}
.paired>*:nth-child(4n){text-align:right}
.track{height:10px;background:var(--canvas);border-radius:8px;position:relative}
.track:after{content:'';position:absolute;width:2px;background:#98a9c1;height:22px;left:50%;top:-6px}
.track i{height:100%;position:absolute;background:#138b9e;border-radius:4px}
.track i.negative{background:#7b6cc2}
footer{margin-top:16px}
</style>
