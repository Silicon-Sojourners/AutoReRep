<script setup lang="ts">
import MathLabel from '../components/MathLabel.vue'
import {computed,ref,nextTick,watch} from 'vue'
import {ArrowRightOutlined,BarChartOutlined,PictureOutlined,ExperimentOutlined,AimOutlined,SlidersOutlined,FileSearchOutlined,FilterOutlined,ReadOutlined,TableOutlined,BranchesOutlined,FundOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {measure} from '../lab/model'
import {benchmarkLabel,candidateComparison,comparisonRows,directionRows,fitGain,panelResult,scoredResult,replications} from './benchmark'
import type {Study} from './model'
import ProtocolReview from './ProtocolReview.vue'
import Narrative from './Narrative.vue'
import {methodRecords} from './actions'
import FitInquiry from './FitInquiry.vue'
import ScoredMetrics from './ScoredMetrics.vue'
import ResearchInsights from './ResearchInsights.vue'
import CandidateComparison from './CandidateComparison.vue'
import SeedReview from './SeedReview.vue'
import DirectionReview from './DirectionReview.vue'
import MathReview from './MathReview.vue'
import {mathReview} from './mathReview'
import TrainingReview from './TrainingReview.vue'
import {researchInsights,reviewedForecast} from './insights'

const props=defineProps<{study:Study,full?:boolean,selection?:string,separateProtocol?:boolean}>()
defineEmits<{visit:[tab:string,id?:string],knowledge:[unit:string]}>()
const source=computed(()=>props.study.source_protocol??props.study.project.source_protocol)
const test=computed(()=>props.study.benchmark)
const result=computed(()=>scoredResult(test.value))
const seeds=computed(()=>replications(test.value))
const directions=computed(()=>directionRows(test.value))
const math=computed(()=>mathReview(test.value?.inquiry))
const fullTraining=computed(()=>{
 const q=test.value?.inquiry
 return [...q?.training_probes??[],...q?.trials??[]].filter(row=>row.full_training?.rows.length)
})
const panel=computed(()=>panelResult(test.value))
const insights=computed(()=>!props.full&&researchInsights(test.value))
const reviewed=computed(()=>reviewedForecast(test.value))
const scores=computed(()=>result.value?comparisonRows(result.value):[])
const design=computed(()=>test.value?.design)
const inquiry=ref<InstanceType<typeof FitInquiry>>()
const diagnosed=computed(()=>test.value?.inquiry?.trials?.length||test.value?.inquiry?.profile)
const diagnosticId=computed(()=>test.value?.prospective?.choice||test.value?.inquiry?.selection?.id||test.value?.inquiry?.trials?.at(-1)?.id)
const classification=computed(()=>result.value?.metric==='accuracy')
const transfer=computed(()=>classification.value?test.value?.transfer:undefined)
const sources=computed(()=>methodRecords(props.study).sources)
const partitions=computed(()=>{
 const b=test.value
 if(!b)return []
 return [
  {label:t('训练','Train','Entraînement'),n:b.train_count},
  {label:t('验证','Validation','Validation'),n:b.validation_count},
  {label:t('测试','Test','Test'),n:b.test_count}
 ]
})
const hasClasses=computed(()=>classification.value&&result.value?.per_class?.some(row=>row.n>0))
const paper=ref<HTMLElement>()
const activeSection=ref('.summary')
const sections=computed(()=>[
 {anchor:'.summary',name:t('对比概览','Overview','Aperçu'),icon:BarChartOutlined},
 {anchor:'.seed-review',name:t('跨种子验证','Held-out seeds','Validation'),icon:BranchesOutlined,show:!!seeds.value},
 {anchor:'.training-review',name:t('拟合内与折外','Training & folds','Entraînement et plis'),icon:SlidersOutlined,show:!!fullTraining.value.length},
 {anchor:'.method',name:t('干预设计','Intervention','Intervention'),icon:ExperimentOutlined},
 {anchor:'.results',name:t('实测指标','Test metrics','Mesures'),icon:TableOutlined,show:!!result.value},
 {anchor:'.results .gain-forecast',name:t('预测与实测','Forecast vs. test','Prévision et test'),icon:AimOutlined,show:!!reviewed.value},
 {anchor:'.transfer',name:t('误差复盘','Error analysis','Analyse des erreurs'),icon:FundOutlined,show:!!transfer.value},
 {anchor:'.class-details',name:t('类别变化','Class changes','Par classe'),icon:FilterOutlined,show:!!hasClasses.value},
 {anchor:'.candidate-comparison',name:t('候选对比','Compare candidates','Comparer les candidats'),icon:BarChartOutlined,show:!!candidateComparison(test.value)},
 {anchor:'.math-review',name:t('推导与反证','Derivation checks','Vérification des dérivations'),icon:FileSearchOutlined,show:!!math.value},
 {anchor:'.direction-review',name:t('方向与预测','Direction & forecast','Direction et prévision'),icon:ExperimentOutlined,show:!!directions.value.length},
 {anchor:'.review',name:t('独立审阅','Independent review','Examen'),icon:ReadOutlined,show:!!(result.value||test.value?.review)},
 {anchor:'.fit-inquiry',name:t('训练诊断','Training diagnostics','Diagnostic interne'),icon:SlidersOutlined,show:!!diagnosed.value}
].filter(section=>section.show!==false))
function jump(anchor:string){
 const target=paper.value?.querySelector(anchor)
 if(!target)return
 if(target instanceof HTMLDetailsElement)target.open=true
 if(anchor==='.review')target.querySelector('details')?.setAttribute('open','')
 target.scrollIntoView({block:'start'})
 activeSection.value=anchor
}
function position(){
 const node=paper.value
 if(!node)return
 const top=node.getBoundingClientRect().top+22
 activeSection.value=sections.value.findLast(item=>{
  const y=node.querySelector(item.anchor)?.getBoundingClientRect().top
  return y!=null&&y<=top
 })?.anchor||'.summary'
}
watch(()=>props.selection,id=>{
 if(id==='F1')nextTick(()=>jump('.summary'))
 if(id==='math')nextTick(()=>jump('.math-review'))
},{immediate:true})
</script>
<template>
 <section v-if="!study.retired&&(source||test)" class="panel study-comparison" :class="{indexed:full&&test}">
  <aside v-if="full&&test" class="result-rail">
   <h3><FileSearchOutlined/>{{t('结果索引','Contents','Sommaire')}}</h3>
   <nav :aria-label="t('结果索引','Results index','Sommaire des résultats')">
    <button v-for="section of sections" :key="section.anchor" type="button" :aria-current="activeSection===section.anchor?'location':undefined" @click="jump(section.anchor)">
     <component :is="section.icon"/>{{section.name}}
    </button>
   </nav>
   <ProtocolReview v-if="source" :source="source" :metric="test.metric"/>
  </aside>
  <div ref="paper" class="result-paper" @scroll.passive="position">
  <div class="summary">
   <ResearchInsights v-if="insights" :insights="insights" :run-id="study.id" @open="$emit('visit','hub',$event)" @evidence="$emit('visit','evidence',$event)"/>
   <div v-else-if="test" class="benchmark">
    <header class="row">
     <h3><BarChartOutlined/>{{t('独立测试集对比','Independent test comparison','Comparaison sur test indépendant')}}</h3>
     <span class="tag-state">{{benchmarkLabel(test.status)}}</span>
     <div class="grow"/>
     <button v-if="full&&diagnosed" type="button" class="text-link inquiry-jump" @click="inquiry?.reveal()">{{test.inquiry?.selection?t('追溯候选选择','Trace selection','Retracer la sélection'):t('查看训练集内诊断','View training diagnostics','Voir les diagnostics')}} <ArrowRightOutlined :rotate="90"/></button>
     <button v-if="!full" type="button" class="text-link" @click="$emit('visit','evidence',result?'F1':diagnosticId)">{{!result&&diagnosticId?diagnosticId+' · '+t('查看诊断','View diagnostic','Voir le diagnostic'):t('查看对比','View comparison','Voir la comparaison')}} <ArrowRightOutlined/></button>
     <button v-else-if="result" type="button" class="text-link" @click="$emit('visit','gallery','F1')"><PictureOutlined/> {{t('逐例对照','Compare samples','Comparer les exemples')}} <ArrowRightOutlined/></button>
    </header>
    <div class="row splits">
     <span v-for="row in partitions" :key="row.label">{{row.label}} <b>{{row.n}}</b></span>
     <span v-if="seeds">{{t('开发 / 验证种子','Development / held-out seeds','Graines de développement / validation')}} <b>{{seeds.rows.length-seeds.replication.n}} / {{seeds.replication.n}}</b></span>
     <span v-else>{{t('随机种子','Seed','Graine')}} <b>{{test.seed}}</b></span>
     <span>{{measure(test.metric)}}</span>
    </div>
    <SeedReview v-if="seeds&&!full" :review="seeds" compact/>
    <p v-else-if="seeds" class="note">{{t('主要结果使用未参与选案的种子。单种子预测、逐例对照和详细指标来自开发种子','Headline results use held-out seeds. The single-seed forecast, samples, and detailed metrics use development seed','Le résultat principal utilise les graines de validation. La prévision individuelle, les exemples et les détails portent sur la graine de développement')}} {{test.seed}}.</p>
    <p v-else-if="result" class="row reading">
     <span>{{t('原始基线','Original baseline','Modèle initial')}} <b>{{scores[0].baseline}}</b></span>
     <ArrowRightOutlined/>
     <span>{{t('候选方案','Candidate','Candidat')}} <b>{{scores[0].candidate}}</b></span>
     <strong>{{scores[0].delta}}</strong>
    </p>
    <p v-else-if="test.status==='exploring'" class="note">{{t('只用提供的训练样本探索。候选冻结后，在同一测试分区上比较一次。','Exploration uses supplied training examples only. The frozen candidate and baseline are compared once on the same test split.','Les exemples d’entraînement fournis servent à l’exploration. Le candidat figé et la référence seront comparés une fois sur la même partition de test.')}}</p>
    <p v-else-if="test.status==='frozen'" class="note">{{t('候选已锁定，等待独立测试结果。','Candidate locked. Awaiting independent test results.','Candidat figé. En attente des résultats indépendants.')}}</p>
    <p v-else class="note">{{t('缺少完整且一致的测试记录，无法比较。','No complete, consistent test record is available.','Aucun relevé de test complet et cohérent n’est disponible.')}}</p>
   </div>
   <ProtocolReview v-if="source&&!separateProtocol&&!(full&&test)" :source="source" :metric="test?.metric||study.project.metric"/>
   <div v-if="!test" class="scope-note">
    <span>{{t('暂无原测试集对比记录。诊断或留出结果只适用于各自的评测分区。','No comparison on the original test set is recorded. Diagnostics and holdout results apply only to their respective splits.','Aucune comparaison sur le jeu de test initial n’est enregistrée. Chaque résultat concerne uniquement sa partition.')}}</span>
    <button v-if="!full" type="button" class="text-link" @click="$emit('visit','evidence')">{{t('研究结果','Results','Résultats')}} <ArrowRightOutlined/></button>
   </div>
  </div>
  <template v-if="full&&test">
   <SeedReview v-if="seeds" :review="seeds"/>
   <TrainingReview v-if="fullTraining.length" :key="study.id+selection" :selection="selection" :trials="fullTraining" :chosen="test.prospective?.choice??test.inquiry?.selection?.id" @open="$emit('visit','hub',$event)"/>
   <div v-if="panel" class="panel-review">
    <b><AimOutlined/> {{panel.choice}} · {{t('保留种子平均增益','Mean gain on held-out seeds','Gain moyen sur les graines de validation')}}</b>
    <span>{{t('冻结预测','Frozen forecast','Prévision figée')}} <b>{{fitGain(panel.point)}}</b></span>
    <span>{{t('实测均值','Observed mean','Moyenne observée')}} <b>{{fitGain(panel.actual)}}</b></span>
    <span>{{t('绝对误差','Absolute error','Erreur absolue')}} <b>{{fitGain(panel.error).replace(/^\+/,'')}}</b></span>
    <span>{{t('零增益预测误差','Zero-gain forecast error','Erreur de la prévision nulle')}} <b>{{fitGain(panel.zero).replace(/^\+/,'')}}</b></span>
   </div>
   <section class="method">
    <div class="row">
     <h3><ExperimentOutlined/><MathLabel :text="test.candidate?.title||test.name"/></h3>
     <code v-if="test.candidate">{{test.candidate.entry}}</code>
     <div class="grow"/>
     <button type="button" class="text-link" @click="$emit('visit','trace')">{{t('核对运行记录','Inspect activity','Consulter le journal')}} <ArrowRightOutlined/></button>
    </div>
    <div v-if="design" class="references row">
     <button type="button" class="text-link" @click="$emit('visit','hub',design.hypothesis)">{{design.hypothesis}} · Evidence Hub <ArrowRightOutlined/></button>
     <span>{{t('研究单元与方法','Research units and methods','Unités et méthodes')}}</span>
     <span v-for="card in design.cards" :key="card">
      <template v-for="(id,i) in card.split('/')" :key="id"><span v-if="i"> / </span><button type="button" class="text-link" :title="i?sources.get(card)?.method:sources.get(card)?.unit" @click="$emit('knowledge',id)">{{id}}</button></template>
     </span>
    </div>
    <details class="design">
     <summary>{{t('算法、测试条件与适用范围','Algorithm, test conditions and limitations','Algorithme, conditions et limites')}}</summary>
     <Narrative v-if="test.candidate?.description" :content="test.candidate.description"/>
     <p class="note">{{test.policy}}</p>
     <p class="note" v-if="test.candidate?.limitations">{{test.candidate.limitations}}</p>
     <p class="note" v-for="item in test.limitations" :key="item">{{item}}</p>
    </details>
    <details v-if="design" class="design">
     <summary>{{t('方法推导、竞争解释与反证条件','Derivation, rival explanation and falsifier','Dérivation, explication concurrente et réfutation')}}</summary>
     <p v-for="id in design.cards.filter(card=>sources.get(card)?.method)" :key="id" class="note">{{id}} · <MathLabel :text="sources.get(id)?.method"/> <span v-if="sources.get(id)?.unit"> · <MathLabel :text="sources.get(id)?.unit"/></span></p>
     <Narrative :content="design.derivation"/>
     <b>{{t('竞争解释','Rival explanation','Explication concurrente')}}</b>
     <Narrative :content="design.rival"/>
     <b>{{t('反证条件','Falsifier','Critère de réfutation')}}</b>
     <Narrative :content="design.falsifier"/>
    </details>
   </section>
   <ScoredMetrics v-if="result" :test="test" :result="result" :scores="scores" :has-seeds="!!seeds"/>
   <CandidateComparison v-if="diagnosed" :benchmark="test" @open="$emit('visit','hub',$event)"/>
   <MathReview v-if="math" :review="math" @open="$emit('visit','hub',$event)"/>
   <DirectionReview v-if="directions.length" :rows="directions" @open="$emit('visit','hub',$event)"/>
   <section v-if="result||test.review" class="review">
    <h3><ReadOutlined/>{{t('独立审阅','Independent review','Examen indépendant')}}</h3>
    <details v-if="test.review&&diagnosed">
     <summary>{{t('展开模型分析 · 数值以上方实测为准','Read the model analysis · verify figures above','Afficher l’analyse du modèle · vérifier les valeurs ci-dessus')}}</summary>
     <Narrative :content="test.review"/>
    </details>
    <Narrative v-else-if="test.review" :content="test.review"/>
    <p v-else class="note">{{t('暂无独立审阅记录。','No independent review is recorded.','Aucun examen indépendant enregistré.')}}</p>
   </section>
   <FitInquiry v-if="diagnosed" ref="inquiry" :run-id="study.id" :benchmark="test" :selection="selection" @visit="(tab,id)=>$emit('visit',tab,id)" @knowledge="$emit('knowledge',$event)"/>
  </template>
  </div>
 </section>
</template>
<style scoped>
.study-comparison{color:var(--text);text-align:left;line-height:1.55;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.indexed{height:100%;display:grid;grid-template-columns:clamp(202px,17%,232px) minmax(0,1fr);grid-template-rows:minmax(0,1fr);min-height:382px}
.indexed .result-paper,.result-rail{overflow:auto;scrollbar-gutter:stable;min-width:0}
.result-rail{background:#fbfcff;border-right:1px solid var(--line);padding:18px 10px 16px 15px;scrollbar-gutter:auto}
.result-rail h3{padding:0 8px;font-size:14px}
.result-rail nav{display:grid;gap:3px;margin-block:14px 22px}
.result-rail button{display:flex;align-items:center;gap:9px;font-size:13px;color:var(--text);padding:10px 12px;border-radius:7px;min-height:38px}
.result-rail button .anticon{font-size:16px;color:var(--muted)}
.result-rail button:is(:hover,[aria-current]) .anticon{color:inherit}
.result-rail button:hover,.result-rail [aria-current]{background:var(--soft);color:var(--tint)}
.result-rail [aria-current]{font-weight:600;box-shadow:inset 3px 0 var(--accent)}
.result-rail .protocol{border-top:1px solid var(--line);padding:16px 7px 0}
.panel-review{display:flex;align-items:baseline;flex-wrap:wrap;gap:6px 20px;font-size:13px;padding:0 var(--gutter) 16px;color:var(--muted)}
.panel-review b{color:var(--tint);font-weight:550}
.summary,.result-paper>section{padding:18px var(--gutter)}
.summary:has(.insight){padding-block:14px}
.summary{display:grid;grid-template-columns:minmax(0,1fr) minmax(280px,34%);gap:20px;align-items:start}
.summary>:only-child{grid-column:1/-1}
.summary>:nth-child(2){border-left:1px solid var(--line);padding-left:22px}
.scope-note{font-size:13px;line-height:1.75}
.scope-note button{display:block;margin-top:8px}
.benchmark h3,.result-paper>section h3{font-size:15px}
.benchmark .note{margin-top:12px}
.splits{margin-top:13px;font-size:13px;color:var(--muted);gap:7px 20px}
.reading{margin-top:12px;gap:7px 15px;font-size:13px}
.reading b,.reading strong{margin-left:6px;font-size:19px}
.reading strong{color:var(--tint);background:var(--canvas);border-radius:6px;padding:3px 10px}
.result-paper>section{border-top:1px solid var(--line)}
.result-paper>section h3{margin:0 0 9px}
.method .row{margin-bottom:5px;flex-wrap:wrap}
.method .references{font-size:13px;gap:5px 16px;margin-top:9px}
.references span{color:var(--muted)}
.method .design{margin:6px 0 0;padding:0;border:0;font-size:13px}
.method .design:not([open]){display:inline-block;margin-right:26px}
.design summary{cursor:pointer;color:var(--accent)}
.design[open] summary{margin-bottom:6px}
.method h3{margin:0!important}
.method .note,.review .note{margin-top:6px}
.method code{color:var(--accent)}
@container(max-width:1110px){.indexed{grid-template-columns:196px minmax(0,1fr)}.result-rail{padding:15px 10px}.result-rail button{padding:9px 8px;font-size:13px}}
@container(max-width:960px){.summary{gap:14px;grid-template-columns:minmax(0,1fr) minmax(252px,34%)}.summary>:nth-child(2){padding-left:14px}.reading b,.reading strong{font-size:15px}}
@container(max-width:920px){.indexed{grid-template-columns:164px minmax(0,1fr)}.result-rail button{font-size:12px}}
</style>
