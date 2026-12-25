<script setup lang="ts">
import {computed,ref,watch} from 'vue'
import {Drawer} from 'ant-design-vue'
import {
 ArrowRightOutlined,BranchesOutlined,BulbOutlined,CodeOutlined,ExperimentOutlined,FileSearchOutlined,
 RadarChartOutlined,RetweetOutlined,SwapOutlined
} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {benchmarkLabel,fitAccuracy} from './benchmark'
import {change,type Insights} from './insights'
import TrialSource from './TrialSource.vue'
import SeedReview from './SeedReview.vue'

const props=defineProps<{insights:Insights,runId?:string,compact?:boolean}>()
defineEmits<{open:[id:string],evidence:[id:string]}>()
const icons={revision:BranchesOutlined,counterexample:ExperimentOutlined,control:RetweetOutlined,movement:RadarChartOutlined,cost:SwapOutlined,implementation:FileSearchOutlined}
const program=ref('')
const selected=computed(()=>props.insights.trial.id)
const result=computed(()=>props.insights.result)
const lossChange=computed(()=>{
 const r=result.value
 if(!r||![r.baseline.log_loss,r.candidate.log_loss].every(Number.isFinite))return
 const diff=r.candidate.log_loss-r.baseline.log_loss
 return Math.abs(diff)<0.00005?undefined:(diff>0?'+':'')+diff.toFixed(4)
})
const review=computed(()=>props.insights.review)
const destination=computed(()=>review.value?'F1':selected.value)
const sourceTitle=(id:string)=>id+' · '+t('查看执行源码','Inspect executed code','Voir le code exécuté')
watch(()=>props.runId,()=>{program.value=''})
</script>
<template>
 <nav v-if="compact" class="picks" :aria-label="t('研究洞察','Research insights','Éclairage')">
  <strong><BulbOutlined/> {{t('研究洞察','Research insights','Éclairage')}}</strong>
  <button v-for="fact of insights.highlights" :key="fact.kind" type="button" :title="fact.observation" @click="$emit('open',fact.id)">
   <component :is="icons[fact.kind]"/>{{fact.from?fact.from+' → ':''}}{{fact.id}} · {{fact.title}}
  </button>
  <button type="button" @click="$emit('open',destination)">{{selected}}{{review?' → F1':''}} · <template v-if="insights.seeds">{{t('验证种子均值','Held-out mean','Moyenne de validation')}} (n={{insights.seeds.replication.n}}) {{change(insights.seeds.replication.mean)}} {{t('个百分点','pp','points')}}</template><template v-else>{{insights.title}}</template> <ArrowRightOutlined/></button>
 </nav>
 <section v-else class="insight">
  <header>
   <h3><BulbOutlined/>{{t('研究洞察','Research insights','Éclairage')}}</h3>
   <span>{{benchmarkLabel(insights.status)}}</span>
   <button type="button" class="text-link" @click="$emit('evidence',destination)">
    {{review?t('完整对比','Full comparison','Comparaison complète'):t('查看诊断','View diagnostics','Voir le diagnostic')}} <ArrowRightOutlined/>
   </button>
  </header>
  <SeedReview v-if="insights.seeds" :review="insights.seeds" compact/>
  <div class="forecast" :class="{pending:!result,development:insights.seeds}">
   <div>
    <button type="button" class="verdict" @click="$emit('open',destination)">
     <span>{{selected}}{{review?' → F1':''}}</span> <span v-if="insights.seeds">{{t('开发种子','Development seed','Graine de développement')}} {{insights.seed}}</span> {{insights.title}} <ArrowRightOutlined/>
    </button>
    <div v-if="result" class="score">
     Top-1 <b>{{fitAccuracy(result.baseline.accuracy)}}</b><ArrowRightOutlined/><b>{{fitAccuracy(result.candidate.accuracy)}}</b>
    </div>
    <div v-else class="score">{{t('仅用训练折估计 Top-1 增益','Top-1 gain estimated on training folds only','Gain Top-1 estimé sur les seuls plis d’entraînement')}}</div>
   </div>
   <dl>
    <div><dt>{{t('预计','Forecast','Prévision')}}</dt><dd>{{change(insights.forecast.point)}}</dd></div>
    <template v-if="review">
     <div class="test"><dt>{{t('实测','Test','Test')}}</dt><dd>{{change(review.actual)}}</dd></div>
     <div><dt>{{t('实测 − 预计','Test − forecast','Test − prévision')}}</dt><dd>{{change(review.error)}}</dd></div>
    </template>
    <div v-else><dt>{{t('敏感性范围','Sensitivity range','Plage de sensibilité')}}</dt><dd>{{change(insights.forecast.low)}} … {{change(insights.forecast.high)}}</dd></div>
   </dl>
  </div>
  <div class="context">
   <span>{{t('训练 / 验证 / 测试','Train / validation / test','Entraînement / validation / test')}} {{insights.train}} / {{insights.validation}} / {{insights.test}}</span>
   <span>{{t('种子','Seed','Graine')}} {{insights.seed}}</span>
   <span v-if="result">{{t('测试纠正 / 误伤','Test fixes / new errors','Test corrigés / dégradés')}} {{result.improved}} / {{result.harmed}}</span>
   <span v-if="lossChange" class="loss">{{t('对数损失变化','Log loss change','Variation de perte log.')}} {{lossChange}} {{t('（越低越好）','(lower is better)','(moins est mieux)')}}</span>
   <span>{{t('增益单位为百分点','Gains in pp','Gains en points')}}</span>
  </div>
  <div class="evidence">
   <b>{{t('训练折发现','Training-fold findings','Observations sur les plis')}}</b>
   <button type="button" class="text-link" @click="$emit('open',selected)">{{selected}} · {{t('推导与证据','Derivation and evidence','Dérivation et preuves')}}</button>
   <button v-if="runId" type="button" class="text-link" :title="sourceTitle(selected)" @click="program=selected"><CodeOutlined/> {{t('源码','Code','Code')}}</button>
  </div>
  <div v-for="fact of insights.highlights" :key="fact.kind" class="finding">
   <button type="button" class="drill" :data-insight="fact.kind" @click="$emit('open',fact.id)">
    <strong><component :is="icons[fact.kind]"/> {{fact.from?fact.from+' → ':''}}{{fact.id}} · {{fact.title}}</strong>
    <span class="observation" :title="fact.observation">{{fact.observation}}</span>
    <ArrowRightOutlined/>
   </button>
   <button v-if="runId&&fact.id!==selected" class="code" type="button" :aria-label="sourceTitle(fact.id)" :title="sourceTitle(fact.id)" @click="program=fact.id"><CodeOutlined/></button>
  </div>
  <Drawer v-if="program&&runId" :open="true" :title="sourceTitle(program)" width="min(810px,75vw)" @close="program=''">
   <TrialSource :key="program" :run-id="runId" :diagnostic="program" initially-open/>
  </Drawer>
 </section>
</template>
<style scoped>
.insight,.picks{font-size:13px;color:var(--text);font-variant-numeric:tabular-nums;line-height:1.6;min-width:0}
.insight{container-type:inline-size}
.picks,header,.context,.evidence,.score,.verdict,dl,.forecast{display:flex;align-items:center;gap:5px 14px;flex-wrap:wrap}
.picks{padding:9px var(--gutter);border-bottom:1px solid var(--line);gap:5px 12px}
.picks strong,.picks button,h3,.drill strong,.text-link{display:inline-flex;align-items:center;gap:7px}
.picks button{padding:5px 9px;color:var(--text);border-radius:6px;text-align:left}
.picks button:last-child{color:var(--accent);margin-left:auto}
h3{font-size:15px;color:var(--ink)}
header span,.context,.score,dt{color:var(--muted);font-size:12px}
header .text-link,.context span:last-child,.evidence .text-link:first-of-type{margin-left:auto}
.forecast{margin:12px 0 6px;justify-content:space-between;padding:12px 16px;background:linear-gradient(103deg,#eff6ff,#f4f5ff);border-radius:9px}
.forecast.development{background:var(--canvas);margin-top:7px;padding-block:8px}
.forecast.development .verdict{font-size:14px}
.verdict{flex-wrap:wrap}
.drill[data-insight="implementation"] strong .anticon{color:#604397}
.verdict{color:var(--ink);font-size:16px;font-weight:600;gap:7px}
.verdict span{font-size:13px;color:var(--accent)}
.verdict .anticon{font-size:12px;color:var(--accent)}
.score{margin-top:4px;gap:6px}
.score b,.evidence b{color:var(--ink);font-size:13px}
dl,dd{margin:0}
dl{gap:8px 24px;text-align:right}
dd{color:var(--text);font-size:19px;font-weight:530;line-height:1.35}
dl>div:first-child dd{color:#087770}
.test dd{color:#5b4ab0}
.context{gap:2px 12px}
.evidence{border-top:1px solid var(--line);padding:11px 0 3px;margin-top:11px}
.finding,.drill{display:flex;align-items:center;gap:9px}
.drill{flex:1;min-width:0;padding:7px 2px;text-align:left;border-radius:5px}
.drill strong{color:var(--ink);font-weight:550;flex:none}
.drill .observation{min-width:0;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.drill strong .anticon,h3 .anticon,.picks .anticon{color:var(--accent)}
.drill[data-insight="counterexample"] strong .anticon{color:#6656bc}
.drill[data-insight="movement"] strong .anticon,.context .loss{color:#5b4ab0}
.drill[data-insight="revision"] strong .anticon{color:#097974}
.drill>.anticon{margin-left:auto;color:var(--muted);font-size:12px}
.code{border-radius:4px;color:var(--accent);padding:4px 6px;font-size:15px}
button:hover{color:var(--accent)}
.drill:hover,.code:hover,.picks button:hover{background:var(--canvas)}
button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
@media(max-height:850px){
 .forecast{padding-block:8px;margin-top:8px}
 .evidence{padding-top:7px;margin-top:7px}
 .drill{padding-block:5px}
}
@container(max-width:560px){
 .forecast{gap:10px}
 dl{flex:1 1 100%;justify-content:space-between;text-align:left}
 .drill{display:grid;grid-template-columns:1fr auto;gap:3px}
 .drill strong{grid-column:1/-1;flex-wrap:wrap}
 .context span:last-child{margin-left:0}
}
</style>
