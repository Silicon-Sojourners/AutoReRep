<script setup lang="ts">
import {computed,ref} from 'vue'
import {Drawer} from 'ant-design-vue'
import {ArrowRightOutlined,ExperimentOutlined,FileSearchOutlined,ReadOutlined,ScanOutlined,SlidersOutlined,SwapOutlined} from '@ant-design/icons-vue'
import {t,ui} from '../i18n'
import AgentStory from './AgentStory.vue'
import StoryText from './StoryText.vue'
import type {Story} from './researchStory'
import Article from '../components/Article.vue'
import MathLabel from '../components/MathLabel.vue'
import {localized,projectTitle} from './catalog'
import {briefText} from './brief'
import {chosenStep,roleText,verdictText} from './hub'
import {trialTitle} from './studyResults'
import type {Study} from './model'
import type {executiveBrief} from './executiveBrief'
import BriefPlot from './BriefPlot.vue'
import ImplementationReview from './ImplementationReview.vue'

const props=defineProps<{study:Study,narrative?:boolean,brief:NonNullable<ReturnType<typeof executiveBrief>>}>()
defineEmits<{visit:[section:string,id?:string]}>()
const publication=ref<Story>()
function readArticle(article?:Story){
 publication.value=article
 sheet.value='report'
}
const sheet=ref<'report'|'review'>()
const summary=computed(()=>localized(props.study))
const check=computed(()=>props.study.study_results?.implementation_review)
const report=computed(()=>check.value?props.study.study_results?.review:props.study.conclusion)
const reason=computed(()=>props.study.hub?.status==='closed'?props.study.hub.reason:'')
const latest=computed(()=>props.study.hub?.decisions.at(-1))
const path=computed(()=>props.study.hub?.decisions.filter(d=>d.choice).slice(-4)??[])
</script>

<template>
 <AgentStory v-if="narrative" :key="study.id" :id="study.id" @report="readArticle" @visit="(section,key)=>$emit('visit',section,key)"/>
 <article v-else class="digest">
  <div class="lead">
   <h2>{{brief.headline}}</h2>
   <button type="button" class="text-link" @click="sheet='report'"><ReadOutlined/>{{t('阅读报告','Read report','Lire le rapport')}}</button>
  </div>
  <button v-if="brief.focus" type="button" class="design" :title="trialTitle(brief.focus)" @click="$emit('visit','evidence',brief.focus.id)">
   <span class="design-label"><ExperimentOutlined/>{{brief.focus.id}} · {{roleText(brief.focus.role)||t('方案','Trial','Essai')}}</span>
   <MathLabel class="title-text" :text="trialTitle(brief.focus)"/>
   <ArrowRightOutlined/>
  </button>
  <div class="spread" :class="{illustrated:brief.folds.length}">
   <dl>
    <div v-if="brief.guard">
     <dt><SlidersOutlined/>{{t('保护指标','Guard metric','Garde-fou')}}</dt>
     <dd>{{brief.guard}}</dd>
    </div>
    <div v-if="brief.insight">
     <dt><SwapOutlined/>{{brief.insightLabel}}</dt>
     <dd>{{brief.insight}}</dd>
    </div>
    <div>
     <dt><ScanOutlined/>{{t('证据边界','Scope','Portée')}}</dt>
     <dd>{{brief.scope}}</dd>
    </div>
   </dl>
   <BriefPlot :folds="brief.folds" :target="brief.target" :unit="brief.unit"/>
  </div>
  <section v-if="path.length>1" class="pathway">
   <h3>{{t('近期决策','Recent decisions','Décisions récentes')}}</h3>
   <ol>
    <li v-for="d in path" :key="d.id">
     <button type="button" @click="$emit('visit','hub',d.id)">
      <span><b>{{d.id}}</b> {{chosenStep(d)}}</span>
      <small>{{d.trial}} · {{verdictText(d)}}</small>
     </button>
    </li>
   </ol>
  </section>
  <footer>
   <button v-if="brief.decision" type="button" @click="$emit('visit','hub',brief.decision.id)">
    <FileSearchOutlined/>{{t('核对证据','Inspect evidence','Voir les preuves')}} {{brief.decision.id}}<ArrowRightOutlined/>
   </button>
   <button v-if="check" type="button" @click="sheet='review'">
    {{check.verdict==='discrepancy'?t('执行说明已更正','Report corrected','Description corrigée'):check.verdict==='uncertain'?t('执行细节待确认','Execution uncertain','Exécution à vérifier'):t('查看执行复核','Implementation review','Vérification du code')}}
    <ArrowRightOutlined/>
   </button>
   <button v-if="latest?.choice==='close'&&latest.id!==brief.decision?.id" type="button" class="decision" @click="$emit('visit','hub',latest.id)">
    {{t('收束决策','Closing decision','Décision finale')}} {{latest.id}}<ArrowRightOutlined/>
   </button>
   <button v-else type="button" class="decision" @click="$emit('visit','hub')">
    Evidence Hub<ArrowRightOutlined/>
   </button>
  </footer>
 </article>
 <Drawer :open="!!sheet" @close="sheet=undefined" :width="730" :title="sheet==='review'?t('执行复核','Implementation review','Vérification de l’exécution'):t('项目报告','Study report','Rapport de recherche')">
  <article class="reading" v-if="sheet">
   <h2>{{projectTitle(study)}}</h2>
   <ImplementationReview v-if="sheet==='review'&&check" :review="check" :candidate="study.study_results?.selected"/>
   <template v-else>
    <Article class="objective" :content="study.goal"/>
    <section v-if="publication">
     <h3><MathLabel :text="publication.title[ui.primary]"/></h3>
     <StoryText :story="publication" @cite="$emit('visit','hub',$event)"/>
    </section>
    <section v-if="summary">
     <h3>{{check?t('复核后摘要','Revised summary','Synthèse révisée'):t('原始摘要','Original summary','Synthèse initiale')}}</h3>
     <Article :content="briefText(summary)"/>
    </section>
    <section v-if="brief.focus">
     <h3>{{brief.focus.id}} · {{roleText(brief.focus.role)}} {{t('方案设计','Design','Protocole')}}</h3>
     <MathLabel :text="trialTitle(brief.focus)"/>
     <Article v-if="brief.focus.formula" class="equation" :content="brief.focus.formula" formula/>
     <p v-if="check" class="note">{{t('以上是设计记录，执行细节以代码复核为准。','The design is shown above. See the code review for what ran.','Voir la vérification du code pour distinguer le protocole de son exécution.')}}</p>
    </section>
    <ImplementationReview v-if="check" compact :review="check" :candidate="study.study_results?.selected"/>
    <section v-if="reason">
     <h3>{{t('收束依据 · Agent 原文','Closing rationale · Agent notes','Motif de clôture · Notes de l’agent')}}</h3>
     <Article :content="reason"/>
    </section>
    <section v-if="report&&report!==summary&&report!==reason">
     <h3>{{check?t('复核后报告','Revised report','Rapport révisé'):t('研究原文','Original report','Rapport initial')}}</h3>
     <Article :content="report"/>
    </section>
   </template>
  </article>
 </Drawer>
</template>

<style scoped>
.digest{display:flex;flex-direction:column;min-height:100%;color:var(--text);padding:clamp(16px,2.4vh,30px) var(--gutter) 0;container-type:inline-size;font-variant-numeric:tabular-nums}
.lead,.digest button,footer,dt{display:flex;align-items:center}
.lead{gap:16px;justify-content:space-between}
.lead h2{display:block;font-size:clamp(17px,2.25cqi,21px);letter-spacing:.005em;color:var(--ink);line-height:1.55;font-weight:650;text-wrap:pretty;overflow-wrap:anywhere}
.digest button{gap:7px;line-height:1.6;font-size:13px}
.lead button{flex:none}
.digest button.design{width:100%;text-align:left;gap:12px;margin-top:clamp(10px,1.6vh,17px);font-size:14px;line-height:1.65;overflow-wrap:anywhere}
.design-label{flex:none;display:inline-flex;align-items:center;gap:6px;color:var(--tint);background:var(--soft);font-size:13px;line-height:1.6;font-weight:550;border-radius:5px;padding:3px 9px}
.design .title-text{color:var(--text);font-weight:500;min-width:0;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.design>.anticon{color:var(--muted);font-size:12px;flex:none}
.design:hover .title-text,.design:hover>.anticon{color:var(--accent)}
.spread{flex:auto;display:grid;min-width:0;align-items:center;padding:clamp(14px,2.15vh,23px) 0}
.spread.illustrated{grid-template-columns:minmax(0,1fr) clamp(222px,33%,342px);gap:clamp(18px,3cqi,36px)}
.brief-plot{border-left:1px solid var(--line);padding:2px 0 2px clamp(17px,3cqi,34px)}
dl{display:grid;gap:clamp(11px,1.75vh,19px);font-size:clamp(14px,1.7cqi,15px);line-height:1.75}
dl>div{display:grid;grid-template-columns:6.6em minmax(0,1fr);gap:10px;align-items:baseline}
dt{font-size:13px;gap:8px;color:var(--muted);font-weight:500}
dt .anticon{font-size:15px;color:var(--accent)}
dl>div:nth-child(2) dt .anticon{color:#087970}
dl>div:nth-child(3) dt .anticon{color:#6553b6}
dd{overflow-wrap:anywhere;text-wrap:pretty}
footer{flex-wrap:wrap;gap:8px 22px;border-top:1px solid var(--line);padding:clamp(10px,1.55vh,18px) 0}
footer button{color:var(--muted)}
footer button:hover,footer .decision{color:var(--tint)}
footer .decision{margin-left:auto}
footer .anticon:last-child{font-size:11px}
.pathway{display:none}
@container journal (min-height:425px) and (min-width:735px){
 .digest .spread{flex-grow:1;padding-block:22px}
 .spread dl{font-size:16px;gap:20px}
 .spread dt{font-size:14px}
 .pathway{display:block;border-top:1px solid var(--line);padding:17px 0 20px}
 .pathway h3{font-size:14px;margin-bottom:12px}
 .pathway ol{list-style:none;padding:0;margin:0;display:flex;gap:16px}
 .pathway li{position:relative;flex:1;min-width:0}
 .pathway li+li:before{content:"";position:absolute;width:1px;left:-14px;top:4px;bottom:4px;background:var(--line)}
 .pathway li button{display:grid;gap:4px;justify-items:start;max-width:100%;text-align:left;font-size:14px;color:var(--ink);overflow-wrap:anywhere}
 .pathway button:hover{color:var(--tint)}
 .pathway b{color:var(--tint);font:600 13px Consolas,monospace;margin-right:5px}
 .pathway small{font-size:13px;color:var(--muted)}
}
.reading{font-size:15px;color:var(--text);line-height:1.85;padding:0 6px 26px;overflow-wrap:anywhere}
.reading h2{font-size:22px;line-height:1.55;margin-bottom:12px}
.objective{color:var(--muted)}
.reading h3{font-size:16px;margin-bottom:10px}
.reading section{padding:20px 0;border-top:1px solid var(--line)}
.reading .objective{padding-bottom:18px}
.reading .equation{margin:12px 0;padding:10px 15px;background:var(--canvas);border-radius:8px}
.reading :deep(.kb-article p){line-height:1.9}
html[data-dual=true] dt{align-items:baseline}
html[data-dual=true] dl>div{grid-template-columns:9.6em minmax(0,1fr)}
@container(max-width:690px){
 .spread.illustrated{grid-template-columns:minmax(0,1fr) 204px;gap:14px}
 dl>div{grid-template-columns:6.5em minmax(0,1fr);gap:6px}
 .brief-plot{padding-left:12px}
}
@container(max-width:550px){
 .spread.illustrated{grid-template-columns:minmax(0,1fr)}
 .brief-plot{border:0;padding:0}
}
@media(max-height:820px){
 .digest{padding-top:12px}
 .digest button.design{margin-top:8px;font-size:13px}
 dt{gap:6px;font-size:12.5px}
 .spread{padding:8px 0}
 dl{gap:7px;line-height:1.55}
 footer{padding:9px 0}
}
</style>
