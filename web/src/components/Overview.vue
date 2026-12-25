<script setup lang="ts">
import Article from './Article.vue'
import MathLabel from './MathLabel.vue'
import {t} from "../i18n"
import UnitLinks from './UnitLinks.vue'
import {computed} from 'vue'
import {Button,Spin} from 'ant-design-vue'
import {ArrowRightOutlined,RightOutlined,BranchesOutlined,DotChartOutlined,ReadOutlined,ExperimentOutlined,CheckCircleFilled,ClockCircleOutlined} from '@ant-design/icons-vue'
import type {Run,Experiment} from '../api'
import {localized} from '../projects/catalog'
import {objectiveTitle,methodLabel,evidence,judgment,isLive,strategies,phase,dirStates} from '../format'
const props=defineProps<{run:Run}>()
defineEmits<{go:[id:string],hypothesis:[id:string],inspect:[e:Experiment],knowledge:[id:string]}>()
function acc(exp:Experiment,key:string){
 return exp.audit?.metrics.find(m=>m.name===key+'准确率')?.value
}
const rows=computed(()=>evidence(props.run).map(e=>({e,method:methodLabel(props.run,e),value:acc(e,'主方法'),base:acc(e,'基线')})))
const last=computed(()=>{
 const latest=rows.value.at(-1)
 if(latest?.e.kind==='intervention'||props.run.status!=='completed')return latest
 return rows.value.find(r=>r.e.id===props.run.selection?.evidence)??latest
})
const live=computed(()=>isLive(props.run.status))
const stages=computed(()=>phase.map(p=>({...p,visited:props.run.events.some(e=>p.steps.includes(e.stage)),current:live.value&&p.steps.includes(props.run.stage)})))
// Decorative streamlines. The numeric readout and comparison bars below are measured values.
const waves=Array.from({length:15},(_,i)=>'M0 '+(170+i*4)+' C175 '+(160-i*10)+' 210 '+(350-i*12)+' 420 '+(115+i*4.6)+' S625 '+(25+i*10)+' 740 '+(25+i*3.6))
</script>
<template>
 <article class="overview">
  <section class="study-report panel">
   <svg class="ribbons" viewBox="0 0 720 240" preserveAspectRatio="none" aria-hidden="true">
    <defs><linearGradient id="flow" x1="0" y1="0" x2="1" y2="0"><stop stop-color="#4b70fa" stop-opacity="0"/><stop offset=".38" stop-color="#6883fa"/><stop offset=".68" stop-color="#3571ed"/><stop offset="1" stop-color="#04b6b9"/></linearGradient></defs>
    <path v-for="(d,i) in waves" :key="i" :d="d" fill="none" stroke="url(#flow)" stroke-width="2.4" :opacity=".17+Math.sin(i/4)*.11"/>
   </svg>
   <div class="statement">
    <div class="row heading"><Spin v-if="live" size="small"/><CheckCircleFilled v-else-if="run.conclusion"/><ClockCircleOutlined v-else/>{{run.conclusion?t('研究结论','Conclusion','Conclusion'):live?t('正在研究','Running','En cours'):t('最新进度','Progress','Progression')}}<i/>{{run.round?t('第 '+run.round+' 轮','Round '+run.round,'Tour '+run.round):t('准备中','Preparing','Préparation')}}</div>
    <h2 aria-live="polite"><MathLabel :text="localized(run)||t('等待研究更新','Awaiting the next update','En attente de résultats')"/></h2>
    <div class="row">
     <Button type="primary" @click="$emit('go','evidence')"><BranchesOutlined/>{{t('追踪证据链','Trace evidence','Voir les preuves')}}</Button>
     <Button v-if="run.card" @click="$emit('go','visual')"><DotChartOutlined/>{{t('查看模型表征','Explore layers','Explorer les couches')}}</Button>
     <Button v-else @click="$emit('go','trace')">{{t('查看运行轨迹','View activity','Voir l’activité')}}</Button>
    </div>
   </div>
   <div class="headline" v-if="last?.value!=null">
    <span>{{last.e.kind==='intervention'?t('留出集准确率','Holdout accuracy','Exactitude sur la réserve'):t('诊断集准确率','Diagnostic accuracy','Exactitude du diagnostic')}}</span>
    <div>{{last.value.toFixed(2)}}<small>%</small></div>
    <span>{{last.e.id}}　·　{{last.e.protocol.sample_size}} {{t('个样本','samples','exemples')}}</span>
   </div>
  </section>
  <section class="panel ledger" v-if="run.budget">
   <div class="ledger-top">
     <b>{{objectiveTitle(run.objective)}}</b>
     <span>{{t('诊断预算','Round budget','Tours')}} <strong>{{run.budget.used}} / {{run.budget.limit}}</strong></span>
     <span>{{t('已审计','Reviewed','Vérifiés')}} <strong>{{run.budget.completed}}</strong></span>
     <span>{{t('合格方案','Eligible','Admissibles')}} <strong>{{run.budget.eligible}}</strong></span>
     <span>{{t('诊断用时','Search time','Durée')}} <strong>{{run.budget.active_seconds.toFixed(1)}} s</strong>{{run.max_minutes?' / '+run.max_minutes+' min':''}}</span>
     <span v-if="run.goal==='intervention'">{{t('独立留出','Holdout','Réserve')}} <strong>{{+run.budget.holdout_used}} / 1</strong></span>
   </div>
   <div class="trials">
     <button v-for="i in run.budget.limit" :key="i" :disabled="!run.hypotheses[i-1]" :class="[run.hypotheses[i-1]?.status,{choice:run.selection?.hypothesis===run.hypotheses[i-1]?.id&&run.selection}]" :title="run.hypotheses[i-1]?.claim" @click="$emit('hypothesis',run.hypotheses[i-1].id)">{{i}}</button>
   </div>
   <div class="ledger-note"><span v-if="run.selection">{{t('选中','Selected','Choix')}} <b>{{run.selection.hypothesis}} · {{run.selection.rank}} D</b>　</span>{{run.budget.stop||t('点击轮次查看假设。达到上限前，若可用方案已经耗尽则提前结束。','Inspect each round. Search ends when no candidates remain.','Sélectionnez un tour. Fin lorsque les possibilités sont épuisées.')}}</div>
  </section>
  <div class="study-grid">
   <div>
    <section class="panel block data-overview">
     <div class="row"><h3><ExperimentOutlined/>{{t('实验对比','Experiments','Expériences')}}</h3><div class="grow"/><button class="text-link" @click="$emit('go','experiments')">{{t('实验与审计','Audit','Audit')}} <ArrowRightOutlined/></button></div>
     <template v-if="rows.length">
      <div class="row legend"><i/>{{t('主方法准确率','Method accuracy','Exactitude de la méthode')}}<i/>{{t('同维基线准确率','Matched baseline','Référence')}}</div>
      <div class="score-list">
      <button class="score-line" :class="{picked:r.e.id===run.selection?.evidence}" v-for="r of rows" :key="r.e.id" @click="$emit('inspect',r.e)">
       <span><b>{{r.method||r.e.id}}</b><small>{{r.e.id===run.selection?.evidence?t("选中","Selected","Retenu")+" · ":""}}{{r.e.id}} · {{r.e.kind==='intervention'?t('留出集','Holdout','Réserve'):t('诊断集','Diagnostic','Diagnostic')}} · {{r.e.protocol.rank}} / {{r.e.protocol.width}} {{t('维','dimensions','dimensions')}}</small></span>
       <span class="measure">
        <span v-for="(v,i) in [r.value,r.base]" :key="i"><i><em :style="{width:(v||0)+'%'}"/></i>{{v==null?'—':v.toFixed(2)+'%'}}</span>
       </span>
       <span class="verdict" :class="'sign'+r.e.audit?.direction">{{judgment(r.e.audit)}}</span>
       <RightOutlined/>
      </button>
      </div>
     </template>
     <div v-else class="no-measure">{{live?t('等待实验完成。独立审计后，将在这里比较主方法和同维基线。','The candidate and matched baseline will appear after audit.','La comparaison apparaîtra après l’audit.'):t('本次研究暂未产生已审计的主实验。','No audited main experiment yet.','Aucune expérience principale auditée.')}}</div>
    </section>
    <UnitLinks :run="run" compact @knowledge="$emit('knowledge',$event)"/>
    <section class="panel block reading">
     <h3><ReadOutlined/>{{run.commentary?t('模型解读','Interpretation','Interprétation'):t('研究问题','Question','Question')}}</h3>
     <Article :content="run.commentary?.interpretation||run.question"/>
     <details v-if="run.commentary"><summary>{{t('还有哪些可能的解释？','Alternative explanations','Autres explications')}}</summary><Article :content="run.commentary.alternative"/></details>
    </section>
   </div>
   <div>
    <section class="panel block pathway">
     <div class="row"><h3>{{t('研究路径','Study path','Parcours')}}</h3><div class="grow"/><button class="text-link" @click="$emit('go','trace')">{{t('运行轨迹','Activity','Activité')}} <ArrowRightOutlined/></button></div>
     <Article class="original-q" :content="run.question"/>
     <div v-if="live||!run.hypotheses.length" class="live-steps">
      <div v-for="s in stages" :key="s.id" :class="{visited:s.visited}"><img :src="'/agents/agent_'+s.id+'.png'" alt=""/>{{s.name}}<div class="grow"/><Spin v-if="s.current" size="small"/><CheckCircleFilled v-else-if="s.visited"/></div>
     </div>
     <div v-else class="milestones">
      <button v-for="(h,i) in run.hypotheses" :key="h.id" @click="$emit('hypothesis',h.id)">
       <img :src="'/icons/icon_'+(i?'experiment_design':'hypothesis')+'.png'" alt=""/>
       <span><small>{{h.id}} · {{i?t('修订假设','Revised','Révisée'):t('初始假设','Initial','Initiale')}}</small><b>{{h.rank?h.rank+' D · ':''}}{{strategies[h.strategy]}}</b></span>
       <RightOutlined/>
      </button>
      <button v-for="d in run.directions" :key="d.id" @click="$emit('go','evidence')">
       <img src="/icons/icon_bounded_intervention.png" alt=""/><span><small>{{d.id}} · {{t('独立干预','Independent test','Test indépendant')}}</small><b>{{dirStates[d.status]}}</b></span>
       <RightOutlined/>
      </button>
     </div>
    </section>
   </div>
  </div>
 </article>
</template>
<style scoped>
.score-list,.milestones{max-height:clamp(390px,57vh,720px);overflow:auto;scrollbar-width:thin;scrollbar-color:#c9d5e9 transparent}
.score-list .picked{background:var(--soft);border-radius:8px}
.score-list .picked small{color:var(--accent)}
.ledger{margin-top:16px;padding:16px 22px}
.ledger-top,.trials{display:flex;align-items:center;flex-wrap:wrap}
.ledger-top{font-size:13px;color:var(--muted);gap:8px clamp(16px,2.6vw,48px)}
.ledger-top b{font-size:15px;color:var(--ink)}
.ledger strong{color:var(--ink);margin-left:4px;font-weight:600;font-variant-numeric:tabular-nums}
.trials{gap:5px;margin:12px 0 8px}
.trials button{min-width:29px;flex:1;line-height:24px;border-radius:6px;background:#eef2f8;font-size:12px;color:#7486a2;font-weight:550}
.trials button:not(:disabled){background:var(--soft);color:var(--accent)}
.trials button.supported{background:#ddf6ee;color:#02775c}
.trials button.choice{background:#008069;color:white}
.trials button.rejected,.trials button.limited{background:#fff0ee;color:#aa3d35}
.trials button.abstained{background:#fff5df;color:#886124}
.trials button:hover:not(:disabled){box-shadow:inset 0 0 0 1.5px var(--accent)}
.trials button:disabled{cursor:default}
.ledger-note{font-size:13px;line-height:1.65;color:var(--muted)}
.ledger-note b{color:#008069}
.milestones button+button:before{border-left:3px solid var(--halo);border-radius:4px}
</style>
