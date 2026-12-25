<script setup lang="ts">
import {computed} from 'vue'
import {Button,Spin} from 'ant-design-vue'
import {ApartmentOutlined,ArrowRightOutlined,BookOutlined,ClockCircleOutlined,DotChartOutlined,ExperimentOutlined,FlagOutlined,NodeIndexOutlined,RightOutlined,PictureOutlined} from '@ant-design/icons-vue'
import type {Run} from '../api'
import type {Gallery} from '../gallery/model'
import GalleryPreview from '../gallery/GalleryPreview.vue'
import CalibrationScores from './CalibrationScores.vue'
import Article from '../components/Article.vue'
import {isLive} from '../format'
import {t,locale} from '../i18n'
import {localized} from '../projects/catalog'
import {decimal,measure,scoreName,signed,tone,verdict,type Trial,type LabCard} from './model'
import {hasScores,visualTrial} from './views'
import {formalLinks,inquiryFor,linksFor,signalFacts,sourceOf,hasWorkspace} from './inquiry'
import ProbeTransfer from './ProbeTransfer.vue'
import EvidencePair from './EvidencePair.vue'
import {localizationOf,sourceGroups} from './research'

const props=defineProps<{run:Run,steps:{label:string}[],current:number}>()
const gallery=defineModel<Gallery>('gallery')
const emit=defineEmits<{visit:[view:string,id?:string,mode?:string],details:[],knowledge:[id:string]}>()
const lab=computed(()=>props.run.lab)
const live=computed(()=>isLive(props.run.status))
const card=computed(()=>props.run.card as LabCard|null)
const trials=computed(()=>lab.value?.trials??[])
const all=computed(()=>[...trials.value,...(lab.value?.target?[lab.value.target]:[])])
const model=computed(()=>lab.value?.takeover)
const shown=computed(()=>visualTrial(props.run))
const scores=computed(()=>shown.value?.audit?.scores)
const holdoutChange=computed(()=>{
 const a=lab.value?.target?.audit,s=a?.scores
 if(!s||!s.baseline||!Number.isFinite(s.candidate)||!a?.comparisons?.length||lab.value?.kind==='taskbench')return ''
 const delta=100*(s.candidate/s.baseline-1)
 return (delta>0?'+':'')+delta.toFixed(2)+'%'
})
const summary=computed(()=>lab.value?.review_note?
 localized({summary:lab.value.review_note}):
 localized(props.run)||t('等待研究更新','Awaiting the next update','En attente de résultats'))
const showHistory=computed(()=>!!lab.value?.review_note)
const unitCount=computed(()=>new Set(trials.value.flatMap(s=>[
 ...linksFor(props.run,s),...(s.inquiry?.history??[]).flatMap(h=>h.contributions??[])
]).map(u=>u.unit_id)).size)
const sources=computed(()=>shown.value?formalLinks(props.run,shown.value):[])
const origin=computed(()=>sourceOf(props.run,shown.value))
const taskUnits=computed(()=>sourceGroups(origin.value?.task_study?.sources))
const gain=computed(()=>shown.value?.audit?.goal_progress)
const studyProbe=computed(()=>origin.value?.inquiry)
const showProbe=computed(()=>!!studyProbe.value&&hasWorkspace(origin.value))
const headline=computed(()=>{
 const a=lab.value?.target?.audit
 if(!live.value&&a)return t('独立留出','Holdout','Validation')+' · '+verdict(a)
 return summary.value?.split('\n')[0]||props.run.stage
})
const signals=computed(()=>signalFacts(model.value))
const inquiry=computed(()=>shown.value&&sourceOf(props.run,shown.value)?.inquiry?inquiryFor(props.run,shown.value):null)
const holdout=computed(()=>lab.value?.target?.audit?
 verdict(lab.value.target.audit):lab.value?.target?lab.value.target.state:
 props.run.budget?.holdout_used?t('已启用','Used','Utilisé'):t('未启用','Unused','Inutilisé'))
const arms=computed(()=>(['candidate','baseline','control','reference'] as const).filter(key=>Number.isFinite(scores.value?.[key])))
const maxScore=computed(()=>Math.max(...arms.value.map(key=>scores.value![key]))||1)
const baseline=(s:Trial)=>s.audit?.comparisons?.find(c=>c.against==='baseline')
const status=(s:Trial)=>s.audit?verdict(s.audit):s.state
const splitLabels=computed<Record<string,string>>(()=>({
 fit:t('拟合','Fit','Entraînement'),pilot:t('先导','Pilot','Essai'),diagnosis:t('诊断','Diagnostic','Diagnostic'),target:t('留出','Holdout','Réserve')
}))
</script>
<template>
 <article class="home">
  <section class="panel headline57">
   <div class="hero-copy">
    <div class="eyebrow">
     <Spin v-if="live" size="small"/><img v-else class="section-mark" src="/icons/icon_evidence_audit.png" alt="">
     {{showHistory?t('事后复核','Post-study review','Réexamen'):live?t('当前进度','Current progress','Progression'):t('研究结论','Conclusion','Conclusion')}}
     <span v-if="showHistory">{{t('保留原始自动判定供复查','Original verdicts retained for review','Verdicts initiaux conservés')}}</span>
    </div>
    <div v-if="!showHistory" aria-live="polite" class="summary"><Article :content="headline"/>
     <p v-if="!live&&lab?.target?.audit" class="audit-title">{{lab.target.from}} → {{lab.target.id}} · {{lab.target.plan.title}}</p>
     <p v-if="run.presentation?.scope&&lab?.kind!=='pretrained'" class="effect-note">{{run.presentation.scope}}　{{run.presentation.note}}</p>
     <p v-if="lab?.kind==='pretrained'&&shown&&!lab.target" class="effect-note">{{shown.plan.title}} · {{t('仅诊断，尚未使用独立留出','Diagnosis only. Holdout unused.','Diagnostic uniquement. Validation non utilisée.')}}</p>
     <Article v-if="run.presentation?.caveat" class="effect-note" :content="run.presentation.caveat"/>
     <p v-if="gain&&gain.estimate!=null" class="effect-note">
      {{shown?.id}} · {{measure(gain.metric)}} · {{t('相对最强对照的点估计','Point estimate vs strongest comparator','Estimation face au meilleur témoin')}}
      <strong>{{signed(gain.estimate)}} {{gain.unit}}</strong>
      {{t('目标','Target','Objectif')}} {{decimal(gain.target)}} {{gain.unit}}
     </p>
     <p v-if="!live&&holdoutChange" class="effect-note">{{t('留出损失相对基线','Holdout loss vs baseline','Perte sur validation par rapport à la référence')}} <strong>{{holdoutChange}}</strong>　{{t('数值越低越好，判定以全部校正区间为准。','Lower is better. All adjusted intervals determine the verdict.','Une baisse est favorable. La décision utilise tous les intervalles ajustés.')}}</p>
     <details v-if="summary&&headline!==summary"><summary>{{t('查看判定说明','Read decision','Lire la décision')}}</summary><Article :content="summary"/></details>
    </div>
    <section v-else class="review"><Article :content="summary"/>
     <details v-if="lab?.review_note&&summary!==lab.review_note"><summary>{{t('复核原文','Review in its original language','Texte original')}}</summary><Article :content="lab.review_note"/></details>
    </section>
    <EvidencePair v-if="run.research" :effect="run.research.effect" :mechanism="run.research.mechanism"/>
    <div class="actions">
     <Button v-if="lab?.kind==='pretrained'" type="primary" @click="emit('visit','gallery','')"><PictureOutlined/>{{t('查看样本展厅','Sample gallery','Galerie')}}</Button>
     <Button :type="lab?.kind==='pretrained'?'default':'primary'" @click="emit('visit','hub','')"><ApartmentOutlined/>{{t('追踪证据链','Trace evidence','Voir les preuves')}}</Button>
     <Button v-if="lab?.observations" @click="emit('visit','visual',shown?.id,'layers')"><DotChartOutlined/>{{t('内部表征与训练','Activations & training','Activations et entraînement')}}</Button>
     <Button v-else @click="emit('visit','visual','')"><DotChartOutlined/>{{t('可视化实验室','Visual lab','Visualisation')}}</Button>
     <Button v-if="localizationOf(run,shown)" @click="emit('visit','visual',shown?.id,'localization')"><NodeIndexOutlined/>{{t('表征替换','Activation patching','Substitution')}}</Button>
     <button v-if="live" class="text-link" @click="emit('visit','trace')">{{t('实时日志','Live log','Journal en direct')}} <ArrowRightOutlined/></button>
    </div>
   </div>
   <div v-if="shown&&scores&&hasScores(shown)" class="hero-score" role="link" tabindex="0" @keydown.enter="emit('visit','evidence',shown.id)" @click="emit('visit','evidence',shown.id)">
    <span class="row">{{shown.id}} · {{shown.id===lab?.target?.id?t('独立留出','Holdout','Validation'):t('诊断结果','Diagnostic result','Diagnostic')}} · {{measure(shown.audit?.metric)}} <template v-if="shown.audit?.higher_is_better!=null">{{shown.audit.higher_is_better?'↑':'↓'}}</template><ArrowRightOutlined/></span>
    <CalibrationScores v-if="shown.audit?.top1" :audit="shown.audit"/>
    <template v-else>
    <div class="number">{{decimal(scores.candidate)}} <small>n = {{shown.audit?.n}}</small></div>
    <div v-for="key in arms" :key="key" class="result" :class="key">
     <span>{{scoreName(key)}}</span><i><b :style="{width:100*scores[key]/maxScore+'%'}"/></i><strong>{{decimal(scores[key])}}</strong>
    </div>
    </template>
   </div>
   <div v-else class="hero-score">
    <span>{{t('研究轮次','Discovery rounds','Tours de recherche')}}</span>
    <div class="number">{{run.round}} <small>/ {{run.rounds}}</small></div>
    <div class="segments"><i v-for="n in run.rounds" :key="n" :class="tone(trials[n-1]?.audit)" :style="{background:n<=run.round?'var(--outcome)':'var(--halo)'}"/></div>
    <p class="ol-help">{{t('暂未产生可复算的逐例评分。','No auditable scores yet.','Aucun score vérifiable pour le moment.')}}</p>
   </div>
  </section>
  <GalleryPreview v-if="run.status==='completed'&&(lab?.kind==='pretrained'||(lab?.kind==='taskbench'&&hasScores(shown)))" :run="run.id" :trial="lab?.kind==='taskbench'?shown?.id:undefined" v-model:gallery="gallery" @open="emit('visit','gallery',gallery?.trial||'')"/>
  <section class="panel home-path" v-if="live&&current>=0">
   <div class="ol-road"><div v-for="(step,i) in steps" :key="i" :class="{current:i===current,done:i<current}"><i/>{{step.label}}</div></div>
   <Article class="latest" :content="localized(run)"/>
  </section>
  <nav v-if="showProbe&&origin&&studyProbe" class="home-tools" :aria-label="t('探索记录','Exploration','Exploration')">
    <button @click="emit('visit','visual',origin.id,'workspace')">
     <img src="/icons/icon_hypothesis.png" alt="">
     <span>{{t('自由探究','Open inquiry','Exploration')}} · {{origin.id}}
      <small>{{studyProbe.hypotheses?.length||0}} {{t('个假设','hypotheses','hypothèses')}} · {{studyProbe.workspace?.length||0}} {{t('次工具调用','tool calls','appels')}}</small>
     </span><ArrowRightOutlined/>
    </button>
    <button v-if="studyProbe.dynamics?.arms" @click="emit('visit','visual',origin.id,'dynamics')">
     <img src="/icons/icon_experiment_design.png" alt="">
     <span>{{t('训练分叉','Training forks','Trajectoires')}}<small>{{studyProbe.dynamics.steps}} {{t('步','steps','pas')}} · n = {{studyProbe.dynamics.rows}}</small></span><ArrowRightOutlined/>
    </button>
    <button @click="emit('visit','design',origin.id)">
     <img src="/icons/icon_bounded_intervention.png" alt="">
     <span>{{t('研究设计','Design','Conception')}}<small class="clip">{{origin.plan.site||origin.plan.title}}</small></span><ArrowRightOutlined/>
    </button>
  </nav>
  <div class="grid">
   <div class="ol-stack">
    <section class="panel ol-body" v-if="signals.length||inquiry">
     <header><h3><DotChartOutlined/>{{t('瓶颈探查','Bottleneck study','Goulot étudié')}} <span v-if="shown">· {{shown.from||shown.id}}</span></h3>
      <button class="text-link" @click="emit('visit','visual',shown?.id,'diagnosis')">{{t('拟合区观测','Fit signals','Observations')}} <ArrowRightOutlined/></button>
     </header>
     <details v-if="signals.length"><summary>{{t('梯度、秩与损失','Gradient, rank and loss','Gradient, rang et perte')}}</summary><div class="fit-observations">
      <span v-for="fact in signals" :key="fact.label">{{fact.label}}<b>{{fact.value}}</b></span>
     </div></details>
     <template v-if="inquiry&&shown">
      <button class="diagnosis" @click="emit('visit','hub',shown.from||shown.id)">
       <span><ApartmentOutlined/> {{t('病因假设','Causal hypothesis','Hypothèse de cause')}} <ArrowRightOutlined/></span>
       <b>{{inquiry.cause}}</b>
      </button>
      <button class="diagnosis" v-if="!studyProbe?.no_probe||studyProbe.history?.length" @click="emit('visit','visual',shown.from||shown.id,'probe')">
       <span><ExperimentOutlined/> {{t('机制预测与拟合区检验','Prediction and fit probe','Prédiction et micro-test')}} <ArrowRightOutlined/></span>
       <b>{{inquiry.measured}} {{inquiry.readout}}</b>
      </button>
      <details v-if="studyProbe"><summary>{{t('核对正式算式','Registered formula','Formule retenue')}}</summary><ProbeTransfer :inquiry="studyProbe" :plan="shown.plan"/></details>
     </template>

    </section>
    <section class="panel ol-body">
     <header><h3><ExperimentOutlined/>{{t('实验进展','Experiment ledger','Expériences')}}</h3>
      <button class="text-link" @click="emit('visit','trace')"><ClockCircleOutlined/> {{t('运行轨迹','Activity','Activité')}} <ArrowRightOutlined/></button>
     </header>
     <div class="counts">
      <span>{{t('方案','Designs','Plans')}} <b>{{trials.length}}</b></span>
      <span>{{t('已评分','Scored','Évalués')}} <b>{{trials.filter(hasScores).length}}</b></span>
      <span>{{inquiry?t('含探查的引用单元','Units incl. probes','Unités et sondages'):t('涉及研究单元','Units cited','Unités citées')}} <b>{{unitCount}}</b></span>
      <span v-if="run.goal==='intervention'">{{t('独立留出','Holdout','Réserve')}} <b>{{holdout}}</b></span>
     </div>
     <div class="ledger-list">
      <button v-for="s in all" :key="s.id" type="button" class="trial-row" :class="tone(s.audit)" @click="emit('visit',s.audit?'evidence':'design',s.id)">
       <b class="trial-id">{{s.id}}</b>
       <span><b>{{s.plan.title}}</b><small v-if="hasScores(s)">{{measure(s.audit?.metric)}} · n = {{s.audit?.n}} <template v-if="baseline(s)"> · {{t('对基线优势','Gain vs. baseline','Gain sur la base')}} {{signed(baseline(s)!.delta)}}</template></small>
        <small v-else-if="s.audit">{{t('未产生正式评分','Unscored','Non évalué')}} · {{s.audit.summary?.split(/[。\n]/)[0]?.slice(0,74)}}</small>
        <small v-else>{{s.plan.site||s.plan.unit_id}}</small>
       </span>
       <span class="ol-verdict">{{status(s)}}</span><RightOutlined/>
      </button>
     </div>
     <p class="ol-help" v-if="!all.length">{{t('登记后会在这里记录方案、运行情况和独立审计结果。','Registered plans, executions and audits appear here.','Les plans enregistrés, les exécutions et les audits apparaîtront ici.')}}</p>
     <p v-else class="legend-note">{{t('正值表示本轮候选优于基线。不同轮次的样本或指标可能不同。','Positive favors the candidate within this round. Samples or metrics may differ between rounds.','Un gain positif favorise le candidat. Les données ou indicateurs peuvent varier entre les tours.')}}</p>
    </section>
    <section class="panel ol-body">
     <header><h3><FlagOutlined/>{{t('研究目标','Objective','Objectif')}}</h3>
      <button class="text-link" @click="emit('details')">{{t('范围与约束','Scope & constraints','Périmètre')}} <ArrowRightOutlined/></button>
     </header>
     <Article :content="run.brief?.objective||run.question"/>
     <details v-if="run.brief"><summary>{{t('成功条件','Success criteria','Critères de réussite')}}</summary><Article :content="run.brief.success"/></details>
     <details v-if="run.conclusion"><summary>{{showHistory?t('原始自动判定','Original verdict','Verdict initial'):t('完整结论','Full conclusion','Conclusion complète')}}</summary><Article :content="run.conclusion"/></details>
    </section>
   </div>
   <div class="ol-stack">
    <section v-if="card||run.torch_project" class="panel ol-body context">
     <header><h3><NodeIndexOutlined/>{{t('数据与模型','Data & model','Données et modèle')}}</h3>
      <button class="text-link" v-if="run.torch_project" @click="emit('visit','project')">{{t('工程接管','Project','Projet')}} <ArrowRightOutlined/></button>
     </header>
     <button class="network" v-if="model" @click="emit('visit','visual',shown?.id,'model')">
      <span><strong>{{model.model}}</strong><small>{{model.parameters.toLocaleString(locale())}} {{t('参数','parameters','paramètres')}} · {{model.optimizer}}</small></span>
      <DotChartOutlined/>
     </button>
     <div v-if="model?.native" class="native">{{t('原生训练','Native training','Entraînement natif')}} · <code>{{model.entry}}</code></div>
     <template v-if="lab?.kind==='taskbench'&&card">
      <div class="data-source">{{run.brief?.title||lab.task_id}}<template v-if="card.device"> · {{card.device.toUpperCase()}}</template><template v-if="card.epochs"> · {{card.epochs}} {{t('轮训练','epochs','époques')}}</template></div>
      <p class="ol-help">{{card.description}}</p>
      <details v-if="card.sources?.length">
       <summary>{{t('数据来源','Data sources','Sources des données')}}</summary>
       <div v-for="item in card.sources" :key="item" class="ol-help"><a v-if="/^https?:\/\//.test(item)" :href="item" rel="noreferrer" target="_blank">{{item}}</a><span v-else>{{item}}</span></div>
      </details>
     </template>
     <p v-if="lab?.kind==='pretrained'&&card?.description" class="ol-help">{{card.description}}</p>
     <template v-if="card?.splits">
      <div class="sample-count">{{card.n_samples?.toLocaleString(locale())}} {{t('样本','samples','exemples')}} <template v-if="card.n_features">· {{card.n_features.toLocaleString(locale())}} {{t('特征','features','variables')}}</template></div>
      <div class="splits"><i v-for="(n,k) in card.splits" :key="k" :class="k" :style="{flex:n}"/></div>
      <div class="key"><span v-for="(n,k) in card.splits" :key="k"><i :class="k"/>{{splitLabels[k]||k}} <b>{{n}}</b></span></div>
     </template>
    </section>
    <section class="panel ol-body" v-if="shown&&sources.length">
     <header><h3><BookOutlined/>{{inquiry?t('正式方案来源','Plan sources','Sources du plan'):t('方法来源','Method origin','Origine')}} · {{shown.id}}</h3>
      <button class="text-link" @click="emit('visit','design',shown.id)">{{t('研究设计','Design','Conception')}} <ArrowRightOutlined/></button>
     </header>
     <template v-if="taskUnits.length">
      <button v-for="u in taskUnits" :key="u.id" class="unit" @click="emit('knowledge',u.id)"><small>{{u.id}}</small>{{u.title}} <ArrowRightOutlined/></button>
     </template>
     <template v-else v-for="u in sources" :key="u.unit_id+'-'+u.method_id">
      <button class="unit" @click="emit('knowledge',u.unit_id)"><small>{{u.unit_id}}</small>{{u.unit_title}} <ArrowRightOutlined/></button>
      <button v-if="u.method_id" class="unit" @click="emit('knowledge',u.method_id)"><small>{{u.method_id}}</small>{{u.method_title}} <ArrowRightOutlined/></button>
     </template>
    </section>
   </div>
  </div>
 </article>
</template>
<style scoped>
.home{overflow-wrap:anywhere}
.headline57{display:grid;grid-template-columns:minmax(0,1.75fr) minmax(300px,1fr);align-items:center;gap:clamp(26px,4vw,76px);padding:clamp(24px,2.15vw,38px);background:white;border-color:var(--line)}
.eyebrow,.actions,.counts,.key,.key span,header,.trial-row,.network,.hero-score .row{display:flex;align-items:center;flex-wrap:wrap;gap:9px}
.eyebrow{font-weight:600;color:var(--tint);font-size:14px}
.eyebrow span:not(.anticon){color:var(--muted);font-size:12px;font-weight:400}
.hero-copy{min-width:0}
.section-mark{width:28px;height:28px;object-fit:contain}
.summary .audit-title{font-size:14px;font-weight:500;color:var(--text);margin-top:6px;line-height:1.65}
.summary details{font-size:13px;font-weight:400}
.home-tools{display:flex;margin-top:18px;align-items:stretch;background:white;border:1px solid var(--line);border-radius:13px;overflow:hidden}
.home-tools button{display:flex;flex:1;align-items:center;min-width:0;gap:14px;padding:18px clamp(12px,1.6vw,24px);font-weight:550}
.home-tools button+button{border-left:1px solid var(--line)}
.home-tools button:hover{background:var(--soft)}
.home-tools button>span{min-width:0}
.home-tools button .anticon{color:var(--muted);margin-left:auto;font-size:13px}
.home-tools small{font-weight:400}
.home-tools img{width:38px;height:38px;object-fit:contain}

.summary,.review{margin:10px 0 20px;overflow:auto;max-height:14em}
.summary{font-size:clamp(17px,1.37vw,24px);font-weight:600;line-height:1.58}
.summary :deep(p){color:var(--ink);line-height:1.6}
.review{font-size:clamp(15px,1.06vw,18px)}
.actions{gap:10px 14px}
.pair+.actions{margin-top:18px}
.data-source{color:var(--tint);font-size:13px;font-weight:550}
.hero-score{color:var(--tint);padding-left:clamp(24px,2.5vw,48px);border-left:1px solid var(--halo);min-width:0;font-size:13px}
.hero-score .row{justify-content:space-between}
.effect-note{font-size:13px;line-height:1.7;color:var(--muted);margin:8px 0}.effect-note strong{color:var(--tint);font-variant-numeric:tabular-nums}
.hero-score:hover .row .anticon{transform:translateX(3px)}
.hero-score[role=link]{cursor:pointer}
.hero-score[role=link]:focus-visible{outline:2px solid var(--accent);outline-offset:4px}
.number{font-weight:600;letter-spacing:-.04em;font-size:clamp(34px,3.1vw,54px);margin:4px 0 8px;line-height:1.3}
.number small{display:inline-block;white-space:nowrap;font-size:14px;color:var(--text);font-weight:500;letter-spacing:0}
.result{display:grid;grid-template-columns:minmax(68px,26%) 1fr auto;align-items:center;gap:12px;color:var(--text);line-height:1.4;margin-top:7px}
.result i,.result b{display:block;height:8px;border-radius:3px;overflow:hidden;background:#dee7f4}
.result b{background:#819abe}
.result.candidate b{background:var(--accent)}
.result.control b{background:#a6b9d3}
.result strong{min-width:65px;text-align:right;font-weight:500}
.home-path{padding:var(--pad)}
.home-path .ol-road{margin-top:0}
.latest{max-height:8em;overflow:auto;font-size:13px}
.grid{display:grid;grid-template-columns:minmax(0,1.85fr) minmax(300px,1fr);gap:18px;align-items:start;margin-top:18px}
header{justify-content:space-between;margin-bottom:15px}
header button{display:flex;align-items:center;gap:6px}
.counts{padding:12px 16px;border-radius:8px;background:var(--canvas);color:var(--muted);font-size:13px;gap:7px 22px}
.counts b{margin-left:3px;font-size:15px}
.fit-observations{display:grid;grid-template-columns:repeat(auto-fit,minmax(105px,1fr));gap:10px;background:var(--canvas);padding:12px 16px;border-radius:9px;font-size:13px;color:var(--muted)}
.fit-observations b{display:block;font-size:18px;color:var(--tint);letter-spacing:-.025em}
.diagnosis{width:100%;padding-top:12px;font-size:14px}
.diagnosis span{color:var(--tint);display:flex;align-items:center;gap:6px;font-size:13px}
.diagnosis b{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;line-height:1.65;font-weight:500;overflow:hidden;margin-top:4px}
.diagnosis:hover b{color:var(--accent)}
.ledger-list{max-height:420px;overflow:auto}
.trial-row{flex-wrap:nowrap;gap:14px;padding:17px 0;width:100%}
.trial-row+.trial-row{border-top:1px solid var(--line)}
.trial-row>span:first-of-type{flex:1;min-width:0}
.trial-row b{font-weight:550;line-height:1.65}
.trial-id{flex:none;display:grid;place-items:center;min-width:38px;min-height:38px;border-radius:10px;background:var(--canvas);color:var(--text)}
.trial-row:hover b,.unit:hover{color:var(--accent)}
.trial-row .anticon{font-size:12px;color:var(--muted)}
.trial-row .ol-verdict{max-width:29%}
small,.legend-note{display:block;font-size:12px;color:var(--muted);margin-top:4px}
.legend-note{margin-top:0}
.network{width:100%;text-align:left;justify-content:space-between;background:var(--soft);padding:12px 15px;border-radius:9px}
.network .anticon{color:var(--tint);font-size:24px}
.network strong{font-size:16px;color:var(--tint)}
.network:hover{box-shadow:inset 0 0 0 1px var(--accent)}
.native,.sample-count{font-size:13px;color:var(--text);margin-top:12px}
.segments,.splits{display:flex;gap:3px;overflow:hidden;margin:10px 0;border-radius:4px;height:11px}
.key{display:grid;grid-template-columns:1fr 1fr;gap:6px 16px;font-size:12px;color:var(--muted)}
.key i{width:8px;height:8px;border-radius:2px}
.segments i{flex:1;border-radius:3px}
.fit{background:var(--accent)}.pilot{background:#a9b7d3}i.diagnosis{background:#00a297}.target{background:#dca148}
.unit{width:100%;display:block;line-height:1.6}
.unit+.unit{border-top:1px solid var(--line);margin-top:10px;padding-top:8px}
.unit small{color:var(--tint);margin-bottom:3px}
@media(max-width:1160px){.headline57{gap:20px}.grid{grid-template-columns:minmax(0,1.55fr) minmax(270px,1fr)}.hero-score{padding-left:17px}.trial-row{gap:9px}}
</style>
