<script setup lang="ts">
import {t} from "../i18n"
import Article from '../components/Article.vue'
import UnitLinks from '../components/UnitLinks.vue'
import {computed} from 'vue'
import {Button,Drawer,Tag} from 'ant-design-vue'
import {ArrowRightOutlined,CheckCircleFilled,MinusCircleFilled} from '@ant-design/icons-vue'
import type {Run,Experiment} from '../api'
import {dirStates,levels,judgment,methodLabel} from '../format'
import {roles,verdict,type GraphNode} from './graph'
const props=defineProps<{n:GraphNode,run:Run}>()
defineEmits<{close:[],inspect:[exp:Experiment],hypothesis:[id:string],knowledge:[id:string]}>()
const a=computed(()=>props.n.exp?.audit)
const e=computed(()=>props.n.exp)
const card=computed(()=>props.run.card)
const diagnostics=computed(()=>props.run.experiments.filter(x=>x.kind==='hypothesis'&&x.audit))
const tools:Record<string,string>={get read_units(){return t('阅读单元与边界','Read units and limits','Lire sources et limites')},get search_units(){return t('检索研究单元','Find units','Rechercher des unités')},get read_method(){return t('查阅数学方法','Read method','Lire la méthode')},get execute_trial(){return t('执行实验','Run experiment','Lancer l’expérience')},get inspect_audit(){return t('读取审计结果','Read audit','Lire l’audit')}}
const calls=computed(()=>{
 const {n,run}=props
 const index=run.hypotheses.findIndex(h=>h.id===n.h?.id)
 const round=n.kind==='revision'||n.kind==='hypothesis'||n.kind==='route'?Math.max(index,1):n.exp?.protocol.round_id
 const role=n.kind==='experiment'?'execute':n.kind==='trial'?'intervene':index>0?'revise':'explore'
 if(!['hypothesis','revision','route','trial','experiment'].includes(n.kind))return []
 return run.interactions?.filter(i=>i.round===round&&i.role===role).flatMap(i=>i.tools) || []
})
const controls:Record<string,string>={get random_projection(){return t('等秩随机投影','Rank-matched random projection','Projection aléatoire de même rang')},get random_channels(){return t('等宽随机通道','Width-matched random channels','Canaux aléatoires de même largeur')},get label_permutation(){return t('置换拟合标签','Shuffle fitting labels','Permuter les étiquettes d’ajustement')}}
const descriptions:Record<GraphNode['kind'],string>={
 get task(){return t('确认研究对象、数据来源和允许改动的模型位置。','Identify the study subject, data sources and where the model can be changed.','Identifiez le sujet, les sources et les sites modifiables du modèle.')},
 get pilot(){return t('只在训练样本上核对方法前提。先导检查不计入假设证据。','Check prerequisites on training samples. Pilot checks do not count as hypothesis evidence.','Vérifiez les prérequis sur l’entraînement. Le pilote est exclu des preuves.')},
 get hypothesis(){return t('把问题转化为可检验的命题，先写明预期结果和适用边界。','State a testable claim, expected result and scope before running the experiment.','Précisez l’hypothèse, le résultat attendu et la portée avant le test.')},
 get route(){return t('从研究单元追溯到数学方法，核对每种方法承担的角色和适用前提。','Trace mathematical methods to their sources. Check each role and its prerequisites.','Reliez les méthodes aux unités sources et vérifiez chaque rôle et prérequis.')},
 get experiment(){return t('在同一批诊断样本上施加各项操作。这里的结果用于选择下一步。','Apply each operation to the same diagnostic samples. These results guide the next step.','Comparez les opérations sur les mêmes exemples de diagnostic pour choisir la suite.')},
 get audit(){return t('根据原始预测和预先登记的判据复算，分别判断有效性、方向与层级。','Recompute from raw predictions under the registered criteria. Assess validity, direction and level separately.','Recalculez depuis les prédictions selon les critères inscrits. Distinguez validité, sens et niveau.')},
 get revision(){return t('这一轮变更来自前一轮的记录。下方列出新假设及选择依据。','The new hypothesis and rationale below follow from the previous round.','L’hypothèse et sa justification découlent du tour précédent.')},
 get hub(){return t('汇总诊断证据，决定是否继续检验、修订假设或进入留出验证。','Review diagnostics to decide whether to continue, revise or test on the holdout.','Examinez le diagnostic avant de poursuivre, réviser ou valider sur réserve.')},
 get direction(){return t('固定操作位置、方法与维度，登记待验证的方向。','Register the intervention site, method and dimension before validation.','Inscrivez le site, la méthode et la dimension avant validation.')},
 get trial(){return t('只在独立目标集上执行已登记的操作，不再据此挑选方案。','Apply the registered operation to the independent target set. Never use it for selection.','Appliquez l’opération inscrite à la réserve sans l’utiliser pour la sélection.')},
 get review(){return t('在留出集上重做配对比较，核对所有对照和操作约束。','Repeat paired comparisons on the holdout. Check every control and constraint.','Répétez les comparaisons appariées sur réserve. Vérifiez contrôles et contraintes.')},
 get result(){return t('只有有效、支持且达到干预验证层级的方向才纳入集合 I。','Set I includes only valid, supported directions at the intervention level.','Seules les pistes valides et confirmées au niveau d’intervention appartiennent à I.')}
}
</script>

<template>
 <Drawer :open="true" :title="n.label+' · '+n.title" :width="490" @close="$emit('close')">
  <div class="ev-info">
   <p class="ev-help">{{descriptions[n.kind]}}</p>
   <UnitLinks v-if="n.kind==='route'&&n.h" :run="run" :h="n.h" @knowledge="$emit('knowledge',$event)"/>
   <UnitLinks v-if="n.kind==='experiment'&&n.exp" :run="run" :exp="n.exp" @knowledge="$emit('knowledge',$event)"/>
   <template v-if="n.kind==='task'">
    <h4>{{t('研究问题','Question','Question')}}</h4><Article :content="run.question"/>
    <dl v-if="card">
     <dt>{{t('模型','Model','Modèle')}}</dt><dd>{{card.model}}</dd>
     <dt>{{t('数据','Data','Données')}}</dt><dd>{{card.provenance}}</dd>
     <dt>{{t('研究位置','Site','Site')}}</dt><dd>{{card.site}} · {{card.n_features}} {{t('维','dimensions','dimensions')}}</dd>
     <dt>{{t('估计目标','Estimand','Quantité cible')}}</dt><dd>{{card.estimand}}</dd>
     <dt>{{t('操作范围','Scope','Portée')}}</dt><dd>{{card.allowed}}</dd>
    </dl>
   </template>
   <template v-if="n.h && ['hypothesis','revision'].includes(n.kind)">
    <h4>{{n.h.id}} · {{t('研究假设','Hypothesis','Hypothèse')}}</h4><Article :content="n.h.claim"/>
    <dl>
     <dt>{{t('提出方式','Origin','Origine')}}</dt><dd>{{n.h.origin==='model'?run.model:n.h.origin==='local'?t('本地策略','Local policy','Stratégie locale'):t('研究记录','Study record','Dossier')}}</dd>
     <dt>{{t('选择依据','Rationale','Justification')}}</dt><dd><Article :content="n.h.reason"/></dd>
     <dt>{{t('可检验预测','Prediction','Prédiction')}}</dt><dd><Article :content="n.h.prediction"/></dd>
     <dt>{{t('适用边界','Limits','Limites')}}</dt><dd><Article :content="n.h.limit"/></dd>
    </dl>
    <template v-if="n.h.outcome"><h4>{{t('实际结果','Observed result','Résultat observé')}}</h4><Article :content="n.h.outcome"/></template>
    <details v-if="n.h.draft">
     <summary>{{t('查看模型原始提议','Original proposal','Proposition initiale')}}</summary>
     <Article :content="n.h.draft.claim"/><Article :content="n.h.draft.prediction"/>
     <Article class="quote" :content="n.h.draft.limit"/>
    </details>
   </template>
   <template v-if="n.route">
    <h4>{{t('方法组合','Methods','Méthodes')}}</h4>
    <dl>
     <template v-for="(role,key) in roles" :key="key">
      <dt>{{role}}</dt>
       <dd><button v-if="n.route[key]" @click="$emit('knowledge',n.route[key]!)">{{n.route.candidates.find(c=>c.id===n.route![key])?.title||n.route[key]}} <ArrowRightOutlined/></button><span v-else>{{t('未匹配','Unmatched','Sans lien')}}</span></dd>
     </template>
     <dt>{{t('对照','Controls','Contrôles')}}</dt><dd>{{n.route.controls.map(c=>controls[c]||c).join(t('、',', ',', '))||t('尚未设置','None','Aucun')}}</dd>
    </dl>
    <h4>{{t('来源与前提','Sources and prerequisites','Sources et prérequis')}}</h4>
    <details v-for="m in n.route.candidates" :key="m.id">
     <summary>{{m.title}}<Tag :color="m.eligible?'cyan':'geekblue'">{{m.eligible?t('可用','Eligible','Admissible'):t('前提未满足','Prerequisites unmet','Prérequis non satisfaits')}}</Tag></summary>
     <template v-if="m.source">
      <button @click="$emit('knowledge',m.source.unit_id)">{{t('研究单元','Unit','Unité')}} {{m.source.unit_id}} <ArrowRightOutlined/></button>
      <Article class="quote" :content="m.source.evidence"/>
     </template>
     <p v-for="c in m.conditions" :key="c.title">{{c.value===1?'✓':c.value===0?'×':'?'}}　{{c.title}}</p>
    </details>
   </template>
   <template v-if="n.kind==='hub'">
    <h4>{{t('诊断证据','Diagnostic evidence','Diagnostic')}}</h4>
    <button v-for="item in diagnostics" :key="item.id" class="ev-jump" @click="$emit('inspect',item)">
      <span>{{item.id}} · {{methodLabel(run,item)}}<small>{{item.hypothesis_id}}　{{verdict(item.audit!)}}</small></span>
      <span>{{judgment(item.audit)}} <ArrowRightOutlined/></span>
    </button>
    <p v-if="!diagnostics.length">{{t('尚无已审计的假设实验。','No hypothesis test has been audited.','Aucun test audité.')}}</p>
    <template v-if="card?.selection"><h4>{{t('选择规则','Selection rule','Règle de sélection')}}</h4><Article :content="String(card.selection)"/></template>
    <h4>{{t('当前决定','Decision','Décision')}}</h4>
    <template v-if="n.direction"><p>{{n.direction.source}} {{t('支持','supports','soutient')}} {{n.direction.hypothesis_id}} · {{t('据此登记','Registered','Inscrit')}} {{n.direction.id}}</p><Article :content="n.direction.operation"/></template>
    <Article v-else :content="run.conclusion||run.summary"/>
   </template>
   <template v-if="n.kind==='direction' && n.direction">
    <h4>{{n.direction.id}} · {{dirStates[n.direction.status]}}</h4>
    <Article :content="n.direction.operation"/>
    <dl><dt>{{t('依据','Basis','Fondement')}}</dt><dd>{{n.direction.hypothesis_id}} → {{n.direction.source}}</dd>
     <dt>{{t('留出试验','Holdout test','Test indépendant')}}</dt><dd>{{n.direction.protocol||t('等待登记','Pending','En attente')}}</dd>
     <dt>{{t('预期结果','Prediction','Prédiction')}}</dt><dd><Article :content="n.h?.prediction"/></dd>
    </dl>
   </template>
   <template v-if="e&&e.kind!=='prerequisite'">
    <h4>{{e.id}} · {{e.kind==='hypothesis'?t('诊断集','Diagnostic','Diagnostic'):t('留出集','Holdout','Réserve')}} · {{methodLabel(run,e)}}</h4>
    <dl>
     <dt>{{t('配对样本','Paired samples','Exemples appariés')}}</dt><dd>{{e.protocol.sample_size}} {{t('例','samples','exemples')}}</dd>
     <dt>{{t('保留维度','Retained dimensions','Dimensions retenues')}}</dt><dd>{{e.protocol.rank}} / {{e.protocol.width}}</dd>
     <template v-if="a">
      <dt>{{t('证据','Evidence','Preuves')}}</dt><dd>{{verdict(a)}} · {{judgment(a)}}{{a.level?' · '+levels[a.level]:''}}</dd>
     </template>
    </dl>
    <Article v-if="a" :content="a.summary"/>
    <p v-else>{{e.result?t('等待独立复算','Awaiting independent audit','Audit en attente'):t('协议已登记，等待执行。','Registered and awaiting execution.','Protocole inscrit. Exécution en attente.')}}</p>
   </template>
   <template v-if="a?.checks.length||e?.result?.checks?.length">
    <h4>{{e?.kind==='prerequisite'?t('先导检查','Pilot check','Pilote'):t('审计检查','Audit checks','Contrôles')}}</h4>
    <div class="ev-check" v-for="c in a?.checks||e?.result?.checks" :key="c.name">
     <CheckCircleFilled v-if="c.passed" style="color:#0b9483"/><MinusCircleFilled v-else style="color:#d99b46"/>
     <span>{{c.name}}<small>{{c.detail}}</small></span>
    </div>
   </template>
   <template v-if="calls.length">
    <h4>{{t('模型工具调用','Tool calls','Appels d’outils')}} · {{calls.length}}</h4>
    <details v-for="(c,i) in calls" :key="i">
     <summary>{{ tools[c.name] || c.name }}　{{c.args.method_id||c.args.query||''}}</summary>
     <pre>{{ JSON.stringify({[t('参数','Arguments','Arguments')]:c.args,[t('结果','Result','Résultat')]:c.result},null,2) }}</pre>
    </details>
   </template>
  </div>
  <template v-if="n.h||e" #footer>
   <div style="display:flex;justify-content:flex-end;gap:10px">
    <Button v-if="n.h" @click="$emit('hypothesis',n.h.id)">{{t('查看假设','Open hypothesis','Voir l’hypothèse')}} {{n.h.id}}</Button>
    <Button v-if="e" type="primary" @click="$emit('inspect',e)">{{e.kind==='prerequisite'?t('查看先导记录','Open pilot','Voir le pilote'):t('查看实验与审计','Open experiment and audit','Voir expérience et audit')}} <ArrowRightOutlined/></Button>
   </div>
  </template>
 </Drawer>
</template>

<style scoped>
.ev-info{font-size:14px;color:#203753}
.ev-info .ev-help{background:#f0f5ff;padding:13px 16px;border-radius:10px;color:#395891}
.ev-info h4{font-size:15px;margin:22px 0 8px;font-weight:600;color:#182b49}
.ev-info p{line-height:1.8;margin:6px 0;overflow-wrap:anywhere}
.ev-info dl{display:grid;grid-template-columns:76px 1fr;gap:12px 10px;margin:18px 0}
.ev-info dt{color:#6b7e95}
.ev-info dd{margin:0;line-height:1.65;overflow-wrap:anywhere}
.ev-info button{color:#355de3;line-height:1.6}
.ev-info summary{padding:3px 0}
.ev-info summary .ant-tag{float:right}
.ev-info .quote{margin:12px 0;color:#718096;font-size:13px}
.ev-info .ev-jump,.ev-check{display:flex;gap:10px;padding:10px 0;align-items:baseline;width:100%;border-bottom:1px solid #e5edf7}
.ev-info .ev-jump{align-items:center;justify-content:space-between}
.ev-info .ev-jump:hover{background:#f6f9ff}
.ev-info small{display:block;font-size:13px;color:#657c93;line-height:1.65;margin-top:5px}
</style>
