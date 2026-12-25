<script setup lang="ts">
import {t} from "../i18n"
import { ref,computed,defineAsyncComponent } from 'vue'
import { Segmented, Empty, Tooltip, Button } from 'ant-design-vue'
import { CheckCircleFilled, MinusCircleFilled, DownloadOutlined, ArrowRightOutlined } from '@ant-design/icons-vue'
import type { Experiment } from '../api'
import MathLabel from './MathLabel.vue'
import { judgment, series, metricText, levels } from '../format'
const props=defineProps<{exp:Experiment,runId:string,method?:string,full?:boolean}>()
const ClassDistribution=defineAsyncComponent(()=>import('./ClassDistribution.vue'))
defineEmits<{inspect:[],knowledge:[id:string]}>()
const accuracy=ref('loss')
const audit=computed(()=>props.exp.audit)
const p=computed(()=>props.exp.protocol)
const rows=computed(()=>series(audit.value?.metrics??[],accuracy.value==='acc'))
const roles:Record<string,string>={get specialist(){return t('主方法','Candidate','Candidat')},get baseline(){return t('基线','Baseline','Référence')},get confirmation(){return t('复核','Check','Contrôle')}}
const labels:Record<string,string>={get V(){return t('有效','Valid','Valide')},get X(){return t('无效','Invalid','Non valide')},get U(){return t('未解决','Unresolved','Non résolu')}}
const color:Record<string,string>={'主方法':'#008990','原模型':'#466584','复核':'#85b6bd','基线':'#9fb1c5'}
function armName(key:string){
 const names:Record<string,string>={'主方法':roles.specialist,'基线':roles.baseline,'复核':roles.confirmation,'原模型':t('原模型','Original','Origine')}
 return names[key]??key
}
function fixed(value:number) {return (value>0?'+':'')+value.toFixed(4)}
</script>
<template>
 <div class="evidence">
  <template v-if="audit">
   <div class="audit-split"><div class="metric-box"><div class="row chart-title"><h3>{{ exp.kind==='prerequisite'?t('前提诊断','Prerequisites','Prérequis'):p.split==='target'?t('留出集表现','Holdout results','Résultats en réserve'):t('诊断集表现','Diagnostic results','Résultats du diagnostic') }}</h3>
    <span class="small-note" v-if="p.rank">{{ method }} · {{t('保留','Kept','Dimensions')}} {{ p.rank }} / {{ p.width }} · {{ p.sample_size }} {{t('例','samples','exemples')}}</span>
    <div class="grow"/>
    <Segmented v-if="rows.length" v-model:value="accuracy" :options="[{label:t('交叉熵','Cross-entropy','Entropie croisée'),value:'loss'},{label:t('准确率','Accuracy','Exactitude'),value:'acc'}]"/>
   </div>
   <div v-if="rows.length" class="bars" :aria-label="accuracy==='acc'?t('准确率（越高越好）','Accuracy (higher is better)','Exactitude (à maximiser)'):t('交叉熵（越低越好）','Cross-entropy (lower is better)','Entropie croisée (à minimiser)')">
    <div class="small-note">{{ accuracy==='acc'?t('准确率 · 越高越好','Accuracy · higher is better','Exactitude · à maximiser'):t('交叉熵（nat） · 越低越好','Cross-entropy in nats · lower is better','Entropie croisée en nats · à minimiser') }}</div>
    <div v-for="r in rows" :key="r.label" class="bar-line" :class="{main:r.label==='主方法'}">
     <span>{{ armName(r.label) }}</span>
     <div class="track"><i :style="{width:r.width+'%',backgroundColor:color[r.label]}"/></div>
     <b>{{ r.value }}</b>
    </div>
   </div>
   <div v-else-if="audit.metrics.length" class="row residual"><span v-for="m in audit.metrics" :key="m.name">{{ m.name }} <b>{{ metricText(m) }}</b></span></div>
   </div><div class="audit-text"><div class="row">
    <b>{{ exp.kind==='prerequisite'?t('前提检查','Prerequisites','Prérequis'):t('独立审计','Independent audit','Audit indépendant') }}</b>
    <span v-if="exp.kind!=='prerequisite'" class="label" :class="audit.direction===1?'yes':'neutral'">{{ judgment(audit) }}</span>
    <span v-if="audit.level" class="small-note">{{ audit.level }} · {{ levels[audit.level] }}</span>
    <div class="grow"/>
    <button v-if="!full" class="text-link" @click="$emit('inspect')">{{t('审计详情','View audit','Détails')}} <ArrowRightOutlined/></button>
   </div><p><MathLabel :text="audit.summary"/></p>
    <div class="rule-row" v-if="exp.kind!=='prerequisite'">
     <div>{{t('有效性','Validity','Validité')}}<strong>{{ audit.validity }} · {{ labels[audit.validity] }}</strong></div>
     <div>{{t('方向','Direction','Sens')}}<strong>{{ audit.direction==null?t('未判定','Pending','En attente'):audit.direction>0?'+1':audit.direction }}</strong></div>
     <div>{{t('证据层级','Level','Niveau')}}<strong>{{ audit.level || t('未判定','Pending','En attente') }}</strong></div>
     <div v-if="exp.kind==='hypothesis'">{{t('具备验证条件','Eligible','Admissible')}}<strong>{{ audit.eligible?t('是','Yes','Oui'):t('否','No','Non') }}</strong></div>
    </div>
   </div></div>
   <template v-if="full">
    <ClassDistribution v-if="audit.distribution" :data="audit.distribution"/>
    <div class="section-block" v-if="audit.comparisons?.length">
     <h3>{{t('配对比较','Paired comparisons','Comparaisons appariées')}}</h3>
     <table class="comparison">
      <thead><tr><th>{{t('对比','Contrast','Comparaison')}}</th><th>{{t('差值','Difference','Différence')}}</th><th>{{t('95% 区间','95% interval','Intervalle à 95 %')}}</th><th>{{t('单位','Unit','Unité')}}</th></tr></thead>
      <tbody><tr v-for="c in audit.comparisons" :key="c.name">
       <td>{{ c.name }}</td><td>{{ fixed(c.delta) }}</td><td>[{{ fixed(c.low) }}, {{ fixed(c.high) }}]</td><td>{{ c.unit }}</td>
      </tr></tbody>
     </table>
     <p class="small-note">{{t('交叉熵改善量为参照方法减待检验方法，区间下界须大于 0。准确率差以百分点计，下界须不低于 −','Cross-entropy gain is reference minus candidate. Its lower bound must exceed 0. The lower bound for the accuracy change must be at least −','Le gain d’entropie est la référence moins le candidat. La borne inférieure doit dépasser 0. Pour l’exactitude, elle doit atteindre au moins −')}}{{ p.margin_pp }} pp.</p>
    </div>
    <div class="section-block checks" v-if="audit.checks.length">
     <h3>{{t('逐项检查','Checks','Contrôles')}}</h3>
     <div v-for="check in audit.checks" :key="check.name" class="check">
      <Tooltip :title="check.passed?t('符合判据','Passed','Réussi'):t('未符合判据','Failed','Échec')">
       <CheckCircleFilled v-if="check.passed" class="positive"/><MinusCircleFilled v-else class="negative"/>
      </Tooltip>
      <div><b><MathLabel :text="check.name"/></b><p><MathLabel :text="check.detail"/></p></div>
     </div>
    </div>
   </template>
  </template>
  <template v-else-if="exp.kind==='prerequisite'&&exp.result">
   <h3>{{t('前提诊断','Prerequisites','Prérequis')}}</h3>
   <p>{{t('训练表征有效秩为','Effective rank on training data','Rang effectif d’entraînement')}} {{ exp.result.effective_rank }}{{t('。此结果只用于确定候选方法的资格。','. This result only determines eligibility.','. Sert uniquement à déterminer l’admissibilité.')}}</p>
   <div class="section-block">
    <div class="check" v-for="check in exp.result.checks" :key="check.name">
     <CheckCircleFilled v-if="check.passed" class="positive"/><MinusCircleFilled v-else class="negative"/>
     <div><b><MathLabel :text="check.name"/></b><p><MathLabel :text="check.detail"/></p></div>
    </div>
   </div>
  </template>
  <Empty v-else :description="t('尚无独立审计结果','No audit results yet','Aucun résultat d’audit')"/>
  <template v-if="full">
   <div class="section-block" v-if="p.methods">
    <h3>{{t('方法与判据','Methods and criteria','Méthodes et critères')}}</h3>
    <div class="row residual"><div v-for="(id,role) in p.methods" :key="id"><span class="muted">{{ roles[role] || role }} </span><button class="text-link" @click="$emit('knowledge',id)">{{ id }}</button></div></div>
    <ul><li v-for="rule in p.criteria" :key="rule">{{ rule }}</li></ul>
   </div>
   <details><summary>{{t('实验协议与原始结果','Protocol and raw results','Protocole et résultats bruts')}}</summary><pre>{{ JSON.stringify({protocol:exp.protocol,result:exp.result,audit:exp.audit},null,2) }}</pre></details>
   <div v-if="exp.result?.artifacts?.length" class="row residual">
    <Button v-for="f in exp.result.artifacts" :key="f" :href="'/api/runs/'+runId+'/files/'+encodeURIComponent(f)" download><DownloadOutlined/>{{ f }}</Button>
   </div>
  </template>
 </div>
</template>
