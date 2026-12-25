<script setup lang="ts">
import MathLabel from '../components/MathLabel.vue'
import {computed} from 'vue'
import {t} from '../i18n'
import type {DiagnosticTrial,Inspiration,Benchmark} from './benchmark'
const props=defineProps<{trial:DiagnosticTrial,search?:Inspiration,flow?:NonNullable<Benchmark['dependencies']>[string]}>()
defineEmits<{knowledge:[id:string]}>()
const formal=computed(()=>props.trial.formal)
const statement=(s:{symbol:string,expression:string})=>{
 if(s.symbol==='return')return 'return '+s.expression
 if(/^(?:If|For|While|Try|TryStar|With|Match|FunctionDef|ClassDef|Raise|Expr|Delete|Pass|Assert|AugAssign|Global|Nonlocal|AsyncFor|AsyncWith|AsyncFunctionDef)$/.test(s.symbol))return s.expression
 return s.symbol+' = '+s.expression
}
const observed=computed(()=>props.trial.consistency?.observed)
const rules=computed(()=>props.trial.consistency?.rules??[])
const rankText=computed(()=>Object.entries(observed.value?.baseline_rank_of_new_winner??{}).map(([r,n])=>'#'+r+' × '+n).join('  ·  '))
const roles=computed<Record<string,string>>(()=>({
 primary:t('首选','Lead','Piste principale'),rival:t('竞争解释','Rival','Hypothèse concurrente'),
 complement:t('互补','Complement','Complément'),alternative:t('备选','Alternative','Alternative')
}))
const verdicts=computed(()=>({
 contradicted:t('出现反例','Counterexample','Contre-exemple'),
 observed:t('观测相符','Consistent on observed rows','Compatible sur ces observations'),
 unobserved:t('无切换或存在并列','Absent or tied switches','Absence de changement ou égalité')
}))
</script>
<template>
 <section class="derivation-ledger" v-if="formal">
  <header>
   <b>{{t('执行核对','Program check','Vérification du calcul')}}</b>
   <span v-if="observed">{{t('非零位移请求','Nonzero shifts requested','Déplacements non nuls demandés')}} <strong>{{observed.nonzero_displacements}}</strong> / {{trial.stats.n}}</span>
   <span v-if="observed">{{t('类别切换','Class changes','Changements de classe')}} <strong>{{observed.switches}}</strong></span>
   <span v-if="rankText">{{t('新首选的原排名','Prior ranks of new winners','Rang initial des nouveaux gagnants')}} <strong>{{rankText}}</strong></span>
  </header>
  <div class="rule" v-for="r in rules" :key="r.rule" :class="{miss:r.verdict==='contradicted'}">
   <strong>{{verdicts[r.verdict]}}</strong>
   <span>{{Array.isArray(r.bound)?t('非零位移请求数','Nonzero shifts requested','Déplacements non nuls demandés'):t('切换后首选的原排名上限','Max prior rank after a switch','Rang initial maximal après changement')}} {{JSON.stringify(r.bound)}}</span>
   <span v-if="r.violations&&!Array.isArray(r.bound)">{{r.violations}} / {{r.n}} {{t('次超界','outside bound','hors limite')}}</span>
  </div>
  <details class="definitions">
   <summary>{{t('可执行推导','Executable derivation','Dérivation exécutable')}} · {{formal.steps.length}} {{t('步','steps','étapes')}} <span v-if="trial.parent"> · Δ {{trial.parent}} → {{trial.id}}</span></summary>
   <p>{{t('按执行源码列出定义。行号对应实测文件，变化按表达式比较。贡献由 Agent 提出，尚未核实新颖性。','Definitions extracted from the measured source. Changes compare expressions. Contributions are proposals and novelty is unverified.','Définitions du code mesuré. Les modifications portent sur les expressions. La nouveauté des contributions proposées reste à vérifier.')}}</p>
   <code class="update">{{formal.update}}</code>
   <p>{{t('位移请求按算子输出的范数计数。转换为模型精度时，微小位移可能被舍入为零。','Shift requests are counted by the norm of the operator output. Small shifts may disappear when rounded to model precision.','Les demandes sont comptées selon la norme de sortie de l’opérateur. Un faible déplacement peut disparaître à la précision du modèle.')}}</p>
   <p v-if="flow">{{t('箭头表示定义间的显式依赖。变量出现在表达式中，不能单独证明它改变了预测。','Arrows show explicit references. A reference alone does not establish an effect on predictions.','Les flèches indiquent les références explicites. Une référence ne prouve aucun effet sur les prédictions.')}}</p>
   <p v-else-if="flow===null">{{t('包含动态逻辑或辅助函数，仅展示源码结构。','Dynamic code or helper functions. Showing the source structure only.','Code dynamique ou fonctions auxiliaires. Seule la structure du code est présentée.')}}</p>
   <div v-for="step in formal.steps" :key="step.id" class="step">
    <div><b>{{step.id}}</b><small>L{{[...new Set(step.lines)].join('–')}}</small></div>
    <div>
     <span class="scope">{{step.scope}}</span>
     <em v-if="flow?.inputs[step.id]?.length">{{flow.inputs[step.id].join(' + ')}} → {{step.id}}</em>
     <em v-if="flow?.outside_return.includes(step.id)">{{t('未见通往位移的显式引用','No explicit link to displacement','Aucun lien explicite au déplacement')}}</em>
     <em v-if="trial.parent&&formal.changed.includes(step.id)">{{t('变更','Changed','Modification')}}</em>
     <em v-if="formal.proposed_contributions.includes(step.id)">{{t('拟议贡献','Proposed contribution','Contribution proposée')}}</em>
     <code>{{statement(step)}}</code>
    </div>
   </div>
   <p v-if="formal.removed.length">{{trial.parent}} · {{t('移除或替换','Removed or replaced','Supprimé ou remplacé')}} {{formal.removed.join(' · ')}}</p>
   <div class="link" v-for="key in trial.cards" :key="key">
    <button v-for="id in key.split('/')" :key="id" type="button" class="text-link" @click="$emit('knowledge',id)">{{id}}</button>
    <b>→ {{formal.bindings[key]==='limit'?t('仅作约束','Constraint only','Contrainte seule'):formal.bindings[key]||t('无绑定','Unbound','Non associé')}}</b>
   </div>
  </details>
  <details class="inspiration" v-if="search?.coverage">
   <summary>{{t('研究单元检索','Unit retrieval','Recherche d’unités')}} · {{search.hypothesis}} · {{search.coverage.units}} {{t('个索引单元','indexed units','unités indexées')}}</summary>
   <p>{{t('有检索分数的单元（含邻接关系）','Scored units including neighbors','Unités avec score, voisins inclus')}} {{search.coverage.matched_units}} / {{search.coverage.units}} · {{t('有正向关联的方法','Methods with positive links','Méthodes à liens positifs')}} {{search.coverage.positive_methods}} / {{search.coverage.methods}}</p>
   <div v-for="entry in search.inspirations" :key="entry.key" class="entry">
    <b>{{roles[entry.role]||entry.role}}</b>
    <div>
     <strong v-if="trial.cards.includes(entry.key)">{{t('已引用','Cited','Cité')}} · </strong>
     <button type="button" class="text-link" @click="$emit('knowledge',entry.key.split('/')[1])"><MathLabel :text="entry.method"/></button>
     <button type="button" class="source" @click="$emit('knowledge',entry.key.split('/')[0])"><MathLabel :text="entry.source"/></button>
     <small>{{entry.status}} · {{entry.terms.join(' · ')}}</small>
    </div>
   </div>
   <div v-for="entry in search.failure_cases_only" :key="entry.boundary_only" class="entry">
    <b>{{t('反例','Counterexample','Contre-exemple')}}</b>
    <div><button type="button" class="text-link" @click="$emit('knowledge',entry.boundary_only.split('/')[0])"><MathLabel :text="entry.method"/></button> · <MathLabel :text="entry.contrast"/></div>
   </div>
  </details>
 </section>
</template>
<style scoped>
.derivation-ledger{padding:12px 0;color:var(--text);border-top:1px solid var(--line)}
header,.link,.rule{display:flex;flex-wrap:wrap;gap:5px 15px;align-items:baseline}
header b{color:var(--ink);font-size:14px}
strong{color:var(--tint)}
.rule{margin-top:6px}
.miss strong{color:#7966c1}
details{margin:8px 0 0}
summary{cursor:pointer;color:var(--accent)}
p,small{color:var(--muted);display:block}
p{margin-block:8px}
code{display:block;font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.55;color:var(--ink);padding:0;background:transparent}
.update{background:var(--canvas);padding:10px 14px;border-radius:6px}
.step,.entry{display:grid;grid-template-columns:64px minmax(0,1fr);gap:12px;align-items:baseline;padding:9px 0;border-bottom:1px solid var(--line)}
.entry{grid-template-columns:minmax(68px,15%) minmax(0,1fr)}
.step b,.entry b{color:var(--tint);font-weight:550}
.scope,em{color:var(--muted);font-style:normal;font-size:12px;margin-right:10px}
em{color:var(--tint)}
.link{margin-top:7px}
.source{display:block;text-align:left;padding:0;border:0;background:transparent;color:var(--ink);cursor:pointer}
.source:hover{text-decoration:underline}
</style>
