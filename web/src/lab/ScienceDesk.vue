<script setup lang="ts">
import {computed,ref} from 'vue'
import {Segmented} from 'ant-design-vue'
import {ArrowRightOutlined,BookOutlined,CalculatorOutlined,ExperimentOutlined,EyeOutlined,ForkOutlined,ReadOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {decimal,type Trial} from './model'
import {citations,statusOf,patchResult,type Inquiry,type WorkspaceEntry} from './inquiry'
import PatchEvidence from './PatchEvidence.vue'
import Article from '../components/Article.vue'

const props=defineProps<{trial:Trial,inquiry:Inquiry}>()
defineEmits<{knowledge:[id:string],visit:[view:string,id:string,mode:string]}>()
const kinds=computed(()=>({
 math:{icon:CalculatorOutlined,label:t('数学检验','Math check','Calcul')},
 observe:{icon:EyeOutlined,label:t('模型观测','Observation','Observation')},
 retrieve:{icon:BookOutlined,label:t('方法检索','Retrieval','Recherche')},
 probe:{icon:ExperimentOutlined,label:t('拟合探查','Fit probe','Sondage')},
 patch:{icon:ForkOutlined,label:t('表征替换','Activation patching','Substitution interne')},
 dynamics:{icon:ForkOutlined,label:t('训练分叉','Training forks','Trajectoires')}
}))
const work=computed(()=>props.inquiry.workspace||[])
const filter=ref('all')
const group=(w:WorkspaceEntry)=>w.phase==='initial'?'initial':w.hypothesis
const groupName=(key?:string)=>key==='initial'?t('初始观测','Initial measurement','Mesure initiale'):key
const chosen=computed(()=>!work.value.some(w=>group(w)===filter.value)?'all':filter.value)
const labels=computed(()=>[{label:t('全部','All','Tout'),value:'all'},...Array.from(
 new Set(work.value.map(group).filter((k):k is string=>!!k)),value=>({value,label:groupName(value)!}))])
const visible=computed(()=>chosen.value==='all'?work.value:work.value.filter(w=>group(w)===chosen.value))
const notes=computed(()=>props.inquiry.memories||[])
function findings(w:WorkspaceEntry){
 const out=w.result
 if(!out||w.error)return []
 const pairs=out.values&&typeof out.values==='object'?out.values:out
 return Object.entries(pairs).filter(([,n])=>typeof n==='number'&&Number.isFinite(n)).slice(0,4)
}
function matches(w:WorkspaceEntry){
 const hits=w.result?.hits
 return w.tool==='retrieve'&&Array.isArray(hits)?hits.flatMap(row=>Array.isArray(row)&&row.length>=4&&typeof row[1]==='string'
  ?[{id:row[1] as string,title:String(row[2]),method:String(row[3])}]:[]):[]
}
function sourceLink(id:string,trial:string){
 return /^[0-9a-f]{32}$/i.test(id)&&/^E[0-9]+$/.test(trial)?'#run/'+id+'/design/'+trial:undefined
}
</script>
<template>
 <div class="science">
  <section>
   <div class="science-heading">
    <img src="/icons/icon_hypothesis.png" alt="">
    <div><h3>{{t('自由探究','Open inquiry','Exploration libre')}}</h3><small>{{trial.id}} · {{t('拟合区探索记录','Fit split notebook','Carnet d’exploration')}}</small></div>
   </div>
   <details v-if="inquiry.signal_profile?.rows" class="references">
    <summary>{{t('输入与目标的配对观测','Paired input and target','Entrée et cible appariées')}} · n = {{inquiry.signal_profile.rows}}</summary>
    <dl>
     <dt>{{t('中心化交叉矩','Centered cross moment','Moment croisé centré')}}</dt><dd>{{decimal(inquiry.signal_profile.centered_cross_moment)}}</dd>
     <dt>{{t('细节信号能量减误差能量','Detail signal minus error energy','Énergie du signal moins celle de l’erreur')}}</dt><dd>{{decimal(inquiry.signal_profile.centered_signal_vs_error)}}</dd>
    </dl>
   </details>
   <div v-if="inquiry.hypotheses?.length" class="hypotheses">
    <details v-for="(h,i) in inquiry.hypotheses" :key="h.id" :open="inquiry.active_hypothesis?h.id===inquiry.active_hypothesis:i===0">
     <summary><span>{{h.id}} <template v-if="inquiry.active_hypothesis===h.id">· {{t('本轮选用','Selected','Retenue')}}</template></span> {{h.site||t('模型假设','Model hypothesis','Hypothèse')}} · {{statusOf(h.status)}}</summary>
     <Article :content="h.claim"/>
     <dl>
      <template v-if="h.alternative"><dt>{{t('竞争解释','Alternative','Alternative')}}</dt><dd><Article :content="h.alternative"/></dd></template>
      <template v-if="h.prediction"><dt>{{t('预测','Prediction','Prédiction')}}</dt><dd><Article :content="h.prediction"/></dd></template>
      <template v-if="h.falsifier"><dt>{{t('反证条件','Falsifier','Réfutation')}}</dt><dd><Article :content="h.falsifier"/></dd></template>
      <template v-if="h.parents?.length"><dt>{{t('前驱','Parents','Origines')}}</dt><dd>{{h.parents.join(' · ')}}</dd></template>
     </dl>
     <details v-if="h.evidence?.length" class="references">
      <summary>{{t('引用的观测','Cited observations','Observations citées')}} · {{h.evidence.length}}</summary>
      <div class="citation" v-for="c in citations(inquiry,h)" :key="c.index"><small>#{{c.index}}</small><Article v-if="c.value" :content="c.value"/></div>
     </details>
    </details>
   </div>
   <template v-if="work.length">
    <div class="tools">
      <h4>{{t('工具记录','Tool log','Journal des outils')}} · {{visible.length}}</h4>
      <Segmented v-if="labels.length>2" size="small" :value="chosen" :options="labels" @change="filter=String($event)"/>
    </div>
    <section class="entry" v-for="(w,i) in visible" :key="chosen+i">
     <div class="entry-head"><component :is="kinds[w.tool]?.icon||ReadOutlined"/> <b>{{kinds[w.tool]?.label||w.tool}}</b> <small>{{[groupName(group(w)),w.site].filter(Boolean).join(' · ')}}</small></div>
     <Article v-if="w.question" :content="w.question"/>
     <Article class="issue" v-if="w.error" :content="w.error"/>
     <PatchEvidence v-else-if="patchResult(w)" :result="patchResult(w)!"/>
     <div v-else-if="findings(w).length" class="findings">
      <small v-for="[name,n] in findings(w)" :key="name">{{name}} <b>{{decimal(n as number)}}</b></small>
     </div>
     <details v-if="matches(w).length">
      <summary>{{t('检索到的方法','Retrieved methods','Méthodes trouvées')}} · {{matches(w).length}}</summary>
      <button class="match" v-for="(m,j) in matches(w)" :key="j" @click="$emit('knowledge',m.id)"><span>{{m.method}}<small>{{m.id}} · {{m.title}}</small></span><ArrowRightOutlined/></button>
     </details>
     <details v-if="w.code||w.result">
      <summary>{{t('调用与输出','Call and result','Appel et résultat')}}</summary>
      <pre v-if="w.code">{{w.code}}</pre>
      <pre v-if="w.result">{{JSON.stringify(w.result,null,2)}}</pre>
     </details>
    </section>
   </template>
  </section>
  <aside>
   <button v-if="inquiry.dynamics?.arms" @click="$emit('visit','visual',trial.id,'dynamics')">
     <ForkOutlined/> {{t('比较训练分叉','Compare training forks','Comparer les trajectoires')}} <ArrowRightOutlined/>
   </button>
   <h3><ReadOutlined/> {{t('研究经验','Research notes','Notes de recherche')}}</h3>
   <template v-if="trial.lesson||notes.length">
    <div v-if="trial.lesson" class="lesson">
     <h4>{{t('本轮记录','This round','Ce tour')}}</h4>
     <Article :content="trial.lesson.lesson"/>
     <small>{{trial.lesson.scope}}</small>
    </div>
    <h4 v-if="notes.length">{{t('检索到的历史经验','Retrieved notes','Notes retrouvées')}} · {{notes.length}}</h4>
    <div v-for="(item,i) in notes" :key="i" class="lesson">
     <Article :content="item.lesson"/>
     <small>{{item.scope}}</small>
     <a v-if="sourceLink(item.source,item.trial)" :href="sourceLink(item.source,item.trial)" :title="item.source">{{t('查看来源','Source','Source')}} · {{item.trial}} <ArrowRightOutlined/></a>
     <small v-else>{{item.source}} · {{item.trial}}</small>
    </div>
   </template>
   <p v-else>{{t('本轮没有经验记录。','No notes in this round.','Aucune note pour ce tour.')}}</p>
   <p>{{t('这些记录用于提出问题。实验结论以独立复算为准。','These notes guide exploration. See independent scoring for conclusions.','Ces notes orientent la recherche. Consulter la vérification indépendante pour les conclusions.')}}</p>
  </aside>
 </div>
</template>
<style scoped>
.science{display:grid;grid-template-columns:minmax(0,1fr) minmax(260px,29%);gap:18px;align-items:start}
.science>section,aside{padding:22px 24px;border-radius:14px;border:1px solid var(--line);background:#fff;overflow-wrap:anywhere;min-width:0}
.science-heading,.entry-head,.findings,button{display:flex;align-items:center;gap:10px}
.science-heading img{width:42px;height:42px;object-fit:contain}
small,p,dt{color:var(--muted);font-size:12px}
details{margin-top:12px}
summary{cursor:pointer;font-size:13px;font-weight:500;color:var(--accent)}
.hypotheses>details{background:var(--canvas);border-radius:10px;padding:12px 15px}
.hypotheses summary span{font-weight:650;margin-right:10px}
.hypotheses details[open] summary,.entry-head{margin-bottom:8px}
dl{display:grid;grid-template-columns:auto minmax(0,1fr);gap:5px 14px;margin:10px 0 0}
dt{padding-top:2px}
dd{font-size:13px}
h4{margin:24px 0 6px;font-size:14px}
.entry,.lesson{margin-top:10px;border-top:1px solid var(--line);padding:16px 0 6px}
.entry-head .anticon,button,a{color:var(--accent)}
.findings{flex-wrap:wrap;margin-top:6px}
.findings small{padding:2px 7px;background:var(--canvas);border-radius:5px}
pre{white-space:pre-wrap;color:var(--text);font-size:12px;background:var(--canvas);border-radius:8px;padding:12px;max-height:280px;overflow:auto}
.tools{display:flex;align-items:center;gap:8px;justify-content:space-between;flex-wrap:wrap;margin-top:25px}
.tools h4{margin:0}
.citation{display:flex;align-items:baseline;gap:10px;margin-top:8px;color:var(--text);font-size:13px}
.references{border-top:1px solid var(--line);padding-top:8px}
.match{font-size:13px;background:white;padding:10px 8px;border-bottom:1px solid var(--line);margin:0;border-radius:0}
.match small{display:block;font-weight:400}
.match:hover{background:var(--canvas);box-shadow:none}
.issue{color:#b8592a}
.lesson h4{margin:0 0 8px}
.lesson small,a{display:block;margin-top:7px}
button{background:var(--soft);border-radius:8px;margin-bottom:22px;padding:10px 12px;width:100%;font-weight:500}
button .anticon:last-child{margin-left:auto}
button:hover{box-shadow:inset 0 0 0 1px var(--accent)}
p{margin-top:12px}
</style>
