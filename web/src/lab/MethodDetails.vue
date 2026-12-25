<script setup lang="ts">
import MathLabel from '../components/MathLabel.vue'
import {computed} from 'vue'
import {ArrowUpOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {methodRecords} from '../projects/actions'
import {statusText,type MethodRoute,type Study} from '../projects/model'
import Article from '../components/Article.vue'

const props=defineProps<{study:Study,routes:MethodRoute[]}>()
defineEmits<{knowledge:[id:string]}>()
const records=computed(()=>methodRecords(props.study))
const roles=['specialist','baseline','confirmation'] as const
const labels=computed(()=>({
 specialist:t('主方法','Specialist','Méthode principale'),
 baseline:t('基线','Baseline','Référence'),
 confirmation:t('独立复核','Confirmation','Confirmation indépendante')
}))
const rounds=computed(()=>[...props.routes].reverse().map(route=>{
 const rows=(route.methods??[]).map(m=>{
  const role=roles.find(k=>k===m.role)||roles.find(k=>route[k]===m.method)
  const source=records.value.sources.get(m.unit+'/'+m.method)
  const support=props.study.grounding?.observations?.find(o=>o.id===m.support)
  const condition=props.study.prerequisites?.find(k=>k.id===m.support&&k.hypothesis===route.hypothesis&&k.method===m.method)
  const selected=!!role&&route[role]===m.method&&m.eligible!==false
  return {m,source,role,support,condition,selected}
 })
 const tests=(props.study.evidence??[]).filter(e=>e.kind==='hypothesis'&&e.route===route.id&&e.hypothesis===route.hypothesis)
   .map(e=>({id:e.id,args:records.value.tests.get(e.id)}))
 return {route,tests,rows:[...roles.flatMap(k=>rows.filter(x=>x.selected&&x.role===k)),...rows.filter(x=>!x.selected)]}
}))
const fields=computed(()=>[
 ['specialist_min',labels.value.specialist],['baseline_min',labels.value.baseline],['confirmation_min',labels.value.confirmation],
 ['increment',t('额外增益','Increment','Gain supplémentaire')],['control_tolerance',t('对照容差','Control tolerance','Tolérance du témoin')],
 ['neutral_band',t('等效带','Equivalence band','Bande d’équivalence')]
])
function level(code:string){
 return code==='F'?t('F · 功能诊断','F · Functional test','F · Test fonctionnel'):
        code==='D'?t('D · 结构描述','D · Structural description','D · Description structurelle'):code
}
</script>
<template>
 <div class="method-detail">
  <h3>{{t('方法选择','Method selection','Choix des méthodes')}}</h3>
  <p class="scope">{{t('D、F 表示拟检验的层级，实验结论见对应证据节点。','D and F are planned test levels. See the evidence node for results.','D et F indiquent les niveaux de test visés. Voir le résultat dans le nœud de preuve.')}}</p>
  <details v-for="({route,rows,tests},index) in rounds" :key="route.id" class="round" :open="index===0">
   <summary><b>{{route.id}}</b> · {{t('检验设计','Test design','Plan du test')}} <span v-if="tests.length"> · {{tests.map(e=>e.id).join(' / ')}}</span></summary>
   <details v-for="({m,role,selected,source,condition,support},i) in rows" :key="m.unit+m.method+i" class="method">
    <summary>
     <span class="method-meta">
      <span class="role" :class="selected&&role?role:'alternative'">{{selected&&role?labels[role]:t('备选','Alternative','Autre option')}}</span>
      <small>{{m.unit}} · {{m.method}}</small>
     </span>
     <b><MathLabel :text="m.method_title||source?.method||m.method"/></b>
    </summary>
    <div class="origin">
     <button class="text-link" @click="$emit('knowledge',m.unit)">{{t('研究单元','Research unit','Unité de recherche')}} · {{m.unit}} <ArrowUpOutlined :rotate="45"/></button>
     <button class="text-link" @click="$emit('knowledge',m.method)">{{t('方法卡','Method card','Fiche méthode')}} · {{m.method}} <ArrowUpOutlined :rotate="45"/></button>
     <p v-if="m.unit_title||source?.unit"><MathLabel :text="m.unit_title||source?.unit"/></p>
    </div>
    <p><b>{{t('适用性','Applicability','Applicabilité')}}</b> · {{statusText(m.status)}} <span v-if="m.level"> · {{level(m.level)}}</span></p>
    <details v-if="m.support" class="sub">
     <summary>{{t('前提依据','Basis','Justification')}} · {{m.support}} <span v-if="condition">· {{t('实测','Measured','Mesure')}} {{condition.value??'—'}}</span></summary>
     <Article :content="support?.title||condition?.condition"/>
     <p v-if="condition">{{t('登记范围','Registered range','Intervalle enregistré')}} [{{condition.minimum}}, {{condition.maximum}}] · {{statusText(condition.status)}}</p>
    </details>
    <details v-if="m.reason" class="sub">
     <summary>{{t('方法推导与选用依据','Derivation and rationale','Dérivation et justification')}}</summary>
     <Article :content="m.reason"/>
    </details>
    <details v-if="source?.premise||source?.limit" class="sub">
     <summary>{{t('原文前提与迁移限制','Source assumptions and limits','Hypothèses et limites de la source')}}</summary>
     <Article v-if="source.premise" :content="source.premise"/>
     <Article v-if="source.limit" :content="source.limit"/>
    </details>
   </details>
   <p v-if="!rows.length">{{roles.map(k=>labels[k]+' · '+route[k]).join(' / ')}}</p>
   <details v-if="route.rationale" class="sub">
    <summary>{{t('设计依据与方法比较','Design rationale and comparisons','Justification et comparaison des méthodes')}}</summary>
    <Article :content="route.rationale"/>
   </details>
   <details v-if="route.controls?.length" class="sub">
    <summary>{{t('对照定义','Control definitions','Définition des témoins')}} · {{route.controls.length}}</summary>
    <ol><li v-for="(control,i) in route.controls" :key="i"><Article :content="control"/></li></ol>
   </details>
   <template v-for="{id,args} in tests" :key="id">
    <details v-if="args" class="sub">
     <summary>{{id}} · {{t('检验条件','Test conditions','Conditions du test')}} <span v-if="args.scoring"> · {{args.scoring}}</span></summary>
     <Article v-if="typeof args.measurement==='string'" :content="args.measurement"/>
     <Article v-if="typeof args.manipulation==='string'" :content="args.manipulation"/>
     <dl><template v-for="[name,label] in fields" :key="name">
      <template v-if="Number.isFinite(args[name])&&(name!=='neutral_band'||args[name]!==0)">
       <dt>{{label}}</dt><dd>{{['neutral_band','control_tolerance'].includes(name)?'±':'>'}} {{args[name]}}</dd>
      </template>
     </template></dl>
    </details>
   </template>
  </details>
 </div>
</template>
<style scoped>
.method-detail{width:100%;min-width:0;border-top:1px solid var(--line);padding-top:14px;line-height:1.65;font-size:13px;overflow-wrap:anywhere}
h3{font-size:14px}
.scope{margin-top:5px;color:var(--muted)}
details{padding:0;margin-top:8px;min-width:0;max-width:100%}
summary{padding-block:9px;color:var(--tint);white-space:normal;overflow-wrap:anywhere}
summary:hover{color:var(--accent)}
.round>summary b{color:var(--accent)}
.method{background:var(--canvas);padding:0 13px;border-radius:9px;border:1px solid transparent}
.method:hover{border-color:var(--halo)}
.method[open]{padding-bottom:5px;border-color:var(--halo);background:color-mix(in srgb,var(--soft) 36%,white)}
.method>summary{display:grid;grid-template-columns:minmax(0,1fr) auto;column-gap:10px;row-gap:4px;align-items:center;list-style:none}
.method>summary::after{content:"";grid-column:2;grid-row:1/3;border:solid var(--muted);border-width:0 1.5px 1.5px 0;width:7px;height:7px;transform:rotate(45deg);margin-right:3px}
.method[open]>summary::after{transform:rotate(225deg)}
.method>summary b{grid-column:1;grid-row:2;font-size:14px;line-height:1.5;color:var(--ink);font-weight:550}
.role{color:var(--tint);font-size:12px;font-weight:600;background:var(--soft);padding:1px 7px;border-radius:5px}
.role.baseline,.role.alternative{color:var(--muted);background:#e9eef5}
.role.confirmation{color:#08716d;background:#e3f5f2}
.method>summary small{font:12px/1.55 Consolas,monospace;color:var(--muted)}
.method>summary .method-meta{display:flex;flex-wrap:wrap;align-items:baseline;gap:5px 12px}
.origin{display:flex;flex-wrap:wrap;gap:6px 18px;padding-block:10px;border-block:1px solid var(--line)}
.origin>*{min-width:0}
.origin p{line-height:1.55;width:100%}
.method>p{margin-top:7px}
.sub .kb-article{margin-bottom:10px}
.sub+.sub{margin-top:0}
ol{padding-left:20px;margin:2px 0 9px}
li+li{margin-top:6px}
dl{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:4px 14px;margin:9px 0}
dt{color:var(--muted)}
dd{font-variant-numeric:tabular-nums}
</style>
