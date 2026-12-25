<script setup lang="ts">
import Article from './Article.vue'
import MathLabel from './MathLabel.vue'
import {computed} from 'vue'
import {BookOutlined, ArrowUpOutlined, FunctionOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import type {Run,Hypothesis,Experiment} from '../api'
const props=defineProps<{run:Run,h?:Hypothesis,exp?:Experiment,compact?:boolean}>()
defineEmits<{knowledge:[id:string]}>()
const routes=computed(()=>props.run.hypotheses.filter(h=>(!props.h||props.h.id===h.id)&&(!props.exp||props.exp.hypothesis_id===h.id)).flatMap(h=>{
 const e=props.run.experiments.find(e=>e.kind==='hypothesis'&&e.hypothesis_id===h.id)
 return (h.transfers||[]).map(v=>({h,ref:v,m:e?.companions?.find(a=>a.unit_id===v.unit_id&&a.method_id===v.method_id)}))
}))
const measurements=computed(()=>routes.value.filter(r=>r.m))
const show=computed(()=>props.compact||props.exp?measurements.value:routes.value)
</script>
<template>
 <article class="unit-links" v-if="show.length&&exp?.kind!=='intervention'">
  <h3><FunctionOutlined v-if="compact||exp"/><BookOutlined v-else/>{{compact||exp?t('单元补充诊断','Additional diagnostics','Diagnostics complémentaires'):t('借鉴的研究单元','Sources & adaptations','Sources et adaptations')}}</h3>
  <p v-if="compact||exp" class="caption">{{t('仅用于解释诊断集现象，不参与干预判定。','Diagnostic samples only. Does not affect the verdict.','Échantillons de diagnostic uniquement. Sans effet sur le verdict.')}}</p>
  <div :class="{condensed:compact}">
  <div v-for="{h:source,ref:r,m} in show" :key="source.id+r.unit_id+r.method_id" class="unit-line">
   <div class="unit-ref"><span>{{source.id}} · {{r.domain}}</span>
    <button @click="$emit('knowledge',r.unit_id)">{{r.unit_id}} <ArrowUpOutlined :rotate="45"/></button>
    <span>→</span><button @click="$emit('knowledge',r.method_id)">{{r.method_id}}</button></div>
   <div class="unit-amount" v-if="m"><b>{{m.title}}</b><strong>{{m.value!=null?Number(m.value.toPrecision(5))+' '+m.unit:m.issue}}</strong></div>
   <p v-else><b><MathLabel :text="r.title"/></b></p>
   <Article v-if="!compact" :content="r.adaptation"/>
   <details>
    <summary>{{t('查看来源和适用边界','Source & limitations','Source et limites')}}</summary>
    <p v-if="m"><MathLabel :text="r.title"/> · {{m.sampled?t('前 ','first ','premiers'):''}}{{m.n}} {{t('例。','samples. ','exemples. ')}}<MathLabel :text="m.meaning"/></p>
    <Article class="detail" :content="[r.method,r.relation,r.evidence].join(' · ')"/>
    <Article v-if="compact" :content="r.adaptation"/>
    <p><b>{{t('迁移边界','Limits','Limites')}}</b>　<MathLabel :text="r.limitation"/></p>
    <Article v-if="r.source_limit" class="detail" :content="r.source_limit"/>
   </details>
  </div>
  </div>
 </article>
</template>
<style scoped>
.condensed{max-height:clamp(380px,51vh,640px);overflow:auto;padding-inline-end:4px;scrollbar-width:thin;scrollbar-color:#c9d5e9 transparent}
.unit-links{margin-top:19px;background:#fff;padding:var(--pad,20px);border-radius:12px;border:1px solid var(--line);min-width:0}
.ev-info .unit-links,.evidence .unit-links{padding:16px;margin-top:14px}
.unit-ref,.unit-amount{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.unit-ref{font-size:12px;color:var(--muted);margin-bottom:5px}
.unit-ref button{color:var(--accent)}
.unit-ref button:hover{text-decoration:underline}
.unit-line{padding:14px 0 2px;margin-top:13px;border-top:1px solid var(--line)}
.unit-amount{justify-content:space-between}
.unit-amount b{font-size:15px}
.unit-amount strong{color:var(--accent);font-size:20px;font-weight:600}
.unit-links p{margin:7px 0;font-size:14px}
.unit-links .caption,.unit-links .detail{font-size:13px;color:var(--muted)}
.unit-links details{padding:0;border:0;margin-top:6px}
.unit-links summary{color:var(--accent)}
</style>
