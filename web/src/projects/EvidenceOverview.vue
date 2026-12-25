<script setup lang="ts">
import {computed} from 'vue'
import {ArrowRightOutlined,ExperimentOutlined,FundOutlined,SafetyCertificateOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {evidenceLabel,hypothesisTests,type Study} from './model'
import {recordedPerformance,signalLabel,targetLabel} from './performance'
const props=defineProps<{study:Study}>()
defineEmits<{open:[id:string]}>()
const performance=computed(()=>recordedPerformance(props.study))
const probes=computed(()=>hypothesisTests(props.study))
const panels=computed(()=>probes.value.filter(e=>performance.value?.panels.includes(e.id)))
// A historical directional result can coexist with a later contradiction.
// Use the current claim status and disclose which branch the link opens.
const supported=computed(()=>probes.value.filter(e=>e.validity==='V'&&e.direction===1&&
 props.study.hypotheses?.some(h=>h.id===e.hypothesis&&h.status==='supported')))
const mechanismNode=computed(()=>supported.value.findLast(e=>e.level==='F')??supported.value.at(-1)??probes.value.at(-1))
const mechanisms=computed(()=>{
 const e=mechanismNode.value
 if(!e)return t('待检验','Awaiting test','À tester')
 if(supported.value.length)return e.level==='F'
  ?t('功能获支持','Functional support','Appui fonctionnel')
  :t('描述获支持','Descriptive support','Appui descriptif')
 if(e.validity==='V'&&props.study.hypotheses?.some(h=>h.id===e.hypothesis&&h.status==='unresolved'))
  return t('待补证','More data needed','À approfondir')
 return evidenceLabel(e)
})
const target=computed(()=>props.study.evaluations?.findLast(e=>e.stage==='target'))
</script>
<template>
 <div v-if="!study.retired&&performance&&(performance.status!=='unavailable'||target)" class="panel findings">
  <button type="button" class="dimension" :class="performance.status" :disabled="!probes.length" @click="$emit('open',panels.at(-1)?.id??probes.at(-1)!.id)">
   <FundOutlined class="symbol"/>
   <span>
    <small>{{t('主方法与竞争方法','Method vs. rival','Méthode et concurrente')}}</small>
    <strong>{{signalLabel(performance.status)}}</strong>
   </span>
   <code v-if="panels.length" :title="panels.map(e=>e.id).join(' · ')">{{panels.length>2?panels.length+' / '+probes.length:panels.map(e=>e.id).join(' · ')}}</code>
   <ArrowRightOutlined class="go"/>
  </button>
  <button type="button" class="dimension" :disabled="!mechanismNode" @click="$emit('open',mechanismNode!.id)">
   <ExperimentOutlined class="symbol"/>
   <span>
    <small>{{t('机制归因','Attribution','Attribution')}}</small>
    <strong>{{mechanisms}}</strong>
   </span>
   <code v-if="mechanismNode">{{mechanismNode.hypothesis}} · {{mechanismNode.id}}</code>
   <ArrowRightOutlined class="go"/>
  </button>
  <button type="button" class="dimension" :class="{supported:performance.target==='supported'}" :disabled="!target" @click="$emit('open',target!.id)">
   <SafetyCertificateOutlined class="symbol"/>
   <span>
    <small>{{t('独立留出','Independent holdout','Réserve indépendante')}}</small>
    <strong>{{targetLabel(performance.target)}}</strong>
   </span>
   <ArrowRightOutlined class="go"/>
  </button>
 </div>
</template>
<style scoped>
.findings{display:grid;grid-template-columns:1.2fr 1fr .92fr;align-items:stretch;isolation:isolate}
.dimension{--tone:#516587;color:var(--tone);display:flex;gap:12px;align-items:center;padding:14px var(--gutter);min-width:0;position:relative}
.dimension+.dimension:before{content:'';position:absolute;left:0;inset-block:16px;width:1px;background:var(--line)}
.dimension.supported{--tone:#067972;background:linear-gradient(110deg,#eefaf9,white)}
.dimension:nth-child(2){--tone:#4e5bb6}
.dimension:disabled{cursor:default}
.dimension:not(:disabled):hover{background:color-mix(in srgb,var(--tone) 7%,white)}
.dimension>span:not(.anticon){display:grid;gap:4px;line-height:1.45;min-width:0;overflow-wrap:anywhere}
.dimension small{font-size:12px;color:var(--muted)}
.dimension strong{font-size:15px;font-weight:600;color:var(--tone)}
.symbol{font-size:21px}
.go{margin-left:auto;opacity:.65;font-size:12px}
.dimension:disabled .go{visibility:hidden}
.dimension code{margin-left:auto;font:12px/1.5 Consolas,monospace;white-space:nowrap}
.dimension code+.go{margin-left:0}
@container(max-width:980px){.dimension{gap:8px;padding:12px}.symbol{font-size:18px}.dimension code{display:none}.dimension code+.go{margin-left:auto}}
</style>
