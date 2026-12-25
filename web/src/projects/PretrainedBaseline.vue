<script setup lang="ts">
import {computed} from 'vue'
import {CheckCircleOutlined,DeploymentUnitOutlined,LinkOutlined} from '@ant-design/icons-vue'
import {locale,t} from '../i18n'
import {decimal,measure} from '../lab/model'
import {bytes} from '../lab/sandbox'
import {httpLink,score,type Pretrained} from './model'

const props=defineProps<{model:Pretrained,tested?:boolean}>()
const fit=computed(()=>{
 const b=props.model.baseline
 return b&&b.parameters>0&&b.n>0&&b.metric&&Number.isFinite(b.value)?b:undefined
})
const more=computed(()=>Object.entries(fit.value?.scores??{}).filter(([k,v])=>k!==fit.value?.metric&&Number.isFinite(v)))
const link=computed(()=>httpLink(props.model.weight_url))
</script>
<template>
 <div v-if="model.weights?.length&&model.bytes>0" class="panel original-model">
  <header>
   <h3><DeploymentUnitOutlined/>{{tested?t('训练集自检','Training split check','Contrôle sur entraînement'):t('原模型基线','Original baseline','Référence initiale')}}</h3>
   <span v-if="fit" class="loaded"><CheckCircleOutlined/> {{t('权重已加载','Weights loaded','Poids chargés')}}</span>
  </header>
  <template v-if="fit">
   <div class="readout">
    <span>{{measure(fit.metric)}}</span>
    <strong>{{score(fit.metric,fit.value)}}</strong>
   </div>
   <p>{{t('仅拟合集','Fit split only','Jeu d’ajustement uniquement')}} · n = {{fit.n.toLocaleString(locale())}}</p>
  </template>
  <p v-else>{{t('已提供权重文件，尚无基线测量记录。','Weight files supplied. No baseline measurement yet.','Fichiers de poids disponibles. Mesure initiale en attente.')}}</p>
  <details>
   <summary>{{fit?t('指标与权重详情','Metrics and weights','Mesures et poids'):t('权重详情','Weight files','Fichiers de poids')}}</summary>
   <dl>
    <template v-for="[key,value] in more" :key="key">
     <dt>{{measure(key)}}</dt><dd>{{score(key,value)}}</dd>
    </template>
    <template v-if="fit">
     <dt>{{t('参数量','Parameters','Paramètres')}}</dt><dd>{{fit.parameters.toLocaleString(locale())}}</dd>
     <template v-if="fit.device"><dt>{{t('设备','Device','Matériel')}}</dt><dd>{{fit.device}}</dd></template>
     <template v-if="fit.peak_mb!=null&&fit.peak_mb>0"><dt>{{t('峰值显存','Peak VRAM','Pic VRAM')}}</dt><dd>{{decimal(fit.peak_mb)}} MiB</dd></template>
    </template>
    <dt>{{t('文件大小','Total size','Taille totale')}}</dt><dd>{{bytes(model.bytes)}}</dd>
   </dl>
   <code v-for="file in model.weights" :key="file">{{file}}</code>
   <a v-if="link" :href="link" target="_blank" rel="noopener noreferrer"><LinkOutlined/> {{t('权重来源','Weight source','Source des poids')}}</a>
  </details>
 </div>
</template>
<style scoped>
.original-model{padding:17px var(--gutter,18px);font-size:13px;color:var(--text);overflow-wrap:anywhere;min-width:0}
header,.readout{display:flex;align-items:center;flex-wrap:wrap;gap:6px 12px;justify-content:space-between}
h3{font-size:15px}
h3 .anticon{color:var(--accent)}
.loaded{display:inline-flex;align-items:center;gap:5px;color:var(--tint);font-size:12px}
.readout{justify-content:start;align-items:baseline;margin-top:11px;gap:4px 10px}
.readout strong{font-size:22px;line-height:1.35;letter-spacing:-.015em;font-variant-numeric:tabular-nums}
p{color:var(--muted);margin-top:4px}
details{padding:10px 0 0;margin-top:12px}
summary,a{color:var(--accent)}
dl{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,3fr);gap:8px 10px;margin:13px 0;line-height:1.55}
dt{color:var(--muted)}
dd{text-align:right;line-height:inherit;font-variant-numeric:tabular-nums}
code{display:block;padding:5px 8px;border-radius:5px;background:var(--canvas);font-size:12px}
code+code{margin-top:5px}
a{display:inline-block;margin-top:10px;text-decoration:none}
a:hover{text-decoration:underline;text-underline-offset:3px}
</style>
