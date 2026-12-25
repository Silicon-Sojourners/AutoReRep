<script setup lang="ts">
import {computed,ref} from 'vue'
import {Segmented} from 'ant-design-vue'
import {SwapOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {decimal,signed} from './model'
import {type PatchResult} from './inquiry'
const props=defineProps<{result:PatchResult}>()
const display=ref<'benefit'|'advantage'>('benefit')
const lanes=computed(()=>[
 {key:'forward' as const,label:t('正向恢复','Restore','Restaurer')},
 {key:'reverse' as const,label:t('反向替换','Reverse','Inverser')}
])
const series=computed(()=>props.result.tests.flatMap((row,i)=>lanes.value.map(l=>{
 const arm=row[l.key],delta=arm[display.value]
 return {key:i+l.key,sites:row.sites.join(' + '),label:l.label,arm,delta,
   count:row.sites.length,control:display.value==='benefit'?arm.control_benefit:undefined}
})))
const max=computed(()=>Math.max(0,...series.value.flatMap(row=>[row.delta,row.control].filter((v):v is number=>Number.isFinite(v)).map(Math.abs)))||1)
const position=(n:number)=>Math.min(49,Math.max(-49,49*n/max.value))
</script>
<template>
 <section class="patch-evidence">
  <header><SwapOutlined/><b>{{t('正反向表征替换','Activation patching','Substitution bidirectionnelle')}}</b><small>n = {{result.rows}} · {{t('拟合区','Fit only','Entraînement')}}</small></header>
  <div class="inputs">
   <span>{{t('原始损失','Original loss','Perte initiale')}} <b>{{decimal(result.baseline_loss)}}</b></span>
   <span>{{t('扰动损失','Perturbed loss','Perte après perturbation')}} <b>{{decimal(result.contrast_loss)}}</b></span>
   <span v-if="result.changed_rows!=null">{{t('输入变化','Inputs changed','Entrées modifiées')}} <b>{{result.changed_rows}} / {{result.rows}}</b></span>
  </div>
  <Segmented v-model:value="display" size="small" :options="[{value:'benefit',label:t('损失降幅','Loss reduction','Baisse de la perte')},{value:'advantage',label:t('相对随机对照','Vs random control','Écart au témoin aléatoire')}]"/>
  <div class="patch-row" v-for="(row,i) in series" :key="row.key">
   <strong v-if="i%2===0"><span v-if="row.count>1">{{t('联合','Joint','Ensemble')}} · </span>{{row.sites}}</strong>
   <small>{{row.label}}</small>
   <div class="track">
    <i v-if="Number.isFinite(row.delta)" :class="{negative:row.delta<0}" :style="{left:50+Math.min(0,position(row.delta))+'%',width:Math.abs(position(row.delta))+'%'}"/>
    <em v-if="row.control!=null&&Number.isFinite(row.control)" :style="{left:50+position(row.control)+'%'}" :title="signed(row.control)"/>
   </div>
   <b :title="String(row.delta)">{{Number.isFinite(row.delta)?signed(row.delta):'—'}}</b>
  </div>
  <p v-if="display==='benefit'">{{t('正向以扰动输入为参照，反向以原始输入为参照。正值表示损失下降，负值表示损失增加。深色短线为等范随机对照。','Restoration uses perturbed inputs as reference, reverse uses original inputs. Positive means lower loss. Dark ticks show the norm-matched random control.','Référence perturbée pour restaurer, originale pour inverser. Un gain positif indique une baisse de perte. Traits foncés pour le témoin aléatoire de même norme.')}}</p>
  <p v-else>{{t('相对优势为随机对照损失减去替换后损失。这些探查只描述当前拟合批次。','Advantage is control loss minus patched loss, on this fit batch only.','Écart entre perte du témoin et perte après substitution, sur ce lot uniquement.')}}</p>
  <details>
   <summary>{{t('核对替换幅度和损失','Inspect changes and losses','Vérifier les amplitudes et pertes')}}</summary>
   <div class="raw" v-for="row in series" :key="row.key">
    <small>{{row.sites}} · {{row.label}}</small>
    <span>RMS {{decimal(row.arm.shift_rms)}}</span>
    <span>{{t('替换','Patch','Substitution')}} {{decimal(row.arm.loss)}}</span>
    <span>{{t('对照','Control','Témoin')}} {{decimal(row.arm.control_loss)}}</span>
   </div>
  </details>
 </section>
</template>
<style scoped>
.patch-evidence{--tone:var(--accent);margin:16px 0 12px;padding:18px;border-radius:12px;border:1px solid var(--line);font-size:13px;overflow-wrap:anywhere;background:white}
header,.inputs,.raw{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
header{font-size:15px}
header small{margin-left:auto}
header .anticon{color:var(--tone)}
.inputs{gap:8px 22px;padding:12px 0}
.inputs b{margin-left:4px}
p,small,.inputs{font-size:13px;color:var(--muted)}
p{font-size:12px;margin-top:12px}
.patch-row{display:grid;grid-template-columns:minmax(74px,auto) minmax(62px,1fr) minmax(75px,auto);align-items:center;gap:6px 12px;padding:2px 0}
.patch-row strong{grid-column:1/-1;margin-top:11px;font-size:13px}
.track{position:relative;border-radius:4px;background:#eff3f8;height:10px}
.track:before,.track em,.track i{position:absolute}
.track:before{content:'';top:-3px;bottom:-3px;left:50%;border-left:1px solid #afbed0}
.track i{top:0;bottom:0;border-radius:3px;background:#169484}
.track i.negative{background:#d68755}
.track em{width:3px;height:14px;top:-2px;background:#2d445e;border-radius:2px}
.patch-row b{text-align:right;font-variant-numeric:tabular-nums}
details{border-top:1px solid var(--line);margin-top:12px;padding-top:10px}
summary{color:var(--tint);cursor:pointer}
.raw{padding:6px 0;justify-content:space-between;border-top:1px solid var(--line);font-size:12px}
</style>
