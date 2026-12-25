<script setup lang="ts">
import {computed} from 'vue'
import {ArrowRightOutlined,CheckOutlined} from '@ant-design/icons-vue'
import type {Run} from '../api'
import {comparisons,colors} from './graph'
import {t} from '../i18n'

const props=defineProps<{run:Run}>()
defineEmits<{focus:[id:string]}>()
const stats=computed(()=>comparisons(props.run))
const position=(v:number)=>(50+46*v/stats.value.radius)+'%'
const extent=computed(()=>Number(stats.value.radius.toPrecision(3)))
const signed=(v:number)=>(v>0?'+':'')+v.toFixed(4)
const interval=(m:{low:number;high:number})=>'['+signed(m.low)+', '+signed(m.high)+']'
</script>

<template>
 <section class="ev-comparison">
  <header>
   <h4>{{t('诊断集 · 较同维基线的交叉熵优势','Diagnostic set · Cross-entropy gain vs matched baseline','Diagnostic · Gain d’entropie croisée à dimension égale')}}</h4>
   <p>{{t('点为均值，横线为配对自助法 95% 区间。正值表示主方法的交叉熵较低。','Dots show means with paired 95% bootstrap intervals. Positive values favor the method.','Moyenne et intervalle bootstrap apparié à 95 %. Une valeur positive favorise la méthode.')}}</p>
  </header>
  <div class="plot">
   <div class="columns labels">
    <span>{{t('轮次','Round','Tour')}}</span>
    <span>{{t('主方法','Method','Méthode')}}</span>
    <span>{{t('保留维度','Dimensions','Dimensions')}}</span>
    <span>{{t('准确率','Accuracy','Exactitude')}}</span>
    <span class="ticks"><i>−{{extent}}</i><i>0</i><i>+{{extent}}</i></span>
    <span>{{t('差值','Gain','Gain')}} · nat</span>
    <span>{{t('95% 区间','95% interval','IC à 95 %')}}</span>
    <span>{{t('独立审计','Audit','Audit')}}</span>
   </div>
   <button class="columns entry" v-for="row in stats.rows" :key="row.id" :class="{'chosen':row.selected}"
     :title="row.interval?signed(row.interval.delta)+' nat · 95% '+interval(row.interval):row.verdict" @click="$emit('focus',row.id)">
    <span class="id">{{row.id}} <CheckOutlined v-if="row.selected" :aria-label="t('选中','Selected','Retenu')"/></span>
    <b>{{row.name}}</b>
    <span>{{row.rank}}</span>
    <span>{{row.accuracy!=null?row.accuracy.toFixed(2)+'%':'—'}}</span>
    <span class="range" aria-hidden="true">
     <template v-if="row.interval">
      <i :style="{left:position(row.interval.low),right:position(-row.interval.high)}"/>
      <em :style="{left:position(row.interval.delta)}"/>
     </template>
    </span>
    <span class="gain">{{row.interval?signed(row.interval.delta):'—'}}</span>
    <span class="ci">{{row.interval?interval(row.interval):'—'}}</span>
    <span class="outcome"><i :style="{background:colors[row.tone]}"/>{{row.verdict}}</span>
    <ArrowRightOutlined/>
   </button>
  </div>
 </section>
</template>

<style scoped>
.ev-comparison{min-height:0;width:100%;max-height:inherit;display:flex;flex-direction:column;background:white;cursor:auto;user-select:text;touch-action:auto}
header{padding:16px 24px 14px;display:flex;gap:4px;flex-direction:column}
header h4{font-size:15px;font-weight:600;line-height:1.5;margin:0;color:var(--ink)}
header p{font-size:13px;color:var(--muted);line-height:1.65}
.plot{overflow:auto;flex:1;min-height:0}
.columns{display:grid;min-width:820px;grid-template-columns:minmax(48px,.62fr) minmax(105px,1.34fr) minmax(78px,.93fr) minmax(70px,.92fr) minmax(138px,4fr) minmax(72px,.92fr) minmax(145px,1.52fr) minmax(80px,1.04fr) 16px;
 align-items:center;column-gap:14px;padding-inline:24px;width:100%;font-size:14px;color:#455a79;line-height:1.45}
.labels{background:#f5f8fd;padding-block:9px;position:sticky;top:0;z-index:1;font-size:12px;color:var(--muted)}
.ticks{position:relative;height:18px}
.ticks i{position:absolute;font-style:normal;transform:translateX(-50%);font-size:12px}
.ticks i:first-child{left:4%}
.ticks i:nth-child(2){left:50%}
.ticks i:last-child{left:96%}
.entry{border-bottom:1px solid #edf1f7;min-height:40px;line-height:1.55}
.entry.chosen{background:color-mix(in srgb,var(--soft) 62%,white)}
.entry:focus-visible{outline-offset:-2px}
.entry:hover{background:var(--soft)}
.id{font-weight:600;color:var(--tint)}
.entry b{font-weight:500;color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.range{position:relative;height:100%;background:linear-gradient(90deg,transparent calc(50% - .75px),#9cb0c9 calc(50% - .75px),#9cb0c9 calc(50% + .75px),transparent calc(50% + .75px))}
.range i,.range em{display:block;position:absolute;background:var(--accent);border-radius:6px;top:50%;transform:translateY(-50%)}
.range i{height:5px;opacity:.48;min-width:1px}
.range em{width:9px;height:9px;transform:translate(-50%,-50%);box-shadow:0 0 0 1px white}
.gain{font-weight:500}
.ci{font-size:13px;letter-spacing:0;color:#526a8a;white-space:nowrap}
.outcome{display:flex;align-items:center;gap:7px;white-space:nowrap;font-size:13px}
.outcome i{width:8px;height:8px;border-radius:50%}
.entry>.anticon{color:#7b91ad}
.entry:hover>.anticon{color:var(--accent)}
@media(max-width:1350px){
 .columns{grid-template-columns:48px 102px 77px 72px minmax(100px,1fr) 72px 135px 82px 14px;column-gap:10px;padding-inline:16px}
 .entry{font-size:13px}
 .ci{font-size:12px}
}
</style>
