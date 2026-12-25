<script setup lang="ts">
import {computed} from 'vue'
import Article from '../components/Article.vue'
import CalibrationScores from './CalibrationScores.vue'
import NativeMetrics from './NativeMetrics.vue'
import {BarChartOutlined,CheckCircleFilled,InfoCircleFilled,LineChartOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {decimal,intervalScale,measure,scoreName,signed,type Trial} from './model'
const props=defineProps<{trial:Trial,full?:boolean,metricsSeparate?:boolean}>()
const a=computed(()=>props.trial.audit)
const rows=computed(()=>{
 const scores=a.value?.scores
 if(!scores)return []
 return (['candidate','baseline','control','reference'] as const)
  .filter(key=>Number.isFinite(scores[key])).map(key=>({key,value:scores[key]}))
})
const maximum=computed(()=>Math.max(...rows.value.map(row=>row.value))||1)
const place=computed(()=>intervalScale(a.value?.comparisons||[]))
</script>
<template>
 <section v-if="a" class="ol-scores">
  <template v-if="rows.length">
   <div class="row">
    <h3><BarChartOutlined/>{{measure(a.metric)}}</h3>
    <span class="small-note">{{a.higher_is_better?t('越高越好','Higher is better','Plus élevé préférable'):t('越低越好','Lower is better','Minimum souhaité')}}</span>
    <div class="grow"/>
    <span class="small-note" v-if="a.n">n = {{a.n}}</span>
   </div>
   <CalibrationScores v-if="a.top1" :audit="a" full/>
   <template v-else>
   <div class="ol-bar-row" v-for="row in rows" :key="row.key" :class="row.key">
    <span>{{scoreName(row.key)}}</span>
    <div><i :style="{width:row.value/maximum*100+'%'}"/></div>
    <strong :title="String(row.value)">{{decimal(row.value)}}</strong>
   </div>
   </template>
   <p class="ol-hint" v-if="a.reference">{{scoreName('reference')}} · {{a.reference}}</p>
  </template>
  <section v-if="a.comparisons?.length" class="ol-interval">
   <h3><LineChartOutlined/>{{t('候选相对各对照的优势','Gain against each comparator','Gain sur chaque témoin')}}</h3>
   <p>{{t('正值代表候选更好。圆点为观测差值，横线为联合区间。','Positive favors the candidate. Dots show observed differences, bars show simultaneous intervals.','Une valeur positive favorise le candidat. Les points indiquent les écarts et les barres les intervalles conjoints.')}}</p>
   <div class="ol-band" v-for="c of a.comparisons" :key="c.against">
    <span>{{scoreName(c.against)}}</span>
    <div class="ol-range" :class="{above:c.low>trial.plan.margin,below:c.high<trial.plan.margin}">
      <i :style="{left:place(c.low),right:place(-c.high)}"/><b :style="{left:place(c.delta)}"/>
    </div>
    <div class="ol-values">
     <strong>{{signed(c.delta)}}</strong>
     <small>[{{decimal(c.low)}}, {{decimal(c.high)}}]</small>
    </div>
   </div>
   <p class="ol-key"><span>{{t('中线为零','Center line = 0','Axe central = 0')}}</span><span>{{t('预设下界要求','Required lower bound','Borne inférieure requise')}} &gt; {{decimal(trial.plan.margin)}}</span></p>
   <details v-if="full&&a.comparisons.every(c=>c.raw_low!=null&&c.raw_high!=null)">
    <summary>{{t('查看校正前区间','View unadjusted intervals','Intervalles avant correction')}}</summary>
    <p>{{t('仅供参考，判定采用联合区间。','For reference only. Decisions use joint intervals.','À titre indicatif. Décision selon les intervalles conjoints.')}} <template v-if="a.bootstrap">Bootstrap × {{a.bootstrap}}</template></p>
    <div v-for="c in a.comparisons" :key="c.against" class="ol-raw"><span>{{scoreName(c.against)}}</span>[{{decimal(c.raw_low)}}, {{decimal(c.raw_high)}}]</div>
   </details>
  </section>
  <NativeMetrics v-if="full&&!metricsSeparate" :audit="a"/>
  <section v-if="full&&a.checks?.length" class="ol-checks">
   <h3>{{t('逐项复核','Independent checks','Contrôles indépendants')}}</h3>
   <div v-for="check of a.checks" :key="check.name">
    <CheckCircleFilled v-if="check.passed"/><InfoCircleFilled v-else/>
    <div><b>{{check.name}} · {{check.passed?t('通过','Passed','Réussi'):t('未通过','Not passed','Non validé')}}</b><Article :content="check.detail"/></div>
   </div>
  </section>
 </section>
</template>
<style scoped>
.ol-scores .row{flex-wrap:wrap}
.ol-scores h3{font-size:15px}
.ol-bar-row,.ol-band{display:grid;grid-template-columns:minmax(72px,23%) 1fr minmax(78px,auto);align-items:center;gap:12px;min-height:34px;font-size:13px;color:var(--text)}
.ol-bar-row>div{background:#f0f3f8;height:11px;border-radius:4px;overflow:hidden}
.ol-bar-row i{display:block;height:100%;background:#819abe;border-radius:4px}
.ol-bar-row.candidate i{background:var(--accent)}
.ol-bar-row.candidate strong,.ol-bar-row.candidate{color:var(--accent);font-weight:600}
.ol-bar-row.control i{background:#a2b3cb}
.ol-bar-row.reference i{background:#c5cedc}
.ol-bar-row strong{text-align:right;font-variant-numeric:tabular-nums}
.ol-scores .row+.ol-bar-row{margin-top:12px}
.ol-interval,.ol-checks{padding-top:19px;border-top:1px solid var(--line);margin-top:19px}
.ol-interval p,.ol-checks .kb-article,.ol-scores .ol-hint{font-size:13px;color:var(--muted);margin:6px 0 10px}
.ol-band{grid-template-columns:minmax(72px,23%) 1fr minmax(145px,auto);gap:8px}
.ol-range{position:relative;height:100%;min-height:52px;--ci:#8799b6}
.ol-range:before{content:"";position:absolute;top:0;bottom:0;width:1px;background:#d1d9e5;left:50%}
.ol-range.above{--ci:#078d74}.ol-range.below{--ci:#d1624b}
.ol-range i,.ol-range b{position:absolute;top:50%;border-radius:4px;background:var(--ci);transform:translateY(-50%);height:5px;opacity:.58}
.ol-range b{opacity:1;border-radius:50%;height:12px;width:12px;transform:translate(-50%,-50%);border:1.8px solid white}
.ol-values{text-align:right;font-variant-numeric:tabular-nums}
.ol-values small{display:block;font-size:12px;color:var(--muted)}
.ol-raw{display:flex;justify-content:space-between;gap:8px;font-size:13px;line-height:1.8;font-variant-numeric:tabular-nums}
.ol-interval .ol-key{font-size:12px;display:flex;flex-wrap:wrap;justify-content:space-between;gap:6px;margin-bottom:0}
.ol-checks>div{display:flex;gap:10px;align-items:flex-start;margin-top:13px;line-height:1.6}
.ol-checks .anticon{margin-top:4px;color:#008267}
.ol-checks .anticon-info-circle{color:#bd7915}
.ol-checks p{margin:3px 0 0}
@media(max-width:1300px){.ol-band{grid-template-columns:minmax(54px,22%) 1fr minmax(120px,auto)}.ol-values small{font-size:11px}}
</style>
