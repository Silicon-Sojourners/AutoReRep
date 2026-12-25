<script setup lang="ts">
import {computed,ref} from 'vue'
import {Segmented} from 'ant-design-vue'
import {DotChartOutlined,FundOutlined,LineChartOutlined,NodeIndexOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {decimal,measure,signed} from './model'
import {orderedSignals,percent,type FitSignals} from './inquiry'
import {lossPath} from './sandbox'
const props=defineProps<{data:FitSignals,curve?:number[],site?:string}>()
const by=ref<'execution'|'rank'|'gradient'>('execution')
const selected=ref('')
const errors=computed(()=>props.data.errors)
const history=computed(()=>props.data.dynamics)
const rows=computed(()=>orderedSignals(props.data.layers,by.value))
const selectedRow=computed(()=>rows.value.find(l=>l.name===(selected.value||props.site))||rows.value[0])
const path=computed(()=>props.curve?.length===history.value.epochs?lossPath(props.curve):'')
const signedValue=(n?:number|null)=>n!=null&&Number.isFinite(n)?signed(n):'—'
const extra=computed(()=>{
 const s=errors.value
 return [
  [t('错误率','Error rate','Taux d’erreur'),percent(s.error_rate)],
  [t('平均置信度 − 准确率','Confidence − accuracy','Confiance − exactitude'),signedValue(s.confidence_gap)],
  [t('平均预测偏差','Mean bias','Biais moyen'),signedValue(s.bias)],
  [t('目标均值','Mean target','Moyenne cible'),decimal(s.target_mean)],
  [t('输入与目标 MSE','Input vs target MSE','EQM entrée-cible'),decimal(s.input_mse)],
  [t('输出与输入 RMS','Output vs input RMS','RMS sortie-entrée'),decimal(s.output_input_rms)]
 ].filter(r=>r[1]!=='—')
})
</script>
<template>
 <div class="sense">
  <header>
   <div>
    <h3><FundOutlined/>{{t('原模型病因探查','Baseline diagnostics','Diagnostic du modèle initial')}}</h3>
    <p>{{t('训练后在拟合区内部训练子集上测量。仅用于提出假设。','Measured on training rows after fitting. Exploratory only.','Mesures après entraînement sur le sous-ensemble d’apprentissage. Exploration uniquement.')}}</p>
   </div>
   <div class="metadata">
    <b>n = {{data.rows}}</b>
    <span>{{data.target==='input'?t('以输入为目标','Input as target','Cible égale à l’entrée'):t('原工程目标','Project target','Cible du projet')}}</span>
   </div>
  </header>
  <div class="grid">
   <div class="layers">
    <div class="tools">
     <h3><DotChartOutlined/>{{t('表征谱与梯度','Spectrum and gradients','Spectre et gradients')}}</h3>
     <Segmented v-if="rows.length>1" size="small" v-model:value="by" :options="[
      {value:'execution',label:t('层序','Layer order','Ordre')},
      {value:'rank',label:t('秩比 ↑','Rank ↑','Rang ↑')},
      {value:'gradient',label:t('梯度 ↓','Gradient ↓','Gradient ↓')}]"/>
    </div>
    <section class="readings">
     <div><small>{{t('原模型损失','Base loss','Perte de base')}}</small><b>{{decimal(data.loss)}}</b></div>
     <div><small>{{t('参数梯度范数','Parameter grad. norm','Norme du gradient')}}</small><b>{{decimal(data.gradient_norm)}}</b></div>
     <div><small>{{t('有观测的层','Measured layers','Couches mesurées')}}</small><b>{{rows.length}}</b></div>
    </section>
    <div class="table" v-if="rows.length">
     <div class="columns">
      <span>{{t('模型层','Layer','Couche')}}</span><span>{{t('有效秩 / 上限','Rank / ceiling','Rang / plafond')}}</span>
      <span>{{t('首成分','Top share','Part 1')}}</span><span>{{t('梯度 RMS','Grad. RMS','RMS du grad.')}}</span>
     </div>
     <button class="columns" v-for="l in rows" :key="l.index" :aria-pressed="l.index===selectedRow?.index" @click="selected=l.name">
      <span class="clip" :title="l.name"><NodeIndexOutlined v-if="l.name===site"/> {{l.name}}</span>
      <span class="bar"><i v-if="l.ratio!=null" :style="{width:percent(l.ratio)}"/><b>{{percent(l.ratio)}}</b></span>
      <span>{{percent(l.top_share)}}</span><span>{{decimal(l.gradient_rms)}}</span>
     </button>
    </div>
    <p v-if="site&&!rows.some(r=>r.name===site)">{{t('当前干预位置未单独测量。以下选中层为其他观测。','The intervention site was not measured. The selected layer is another observation.','Site d’intervention non mesuré. La couche sélectionnée est une autre observation.')}}</p>
    <div class="layer" v-if="selectedRow">
     <div class="tools"><strong>{{selectedRow.name}}</strong><small>{{selectedRow.shape.join(' × ')}}</small></div>
     <div class="focus">
      <span>{{t('有效秩','Effective rank','Rang effectif')}} <b>{{decimal(selectedRow.effective_rank)}} / {{decimal(selectedRow.rank_ceiling)}}</b></span>
      <span>{{t('零值占比','Zero share','Valeurs nulles')}} <b>{{percent(selectedRow.zero_share)}}</b></span>
      <span>{{t('缩放导数','Scale derivative','Dérivée d’échelle')}} <b>{{signedValue(selectedRow.scale_derivative)}}</b></span>
     </div>
     <p v-if="selectedRow.scale_derivative!=null">
      {{selectedRow.scale_derivative===0?t('在这一批样本上，等比缩放该层的一阶响应为零。','Uniform scaling has a zero first-order response on this batch.','La réponse au premier ordre est nulle sur ce lot.'):
       selectedRow.scale_derivative>0?t('一阶局部预测为略微缩小这层输出可降低当前损失。','A slight decrease in layer output scale may lower the current loss to first order.','Une légère réduction de l’échelle peut diminuer la perte au premier ordre.'):
        t('一阶局部预测为略微放大这层输出可降低当前损失。','A slight increase in layer output scale may lower the current loss to first order.','Une légère augmentation de l’échelle peut diminuer la perte au premier ordre.')}}
      {{t('有限改动及重训的效果仍需检验。','Finite changes and retraining still require testing.','Les changements finis et le réentraînement restent à vérifier.')}}
     </p>
    </div>
    <details><summary>{{t('指标如何计算','Metric definitions','Définition des mesures')}}</summary>
     <p>{{t('有效秩取中心化表征谱归一化后熵的指数。上限为样本数减一与单样本维数的较小值。首成分表示最大特征值在总谱中的占比。','Effective rank is the exponential entropy of the normalized centered spectrum. Its ceiling is min(n−1, dimension). Top share is the largest eigenvalue’s proportion.','Le rang effectif est l’exponentielle de l’entropie du spectre centré normalisé. Plafond de min(n−1, dimension). Part de la première valeur propre dans le spectre.')}}</p>
     <p>{{t('梯度 RMS 为原损失对该层输出梯度的均方根。缩放导数为梯度与输出的内积，各层单位和尺度不同。','RMS is computed over loss gradients with respect to layer outputs. The scale derivative is their dot product with the output. Layer scales vary.','RMS du gradient de perte par rapport aux sorties. La dérivée d’échelle est son produit scalaire avec la sortie. Les échelles varient entre couches.')}}</p>
    </details>
   </div>
   <aside>
    <h3><FundOutlined/>{{t('样本误差','Sample errors','Erreurs par exemple')}}</h3>
    <p>{{measure(errors.metric)}} · {{t('按样本统计','Per example','Par exemple')}}</p>
    <div class="readings">
     <div><small>{{t('中位数','Median','Médiane')}}</small><b>{{decimal(errors.median)}}</b></div>
     <div><small>{{t('均值','Mean','Moyenne')}}</small><b>{{decimal(errors.mean)}}</b></div>
     <div><small>P90</small><b>{{decimal(errors.p90)}}</b></div>
    </div>
    <div v-if="errors.tail_share!=null" class="tail">
     <span>{{t('误差最高的','Worst','Pires')}} {{Math.ceil(data.rows/10)}} {{t('例占总损失','rows · loss share','exemples · part de perte')}}</span>
     <strong>{{percent(errors.tail_share)}}</strong>
     <i><b :style="{width:percent(errors.tail_share)}"/></i>
    </div>
    <div v-for="[label,value] in extra" :key="label" class="pair"><span>{{label}}</span><b>{{value}}</b></div>
    <div class="history">
     <h3><LineChartOutlined/>{{t('训练动力学','Training dynamics','Dynamique d’apprentissage')}}</h3>
     <p>{{history.epochs}} {{t('轮','epochs','époques')}} · {{history.steps}} {{t('次更新','updates','mises à jour')}}</p>
     <svg v-if="path" viewBox="0 0 300 48" preserveAspectRatio="none" role="img" :aria-label="t('每轮训练损失','Training loss by epoch','Perte par époque')">
      <path :d="path" stroke="var(--accent)" vector-effect="non-scaling-stroke" stroke-width="2.6" fill="none"/>
     </svg>
     <div class="pair"><span>{{t('首轮至末轮','First to last','Début et fin')}}</span><b>{{decimal(history.first)}} → {{decimal(history.last)}}</b></div>
     <div class="pair"><span>{{t('训练损失最小值','Lowest train loss','Perte minimale')}}</span><b>{{decimal(history.best)}} <small v-if="history.best_epoch!=null">· {{t('轮次','Epoch','Époque')}} {{history.best_epoch}}</small></b></div>
     <div class="pair"><span>{{t('末段平均变化','Mean tail change','Variation finale')}}</span><b>{{signedValue(history.tail_slope)}}</b></div>
     <p>{{t('末段统计最后至多三轮的训练损失变化。','Tail change uses the final three epochs at most.','Variation calculée sur les trois dernières époques au plus.')}}</p>
    </div>
   </aside>
  </div>
 </div>
</template>
<style scoped>
.sense{container:signals / inline-size;min-width:0;overflow-wrap:anywhere;font-variant-numeric:tabular-nums;--gutter:clamp(15px,1.45vw,26px)}
header,.tools,.pair,.focus,.metadata,.tail{display:flex;align-items:center;justify-content:space-between;gap:7px 13px;flex-wrap:wrap}
header,.layers,aside{padding:var(--gutter)}
header{border-bottom:1px solid var(--line);background:linear-gradient(100deg,white,var(--soft))}
.sense h3{font-size:16px}
.sense h3 .anticon{color:var(--accent)}
.sense p,.sense small,.pair,.tail,.focus,.metadata{font-size:13px;color:var(--muted);line-height:1.6}
.sense p{margin:5px 0 0}
.metadata b{font-size:15px;color:var(--tint)}
.grid{display:grid;grid-template-columns:minmax(0,1.82fr) minmax(310px,1fr);align-items:stretch}
aside{border-left:1px solid var(--line);background:#fbfcff}
.readings{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:14px 0 16px}
.readings b{display:block;font-size:clamp(16px,1.22vw,20px);letter-spacing:-.025em}
.table{max-height:310px;overflow:auto}
.columns{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(94px,1fr) minmax(65px,.6fr) minmax(83px,.7fr);gap:10px;align-items:center;padding:9px 8px;font-size:13px;width:100%;text-align:right}
.columns span:first-child{text-align:left}
.table>div{position:sticky;top:0;z-index:1;background:var(--canvas);color:var(--muted)}
.table>button{border-bottom:1px solid var(--line)}
.table>button:hover,.table>button[aria-pressed=true]{background:var(--soft);color:var(--tint)}
.bar{display:block;position:relative;background:#eff3fa;isolation:isolate;border-radius:4px;overflow:hidden;padding-right:6px}
.bar b{font-weight:550}
.bar i{position:absolute;left:0;top:0;bottom:0;background:color-mix(in srgb,var(--accent) 22%,white);z-index:-1}
.tail{margin-bottom:12px}
.tail i,.tail b{display:block;width:100%;height:10px;border-radius:4px;background:#e7edf4}
.tail b{background:#078d8a}
.pair{padding:6px 0}
.history{border-top:1px solid var(--line);padding-top:18px;margin-top:16px}
.history svg{width:100%;height:90px;display:block;margin:14px 0;background:linear-gradient(to bottom,#e7edf5 1px,transparent 1px) center / 100% 33%}
.layer{background:var(--canvas);border-radius:9px;padding:14px 16px;margin-top:14px}
.focus{justify-content:flex-start;margin-top:7px}
.focus b{margin-left:4px}
details{font-size:13px;color:var(--accent);padding-top:12px}
@container signals (max-width:850px){.grid{grid-template-columns:minmax(0,1fr)}aside{border:0;border-top:1px solid var(--line)}.columns{min-width:420px}}
</style>
