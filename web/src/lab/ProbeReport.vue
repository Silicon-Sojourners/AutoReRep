<script setup lang="ts">
import {computed,ref} from 'vue'
import {AimOutlined,ArrowRightOutlined,CodeOutlined,ExperimentOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {decimal,signed,type Plan} from './model'
import {actionLabel,armLabel,armReadings,predictionLabel,type Inquiry} from './inquiry'
import Article from '../components/Article.vue'
import PythonSource from './PythonSource.vue'
import ProbeTransfer from './ProbeTransfer.vue'

const props=defineProps<{inquiry:Inquiry,trial:string,plan?:Plan}>()
const emit=defineEmits<{knowledge:[id:string]}>()
const attempts=computed(()=>[...props.inquiry.history??[],props.inquiry])
const index=ref<number>()
const active=computed(()=>index.value??attempts.value.length-1)
const q=computed(()=>attempts.value[active.value]??props.inquiry)
const measured=computed(()=>q.value.measurements)
const witness=computed(()=>active.value===attempts.value.length-1?props.plan?.synthetic_check:undefined)
const rows=computed(()=>armReadings(q.value))
const max=computed(()=>Math.max(0,...rows.value.map(r=>Math.abs(r.benefit)))||1)
function bar(value:number){
 const extent=49*Math.abs(value)/max.value
 return {left:(value<0?50-extent:50)+'%',width:extent+'%'}
}
const sign=(value:number|null)=>value!=null&&Number.isFinite(value)?signed(value):'—'
</script>
<template>
 <div class="micro">
  <header>
   <h3><ExperimentOutlined/>{{t('机制预测与实测','Prediction vs. observation','Prédiction et observation')}} · {{trial}}</h3>
   <span class="status" :class="q.verdict">{{predictionLabel(q)}}</span>
  </header>
  <p class="scope">{{t('仅在原模型拟合区做探索，不计入独立诊断或留出验证。','Fit-only exploration. Excluded from diagnostic and holdout scores.','Exploration sur données d’apprentissage, exclue du diagnostic et de la validation.')}}</p>
  <nav v-if="attempts.length>1" :aria-label="t('探查版本','Probe versions','Versions de sondage')">
   <button v-for="(v,i) in attempts" :key="i" :aria-pressed="i===active" @click="index=i">
    {{i+1}} · {{actionLabel(v)}}
   </button>
  </nav>
  <section :key="active">
   <p class="location" v-if="measured?.site||q.site">
    <code>{{measured?.site||q.site}}</code>
    <span v-if="measured?.rows">n = {{measured.rows}}</span>
    <span v-if="measured?.target">{{measured.target==='input'?t('输入自重建','Self-reconstruction','Auto-reconstruction'):t('原工程目标','Project target','Cible du projet')}}</span>
    <span v-if="measured?.baseline_loss!=null">{{t('原损失','Base loss','Perte de base')}} <b>{{decimal(measured.baseline_loss)}}</b></span>
   </p>
   <details v-if="active!==attempts.length-1" class="prior">
    <summary>{{t('这次早期探查的病因假设与依据','Hypothesis for this earlier probe','Hypothèse de cette version antérieure')}}</summary>
    <Article :content="q.diagnosis"/>
    <Article v-for="(line,i) in q.evidence" :key="i" :content="line"/>
    <h4>{{t('竞争解释','Rival hypothesis','Alternative')}}</h4><Article :content="q.alternative"/>
    <h4>{{t('证伪条件','Falsifier','Réfutation')}}</h4><Article :content="q.falsifier"/>
   </details>
   <div class="premise">
    <h4><AimOutlined/> {{t('测量前预测','Prior prediction','Prédiction préalable')}} <span v-if="q.expected&&!q.no_probe">{{t('预期最优','Best expected','Meilleur attendu')}} · {{armLabel(q.expected,q)}}</span></h4>
    <Article :content="q.prediction"/>
   </div>
   <template v-if="rows.length">
    <div class="benefits">
     <div class="key"><span>{{t('处理','Arm','Variante')}}</span><span>{{t('相对原模型的优势','Gain vs. baseline','Gain sur le modèle initial')}}</span><span>Δ</span></div>
     <div v-for="r in rows" :key="r.key" class="arm" :class="{expected:r.predicted}">
      <b>{{r.name}} <AimOutlined v-if="r.predicted" :title="t('预期最佳','Predicted best','Meilleure prédite')"/></b>
      <span class="meter"><i :style="bar(r.benefit)" :class="{negative:r.benefit<0}"/></span>
      <strong>{{signed(r.benefit)}}</strong>
     </div>
    </div>
    <p class="scope">{{t('Δ = 原损失 − 处理后损失。正值表示这一批上的损失下降。探针只改变激活，对梯度或训练目标的作用属于近似。','Δ = original minus modified loss. Positive values mean a lower loss on this batch. The activation probe can only approximate gradient or objective changes.','Δ = perte initiale moins perte modifiée. Un gain positif indique une baisse sur ce lot. Le test sur activations ne fait qu’approcher les changements de gradient ou d’objectif.')}}</p>
   </template>
   <p class="error" v-if="q.error">{{q.error}}</p>
   <p v-if="!q.no_probe&&!rows.length&&!q.probe_code" class="warning">{{t('未保存可执行探针，没有可比较的实测值。','No executable probe saved. No measured values to compare.','Aucun code de sondage enregistré, aucune mesure à comparer.')}}</p>
   <ProbeTransfer v-if="plan&&active===attempts.length-1" :inquiry="q" :plan="plan"/>
   <p class="warning" v-else-if="active!==attempts.length-1">{{t('早期探查，仅供追溯。','Earlier probe, for reference only.','Ancien sondage, pour mémoire.')}}</p>
   <details v-if="witness" :open="!!witness.issue">
    <summary>{{t('前提验算 · 合成张量','Premise check · synthetic tensors','Vérification · tenseurs synthétiques')}} · {{witness.shape.join(' × ')}}</summary>
    <p class="scope">{{t('每行按顺序循环填入给定数列。仅验证前提能否被推翻，真实模型须另测。','Repeat each pattern within a row. This tests falsifiability only. The model is checked separately.','Chaque motif est répété sur une ligne. Ce test porte sur la réfutabilité. Le modèle est évalué séparément.')}}</p>
    <p>{{plan?.probe}} <code>{{plan?.operator}} {{plan?.threshold}}</code></p>
    <div class="table-wrap"><table>
     <thead><tr><th>{{t('构造','Pattern','Motif')}}</th><th>{{t('序列','Values','Valeurs')}}</th><th>{{t('实算值','Measured','Mesure')}}</th></tr></thead>
     <tbody>
      <tr><td>{{t('正例','Example','Exemple')}}</td><td>{{witness.example.join(', ')}}</td><td>{{witness.example_value??'—'}}</td></tr>
      <tr><td>{{t('反例','Counterexample','Contre-exemple')}}</td><td>{{witness.counterexample.join(', ')}}</td><td>{{witness.counterexample_value??'—'}}</td></tr>
     </tbody>
    </table></div>
    <p class="error" v-if="witness.issue">{{witness.issue}}</p>
   </details>
   <div class="revision" v-if="q.revision"><b>{{t('Agent 判断','Agent decision','Décision de l’agent')}} · {{actionLabel(q)}}</b>
    <Article :content="q.revision"/>
   </div>
   <details v-if="q.contributions?.length">
    <summary>{{t('探查来源与对照','Probe sources & ablations','Sources du sondage')}} · {{q.contributions.length}}</summary>
    <div v-for="(u,i) in q.contributions" :key="u.unit_id" class="source">
     <button @click="emit('knowledge',u.unit_id)">{{String.fromCharCode(65+i)}} · {{u.unit_id}}</button>
     <ArrowRightOutlined/>
     <button @click="emit('knowledge',u.method_id)">{{u.method_title||u.method_id}}</button>
     <Article :content="u.role"/>
    </div>
    <h4>{{t('推导','Derivation','Dérivation')}}</h4><Article :content="q.synthesis"/>
    <h4>{{t('对照设计','Control','Témoin')}}</h4><Article :content="q.control"/>
   </details>
   <details v-if="rows.length">
    <summary>{{t('分臂数值与局部响应','Arm values & local response','Mesures et réponse locale')}}</summary>
    <div class="table-wrap">
     <table><thead><tr>
      <th>{{t('处理','Arm','Variante')}}</th><th>{{t('损失','Loss','Perte')}}</th>
      <th>{{t('一阶优势','1st-order gain','Gain au 1ᵉʳ ordre')}}</th>
      <th>{{t('相对改动','Rel. shift','Écart relatif')}}</th>
      <th>{{t('输出 RMS','Output RMS','RMS de sortie')}}</th>
      <th v-if="measured?.separation">{{t('与主臂差异','Gap vs. main','Écart au bras principal')}}</th>
      <th>{{t('两半样本优势','Split gains','Gains par moitié')}}</th>
     </tr></thead><tbody>
      <tr v-for="r in rows" :key="r.key"><td>{{r.name}}</td><td>{{decimal(r.loss)}}</td>
       <td>{{sign(r.first_order_benefit)}}</td><td>{{decimal(r.relative_shift)}}</td><td>{{decimal(r.output_rms)}}</td>
       <td v-if="measured?.separation">{{decimal(measured.separation[r.key])}}</td>
       <td>{{r.half_benefits?.map(sign).join(' / ')||'—'}}</td></tr>
     </tbody></table>
    </div>
    <p class="scope">{{t('一阶优势由原损失梯度推算。相对改动是激活变化范数与原范数之比。两半样本分别计算损失差。','First-order gain uses the baseline loss gradient. Relative shift is the activation change norm divided by its original norm. Gains are recomputed on each half.','Le gain au premier ordre utilise le gradient initial. L’écart relatif est le rapport des normes de variation et d’activation. Les gains sont recalculés par moitié.')}}</p>
    <p class="scope" v-if="measured?.separation">{{t('与主臂的差异为两个输出之差的均方根。','The gap is the RMS difference between outputs.','Écart quadratique moyen entre sorties.')}}</p>
    <p class="scope" v-if="measured?.baseline_halves">{{t('两半原损失','Base losses by half','Pertes initiales par moitié')}} · {{measured.baseline_halves.map(decimal).join(' / ')}}</p>
    <p class="location" v-if="measured?.replay_steps!=null">
     <span>{{t('原训练回放','Baseline replay','Répétition initiale')}} · {{measured.replay_steps}} {{t('步','steps','pas')}}</span>
     <span v-if="measured.peak_mb!=null">{{t('峰值显存','Peak GPU','Mémoire GPU max.')}} · {{decimal(measured.peak_mb)}} MiB</span>
    </p>
   </details>
   <details v-if="q.probe_code">
    <summary><CodeOutlined/> {{t('探查代码','Probe code','Code du sondage')}}</summary>
    <PythonSource :text="q.probe_code"/>
   </details>
  </section>
 </div>
</template>
<style scoped>
.micro{min-width:0;overflow-wrap:anywhere;font-size:14px;font-variant-numeric:tabular-nums}
header,.location,.source,nav,h4{display:flex;align-items:center;gap:7px 12px;flex-wrap:wrap}
header{justify-content:space-between}
header h3 .anticon,.micro .anticon{color:var(--accent)}
.micro .scope,.location{font-size:13px;color:var(--muted);margin:7px 0 12px;line-height:1.7}
.location code{font-size:13px;line-height:1.75;color:var(--tint)}
.status{font-weight:550;color:#556684;font-size:13px;background:#eef3fa;padding:4px 9px;border-radius:5px}
.consistent{color:#136572;background:#e3f6f7}
.mixed,.contradicted,.error{color:#92610e;background:#fff6e7}
.error{padding:8px 12px;border-radius:6px;max-height:150px;overflow:auto}
.warning{font-size:13px;color:#895804}
.prior{margin-bottom:12px}
nav{margin:12px 0;gap:6px}
nav button{padding:5px 11px;border:1px solid var(--line);border-radius:7px;font-size:13px;color:var(--text)}
nav button:hover,nav button[aria-pressed=true]{color:var(--accent);border-color:var(--accent);background:var(--soft)}
h4{font-size:14px;margin:8px 0 5px;color:var(--ink)}
.premise{background:var(--canvas);padding:12px 14px;border-radius:9px}
.premise h4{margin-top:0;gap:6px;color:var(--tint)}
.premise h4 span{margin-left:auto;font-size:13px}
.benefits{padding:12px 0 0}
.key,.arm{display:grid;grid-template-columns:minmax(64px,21%) minmax(65px,1fr) minmax(78px,22%);align-items:center;gap:8px;padding:5px 0}
.key{font-size:12px;color:var(--muted)}
.arm b,.arm strong{font-size:13px;font-weight:500}
.arm.expected b{color:var(--tint);font-weight:600}
.key span:last-child,.arm strong{text-align:right}
.meter{position:relative;height:13px;border-radius:4px;background:#edf2fa}
.meter:after{position:absolute;content:"";width:2px;background:#8997af;left:50%;top:-3px;bottom:-3px}
.meter i{position:absolute;top:0;height:100%;background:var(--accent);border-radius:3px}
.meter .negative{background:#d69534}
.revision{margin:12px 0 4px}
.revision>b{display:block;margin-bottom:4px;color:var(--ink)}
details{margin-top:12px;border-top:1px solid var(--line);padding-top:12px}
summary,.source button{color:var(--accent);font-size:13px;cursor:pointer}
details[open] summary{margin-bottom:8px}
.source{gap:6px 10px;margin-top:12px}
.source .kb-article{flex-basis:100%}
.table-wrap{overflow-x:auto}
table{border-collapse:collapse;line-height:1.55;font-size:13px;width:100%;text-align:right;min-width:395px}
th,td{padding:7px 6px;border-bottom:1px solid var(--line)}
th{font-weight:500;background:var(--canvas);color:var(--muted)}
th:first-child,td:first-child{text-align:left}
</style>
