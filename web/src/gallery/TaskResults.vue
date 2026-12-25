<script setup lang="ts">
import {computed} from 'vue'
import {Empty} from 'ant-design-vue'
import {ArrowRightOutlined,PictureOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {icons} from '../lab/taskIcons'
import {states} from '../format'
import {decimal,measure,signed} from '../lab/model'
import {evidenceLabel,trialEvidence} from '../lab/research'
import type {Summary} from '../api'
const props=defineProps<{items:Summary[]}>()
const rows=computed(()=>props.items.map(r=>{
 const a=r.holdout||r.diagnosis
 const trial=r.holdout?'T1':a?.id
 const note=trial?trialEvidence(r,trial):undefined
 const gain=a?.goal_progress
 return {r,a,note,gain,link:'#run/'+r.id+'/',path:trial?'/'+trial:''}
}))
</script>
<template>
 <p>{{t('优先展示独立留出结果，其余展示最近一次诊断评分。每项研究都与自己的对照比较。','Holdout first, otherwise the latest scored diagnosis. Each task has its own comparators.','Validation indépendante en priorité, sinon dernier diagnostic mesuré. Chaque étude a ses propres témoins.')}}</p>
 <section class="panel table-wrap">
  <table v-if="rows.length">
   <thead><tr>
    <th>{{t('任务和数据','Task and data','Tâche et données')}}</th>
    <th>{{t('评测范围','Split','Partition')}}</th>
    <th>{{t('主指标','Metric','Mesure')}}</th>
    <th>{{t('基线 → 候选','Baseline → Candidate','Base → Candidat')}}</th>
    <th>{{t('较最强对照 / 目标','Best control Δ / goal','Écart au témoin / cible')}}</th>
    <th>{{t('性能 / 机制','Effect / mechanism','Effet / mécanisme')}}</th>
    <th>{{t('查看','Inspect','Ouvrir')}}</th>
   </tr></thead>
   <tbody><tr v-for="{r,a,note,gain,link,path} in rows" :key="r.id">
    <th><a class="study" :href="link" :title="r.question">
     <component :is="icons[r.task_id]" v-if="r.task_id && icons[r.task_id]" class="mark"/><div>
     <b>{{r.brief?.title||r.task_id||r.title}}</b>
     <small>{{r.profile&&r.profile!=='default'?r.profile:t('本机样例','Local sample','Exemple local')}} · {{r.round}} / {{r.rounds}} · {{states[r.status]}}</small>
    </div></a></th>
    <td>{{r.holdout?t('留出','Holdout','Validation'):a?t('诊断','Diagnosis','Diagnostic'):'—'}} <small v-if="a?.n">{{r.holdout?'T1':a.id}} · n = {{a.n}}</small></td>
    <td>{{measure(a?.metric||r.brief?.success)}}</td>
    <td><template v-if="a?.scores">{{decimal(a.scores.baseline)}} → <strong>{{decimal(a.scores.candidate)}}</strong></template><template v-else>—</template></td>
    <td :title="gain?.detail"><template v-if="gain?.estimate!=null">{{signed(Number(gain.estimate.toPrecision(3)))}} / {{decimal(gain.target)}}<small>{{gain.unit}}</small></template><template v-else>—</template></td>
    <td><template v-if="note"><span :class="note.effect">{{evidenceLabel(note.effect)}}</span> / <span :class="note.mechanism">{{evidenceLabel(note.mechanism)}}</span></template><template v-else>—</template></td>
    <td><nav>
     <a v-if="a?.scores" :href="link+'gallery'+path"><PictureOutlined/>{{t('样本','Gallery','Galerie')}}</a>
     <a :href="a?link+'evidence'+path:link">{{a?t('结果','Results','Résultats'):t('首页','Home','Accueil')}}<ArrowRightOutlined/></a>
    </nav></td>
   </tr></tbody>
  </table>
  <Empty v-else :description="t('没有匹配的评测','No matching studies','Aucune évaluation')"/>
 </section>
 <p>{{t('目标进度采用相对最强对照的点估计。性能和机制各自判定，诊断集上的改善仍须独立检验。','Progress uses a point estimate against the strongest comparator. Performance and mechanism are separate. Diagnostic gains need independent testing.','Progression estimée face au meilleur témoin. Effet et mécanisme sont distincts. Les gains sur le diagnostic nécessitent une validation indépendante.')}}</p>
</template>
<style scoped>
p,small{color:var(--muted);font-size:13px;line-height:1.65}
p{margin:14px 0}
.table-wrap{padding:0;overflow:auto}
table{border-collapse:collapse;width:100%;min-width:850px;text-align:left;font-variant-numeric:tabular-nums;font-size:13px;color:var(--text)}
th,td{padding:16px 10px;font-weight:400}
th:first-child{width:21%;padding-left:20px}
th:last-child,td:last-child{padding-right:20px}
thead th{background:var(--canvas);font-weight:500;padding-block:12px}
tbody tr{border-top:1px solid var(--line)}
tbody tr:hover{background:color-mix(in srgb,var(--tint) 4%,white)}
.study{display:flex;align-items:center;gap:12px}
.mark{color:var(--tint);font-size:18px;display:grid;place-items:center;border-radius:9px;width:34px;height:34px;flex:none;background:color-mix(in srgb,var(--tint) 7%,white)}
.table-wrap a{text-decoration:none}
.table-wrap a:hover{color:var(--tint);text-decoration:underline;text-underline-offset:3px}
.supported,.limited,.contradicted{font-weight:600}
.limited{color:#ac5312}
@media(max-width:1280px){.mark{display:none}}
b{font-size:15px;color:var(--ink)}
a:hover b,strong,nav a{color:var(--tint)}
small{display:block;font-size:12px;margin-top:2px;overflow-wrap:anywhere}
nav,nav a{display:flex;align-items:center;gap:5px;white-space:nowrap}
nav{gap:12px;flex-wrap:wrap}
.supported{color:#04765e}
.contradicted{color:#ab442d}
@media(max-width:1380px){th,td{padding:12px 7px}nav{gap:6px}}
</style>
