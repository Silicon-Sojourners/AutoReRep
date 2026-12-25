<script setup lang="ts">
import {computed} from 'vue'
import {BranchesOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import type {ErrorGeometry} from './benchmark'

const props=defineProps<{record:ErrorGeometry,classes?:string[]}>()
const label=(id:number)=>props.classes?.[id]||'#'+id
const segments=computed(()=>[
 {key:'common',label:t('共同错误','Always wrong','Toujours en erreur'),n:props.record.common_errors},
 {key:'mixed',label:t('有对有错','Mixed','Résultats mixtes'),n:props.record.unstable},
 {key:'correct',label:t('稳定正确','Always correct','Toujours corrects'),n:props.record.stable_correct}
])
const probes=computed(()=>{
 const data=props.record.transport
 return data?[
  {name:t('最近类别中心','Closest class center','Centre le plus proche'),...data.global},
  {name:t('最近训练向量','Closest training vector','Vecteur le plus proche'),...data.local}
 ]:[]
})
const share=(n:number,total:number)=>total?n+' / '+total:'—'
</script>

<template>
 <section class="geometry">
  <div class="heading">
   <b><BranchesOutlined/> {{t('训练折外预测','Out-of-fold training predictions','Prédictions hors pli')}}</b>
   <span>{{t('开发种子','Development seeds','Graines de développement')}} {{record.seeds.join(' · ')}}</span>
  </div>
  <div class="track" aria-hidden="true">
   <i v-for="s in segments" :key="s.key" :class="s.key" :style="{flexGrow:s.n}"/>
  </div>
  <div class="legend">
   <span v-for="s in segments" :key="s.key"><i :class="s.key"/>{{s.label}} <b>{{s.n}}</b></span>
  </div>
  <p>{{t('共同错误中，每个种子给出相同错判的样本','Same wrong class per image across seeds','Même classe incorrecte pour chaque graine, par image')}} <b>{{share(record.same_rival,record.common_errors)}}</b>
   <template v-if="record.top_tie_any"> · {{t('含首位并列的样本','Cases with a tied winner','Ex æquo en tête')}} {{record.top_tie_any}}</template>
  </p>
  <template v-if="record.transport">
   <div class="grid">
    <table>
     <thead><tr>
      <th scope="col">{{t('几何参照','Geometric reference','Repère géométrique')}}</th>
      <th scope="col">{{t('共同错误中指向真类','Toward truth among shared errors','Vers la vraie classe parmi les erreurs communes')}}</th>
      <th scope="col">{{t('稳定正确中有风险','At risk among correct cases','À risque parmi les cas corrects')}}</th>
     </tr></thead>
     <tbody>
      <tr v-for="r in probes" :key="r.name">
       <th scope="row">{{r.name}}</th>
       <td>{{share(r.shared_fixes,r.assessed_errors??record.common_errors)}}</td>
       <td>{{share(r.stable_at_risk,r.assessed_correct??record.stable_correct)}}</td>
      </tr>
     </tbody>
    </table>
   </div>
   <p>{{t('仅用其余训练折作参照，分母为可判断样本数。所有种子均指向真类才计为纠错线索，任一种子偏离真类就计入风险。干预收益仍需独立验证。','References use other training folds. Counts use assessable cases. Every seed must favor the true class for a correction cue. One seed pointing elsewhere signals risk. Gains need independent testing.','Les autres plis servent de référence. Seuls les cas évaluables comptent. Un indice doit favoriser la bonne classe pour chaque graine. Une seule divergence indique un risque. Le gain reste à tester.')}}</p>
  </template>
  <p v-else>{{t('只展示误差分组。当前表征无法独立估计纠错方向。','Error groups only. These features cannot independently estimate a correction direction.','Groupes seuls. Ces représentations ne permettent pas d’estimer une direction indépendante.')}}</p>
  <details v-if="record.pairs.length">
   <summary>{{t('常见混淆方向','Frequent confusion pairs','Confusions fréquentes')}} · {{record.pairs.length}}</summary>
   <div class="grid">
    <table>
     <thead><tr>
      <th scope="col">{{t('真实类 → 错判类','Truth → predicted','Vraie classe → prédiction')}}</th>
      <th scope="col">{{t('共同错误','Shared errors','Erreurs communes')}}</th>
      <th scope="col">{{t('涉及折数','Folds','Plis')}}</th>
      <th v-if="record.transport" scope="col">{{t('同向 / 反向 / 可比折','Aligned / opposed / usable folds','Plis alignés / opposés / exploitables')}}</th>
     </tr></thead>
     <tbody>
      <tr v-for="p in record.pairs" :key="p.truth+'-'+p.rival">
       <th scope="row">{{label(p.truth)}} → {{label(p.rival)}}</th>
       <td>{{p.errors}}</td><td>{{p.folds}}</td>
       <td v-if="record.transport">{{p.comparable_folds?[p.aligned_folds,p.opposed_folds,p.comparable_folds].join(' / '):'—'}}</td>
      </tr>
     </tbody>
    </table>
   </div>
   <p v-if="record.transport">{{t('在同一预测类别中，从稳定正确样本指向共同错误样本。比较这一方向和其余折中从错判类指向真实类的方向。只统计所有种子均同向或均反向的折。','Within a predicted class, compare the direction from correct cases to shared errors with the class-center direction toward truth in other folds. Alignment and opposition require agreement across seeds.','Dans une même classe prédite, comparer la direction des cas corrects vers les erreurs communes à celle des centres vers la vraie classe dans les autres plis. Chaque graine doit confirmer le sens.')}}</p>
  </details>
 </section>
</template>

<style scoped>
.geometry{font-size:13px;margin-top:12px;padding:12px 14px;border:1px solid var(--line);border-radius:8px;color:var(--muted);background:var(--paper,white);font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.heading,.legend,.legend span{display:flex;align-items:center;flex-wrap:wrap;gap:4px 18px}
.heading{justify-content:space-between}
.heading .anticon,summary{color:var(--accent)}
b,td{font-weight:550;color:var(--ink)}
.track{display:flex;height:7px;border-radius:5px;overflow:hidden;background:var(--line);margin:10px 0 7px}
.geometry i.common{background:#7661be}.geometry i.mixed{background:#97aaca}.geometry i.correct{background:#178681}
.legend span{gap:5px}
.legend i{width:8px;height:8px;border-radius:50%}
.grid{overflow-x:auto;margin-top:6px}
table{width:100%;border-collapse:collapse;table-layout:fixed}
th,td{border-bottom:1px solid var(--line);padding:6px 5px;text-align:right}
th{font-weight:normal}
th:first-child{width:34%;padding-left:0;text-align:left}
tbody th{color:var(--text)}
thead{font-size:12px}
p,details{margin:7px 0 0}
summary{cursor:pointer}
summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
</style>
