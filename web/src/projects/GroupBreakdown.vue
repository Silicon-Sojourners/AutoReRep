<script setup lang="ts">
import {computed} from 'vue'
import {t} from '../i18n'
import {signed} from '../lab/model'
import {arm,gain,type Evaluation} from './model'
const props=defineProps<{metric:string,data:NonNullable<Evaluation['descriptive']>,expanded?:boolean}>()
const rows=computed(()=>(['baseline','control','reference'] as const).flatMap(key=>{
 const d=props.data[key]
 if(!d)return []
 const counts=[d.benefited,d.tied,d.worsened]
 return counts.every(v=>Number.isInteger(v)&&v>=0)&&counts.some(v=>v>0)?[{key,d,counts}]:[]
}))
const labels=computed(()=>[t('改善','Improved','Amélioration'),t('持平','Tied','Stable'),t('退化','Worsened','Dégradation')])
const classes=computed(()=>props.metric==='accuracy'&&rows.value.some(({d})=>d.prediction_changed!=null||d.rescued!=null||d.lost!=null))
const variables=computed(()=>[...new Set(rows.value.flatMap(({d})=>Object.keys(d.mae_reduction??{})))])
const comparison=computed(()=>t('对照','Comparator','Comparateur'))
const reduction=(n?:number)=>n==null?'—':signed(n)
</script>

<template>
 <details v-if="rows.length" class="breakdown" :open="expanded">
  <summary>{{t('按独立组查看改善与退化','Gains and losses by independent group','Gains et pertes par groupe indépendant')}}</summary>
  <p class="note">{{t('每个独立组计一次，正值表示候选方案改善。此处仅做描述性分解，不改变评测结论。','Each independent group counts once. Positive gains favor the candidate. This descriptive breakdown does not change the verdict.','Chaque groupe indépendant compte une fois. Un gain positif favorise le candidat. Cette analyse descriptive ne modifie pas le verdict.')}}</p>
  <div class="table-wrap">
   <table>
    <thead><tr>
     <th scope="col">{{comparison}}</th>
     <th scope="col" class="share">{{t('各组占比','Group shares','Répartition')}}</th>
     <th scope="col" v-for="(label,i) in labels" :key="i"><i :class="'s'+i"/>{{label}}</th>
     <th scope="col">{{t('组增益均值','Mean gain','Gain moyen')}}</th>
     <th scope="col">{{t('组增益中位数','Median gain','Gain médian')}}</th>
    </tr></thead>
    <tbody>
     <tr v-for="{key,d,counts} in rows" :key="key">
      <th scope="row">{{arm(key)}}</th>
      <td>
       <div class="split" aria-hidden="true">
        <i v-for="(n,i) in counts" :key="i" :class="'s'+i" :style="{flexGrow:n}"/>
       </div>
      </td>
      <td v-for="(n,i) in counts" :key="i">{{n}}</td>
      <td>{{gain(metric,d.group_mean_gain)}}</td><td>{{gain(metric,d.group_median_gain)}}</td>
     </tr>
    </tbody>
   </table>
  </div>
  <template v-if="classes">
   <h4>{{t('分类变化（按样本）','Classification changes by sample','Changements de classe par exemple')}}</h4>
   <div class="table-wrap">
    <table>
     <thead><tr>
      <th scope="col">{{comparison}}</th>
      <th scope="col">{{t('预测类别改变','Changed prediction','Prédiction modifiée')}}</th>
      <th scope="col">{{t('由错转对','Corrected','Erreur corrigée')}}</th>
      <th scope="col">{{t('由对转错','New error','Nouvelle erreur')}}</th>
     </tr></thead>
     <tbody><tr v-for="{key,d} in rows" :key="key">
      <th scope="row">{{arm(key)}}</th>
      <td>{{d.prediction_changed??'—'}}</td><td>{{d.rescued??'—'}}</td><td>{{d.lost??'—'}}</td>
     </tr></tbody>
    </table>
   </div>
  </template>
  <template v-if="variables.length">
   <h4>{{t('各变量 MAE 降幅','MAE reduction by variable','Réduction de MAE par variable')}}</h4>
   <div class="table-wrap">
    <table>
     <thead><tr><th scope="col">{{comparison}}</th><th v-for="name in variables" :key="name" scope="col">{{name}}</th></tr></thead>
     <tbody><tr v-for="{key,d} in rows" :key="key">
      <th scope="row">{{arm(key)}}</th><td v-for="name in variables" :key="name">{{reduction(d.mae_reduction?.[name])}}</td>
     </tr></tbody>
    </table>
   </div>
  </template>
 </details>
</template>

<style scoped>
.breakdown{padding-bottom:0}
summary{color:var(--tint);font-weight:500}
p{margin:10px 0}
.table-wrap{overflow:auto}
table{font-size:13px;color:var(--text);width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;font-weight:450;padding:10px 12px;line-height:1.5}
td{white-space:nowrap}
thead th{color:var(--muted);background:var(--canvas)}
tr>*:first-child,.share{text-align:left}
.share{width:28%;min-width:120px}
tbody tr{border-bottom:1px solid var(--line)}
h4{font-size:13px;font-weight:550;color:var(--ink);margin:18px 0 8px}
th i{display:inline-block;margin-right:5px;width:8px;height:8px;border-radius:50%;vertical-align:1px}
.split{display:flex;height:9px;border-radius:6px;overflow:hidden}
.split i{width:0}
.s0{background:#27967d}
.s1{background:#c4cfde}
.s2{background:#7869c4}
</style>
