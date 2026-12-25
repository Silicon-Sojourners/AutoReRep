<script setup lang="ts">
import {computed,ref} from 'vue'
import {Empty,Tooltip,Segmented} from 'ant-design-vue'
import {ArrowRightOutlined,PictureOutlined} from '@ant-design/icons-vue'
import type {Summary} from '../api'
import {t} from '../i18n'
import {states} from '../format'
import {verifiedDemo} from '../lab/views'
import {decimal} from '../lab/model'
import {accuracy,percentagePoints,roleNames} from '../lab/calibration'
const props=defineProps<{items:Summary[],total:number,verified:number}>()
const metric=ref('loss')
const isTop=computed(()=>metric.value==='top1')
const rows=computed(()=>props.items.map(r=>{
 const h=r.holdout||r.diagnosis,b=h?.scores?.baseline,c=h?.scores?.candidate
 const scores=isTop.value?h?.top1:h?.scores
 const values=(['baseline','control','candidate'] as const).map(role=>isTop.value?accuracy(scores?.[role]):decimal(scores?.[role]))
 const supported=verifiedDemo(r)
 const change=Number.isFinite(b)&&b!>0&&Number.isFinite(c)?(c!/b!-1)*100:undefined
 const label=r.status!=='completed'?states[r.status]:
  h?.reviewed?t('见复核','Reviewed','Réexamen'):
  supported?t('已支持','Supported','Étayé'):
  !h?t('未进入留出','Not tested','Non testé'):
  !r.holdout?h.validity==='U'?t('诊断未决','Unresolved','Indéterminé'):t('仅诊断','Diagnostic only','Diagnostic seul'): 
  h.validity==='X'?t('无效','Invalid','Invalide'):
  h.direction===-1?t('受限','Limited','Limité'):t('未决','Unresolved','Indéterminé')
 return {r,h,values,supported,label,change}
}))
</script>
<template>
 <section class="papers">
  <header>
   <img src="/icons/icon_bounded_intervention.png" alt="">
   <div><h3>{{t('预训练模型干预','Pretrained model interventions','Interventions sur modèles préentraînés')}}</h3>
    <p>{{isTop?t('Top-1 仅供描述。结论由对数损失与三项对照共同决定。','Top-1 is descriptive. Verdicts use log loss against three controls.','Top-1 descriptif. Le verdict utilise la perte log et les trois témoins.'):t('固定权重。双视图对照取原图和镜像的平均 logits，检验校正带来的额外收益。','Fixed weights. The raw two-view control averages the original and flipped logits.','Poids fixes. Le témoin moyenne les logits de la vue originale et de son reflet.')}}</p>
   </div>
   <div class="total">{{t('留出支持','Holdout support','Validation positive')}} <strong>{{verified}}</strong> / {{total}}</div>
   <Segmented v-if="rows.some(row=>row.h?.top1)" v-model:value="metric" :options="[{value:'loss',label:t('对数损失','Log loss','Perte log')+' ↓'},{value:'top1',label:'Top-1 ↑'}]"/>
  </header>
  <div class="panel paper-sheet" v-if="rows.length">
   <table>
    <thead><tr>
     <th scope="col">{{t('模型与干预','Model & intervention','Modèle et intervention')}}</th>
     <th scope="col">{{t('分区','Split','Partition')}}</th>
     <th v-for="label in roleNames()" :key="label" scope="col">{{label}}</th>
     <th scope="col">{{isTop?t('较双视图','vs two views','vs deux vues'):t('较单视图','vs single','vs vue unique')}}</th>
     <th scope="col">{{t('主判定','Verdict','Verdict')}}</th>
     <th scope="col">{{t('查看','Inspect','Examiner')}}</th>
    </tr></thead>
    <tbody>
     <tr v-for="{r,h,values,supported,label,change} in rows" :key="r.id">
      <th scope="row"><a :href="'#run/'+r.id" class="paper-title">
       <span v-if="r.presentation?.scope">{{r.presentation.scope}}</span>
       <b>{{r.presentation?.title||r.title}}</b>
       <small v-if="r.presentation?.note">{{r.presentation.note}}</small>
      </a></th>
      <td>{{r.holdout?t('留出','Holdout','Validation'):r.diagnosis?t('诊断','Diagnostic','Diagnostic'):'—'}} <small v-if="h?.n">n = {{h.n}}</small></td>
      <td>{{values[0]}}</td><td>{{values[1]}}</td><td><strong>{{values[2]}}</strong></td>
      <td><span v-if="isTop">{{percentagePoints(h?.top1)??'—'}}</span><span v-else-if="change!=null" :class="{decrease:change<0,increase:change>0}">{{change>0?'+':''}}{{change.toFixed(2)}}%</span><template v-else>—</template></td>
      <td><Tooltip :title="r.summary"><span class="state" :class="{supported}">{{label}}</span></Tooltip></td>
      <td><nav>
       <a :href="'#run/'+r.id+'/gallery'"><PictureOutlined/>{{t('样本','Gallery','Galerie')}}</a>
       <a :href="'#run/'+r.id+'/evidence'">{{t('结果','Results','Résultats')}}<ArrowRightOutlined/></a>
      </nav></td>
     </tr>
    </tbody>
   </table>
  </div>
  <Empty v-else :description="t('没有匹配的论文实验','No matching paper studies','Aucune étude correspondante')"/>
 </section>
</template>
<style scoped>
header,.total,nav,nav a{display:flex;align-items:center;gap:13px}
header{margin:22px 1px 17px;flex-wrap:wrap}
header>div:first-of-type{flex:1;min-width:350px}
header img{width:45px;height:45px;object-fit:contain}
p,.total{color:var(--muted);font-size:13px;margin-top:3px}
.total{margin-left:auto;gap:7px;flex:none}
.total strong{font-size:24px;color:var(--tint)}
.paper-sheet{overflow:auto;padding:0}
table{width:100%;border-collapse:collapse;min-width:805px;text-align:left;color:var(--text);font-size:13px}
thead th{color:#53657e;font-weight:500;background:#f7f9fc;padding-block:12px}
th,td{padding:13px 10px;font-weight:400;line-height:1.45}
th:first-child{width:28%;padding-left:22px}
th:last-child,td:last-child{padding-right:22px}
tbody tr{border-top:1px solid var(--line)}
tbody tr:hover{background:#f9fbff}
a{text-decoration:none}
.paper-title{display:grid;grid-template-columns:max-content 1fr;gap:2px 12px;align-items:center}
.paper-title b{font-size:14px;overflow-wrap:anywhere}
.paper-title:hover b{color:var(--accent)}
.paper-title>span{color:var(--muted);grid-row:1/3;font-size:12px}
small{font-size:12px;color:var(--muted);display:block;overflow-wrap:anywhere}
.decrease,.increase{font-weight:600;color:#08765f}
.increase{color:#ae4528}
.state{padding:3px 9px;border-radius:5px;background:var(--canvas);color:var(--muted);display:inline-block;font-size:12px}
.state.supported{background:#e1f7f1;color:#04775e}
nav{gap:16px;flex-wrap:wrap}
nav a{gap:6px;color:var(--tint);font-weight:500}
nav a:hover{color:var(--accent);text-decoration:underline}
@media(max-height:810px){header{margin:13px 1px}th,td{padding-block:8px}thead th{padding-block:10px}}
@media(max-width:1410px){th,td{padding-inline:6px}th:first-child{padding-left:14px;width:26%}.paper-title small{grid-column:1/-1}.paper-title>span{grid-row:1}.paper-title{column-gap:7px}nav{gap:8px}}
@media(max-width:1260px){th:first-child{padding-left:13px}th:last-child,td:last-child{padding-right:13px}nav{gap:9px}.paper-title{column-gap:8px}}
</style>
