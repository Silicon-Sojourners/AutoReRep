<script setup lang="ts">
import {computed} from 'vue'
import {Drawer} from 'ant-design-vue'
import {AuditOutlined,ArrowUpOutlined,FileSearchOutlined,RobotOutlined} from '@ant-design/icons-vue'
import {locale,t} from '../i18n'
import {sectionLabel,type Check,type SourceCheck,type StoryReview} from './researchStory'

const props=defineProps<{report:StoryReview,model:string,busy?:boolean,failed?:boolean,at?:string}>()
defineEmits<{close:[],cite:[ref:string],recheck:[]}>()
const num=(n:number)=>n.toLocaleString(locale(),{maximumSignificantDigits:5,useGrouping:false})
const pct=(n:number)=>num(n*100)+'%'
const pairs=(g:number[],v:number[])=>g.map((k,i)=>k+' → '+num(v[i])).join(' · ')
const sources=computed(()=>props.report.sources)
function basis(key:SourceCheck['basis']){
 return {
  command:t('观测输出','Probe output','Sortie de sonde'),
  program:t('程序静态检查','Static code check','Analyse statique'),
  recomputed:t('预测复算','Recomputed','Recalcul'),
  receipt:t('结果回执','Receipt only','Reçu uniquement'),
  record:t('仅记录','Record only','Journal seul'),
  unavailable:t('依据不足','Unavailable','Indisponible')
 }[key]
}
function explain(c:Check):[string,string]{
 switch(c.code){
  case 'unnormalized_log':return [t('分数未归一化','Unnormalized scores','Scores non normalisés'),t('直接对分数取负对数，不能与概率交叉熵比较。','A negative log of raw scores cannot be compared with probability cross-entropy.','Le logarithme négatif des scores bruts ne se compare pas à une entropie croisée sur des probabilités.')]
  case 'residual_regression':return [t('残差回归斜率','Residual regression slopes','Pentes sur les résidus'),t('原始索引 → 斜率','Original index → slope','Indice initial → pente')+' · '+pairs(c.groups,c.slopes)]
  case 'grid_minima':return [t('网格搜索的最低误差权重','Weights minimizing grid error','Poids minimisant l’erreur'),t('仅覆盖以下索引。','Only these indices were scanned.','Seuls ces indices ont été explorés.')+' '+pairs(c.groups,c.weights)+(c.last_column?' '+t('直接取末列，不能推断为窗口均值。','The probe used the last column. A window mean is unverified.','La sonde utilise la dernière colonne. La moyenne glissante reste à vérifier.'):'')]
  case 'unmatched_values':return [t('观测输出未复现的数值','Values missing from probe output','Valeurs absentes de la sonde'),c.values.map(num).join(' · ')]
  case 'aggregation':return [t('初测与正式口径有差异','Probe and scored values differ','Écart entre sonde et mesure'),c.metric+' · '+t('初测','Probe','Sonde')+' '+num(c.observed)+c.unit+' · '+t('正式基线','Scored baseline','Référence officielle')+' '+num(c.official)+c.unit]
  case 'label_index':return [t('检查样本是否错位','Check sample alignment','Vérifier l’alignement'),`L${c.line} · ${c.left}[${c.indices}] − ${c.right}[${c.indices}] `+t('两侧都按标签索引，可能重复取样。','Indexing both sides by labels can repeat rows.','Les indices de classes peuvent répéter certaines lignes.')]
  case 'shrinkage':return [t('收缩算子','Shrinkage operator','Opérateur de régularisation'),t('显式赋值位置','Assignment sites','Affectations')+' '+c.count+' · '+t('系数','Coefficient','Coefficient')+' '+c.coefficient+' · '+t('等价表达式不能证明分别拟合了两个估计量。','An equivalent expression does not prove two separate fits.','Une expression équivalente ne prouve pas deux ajustements distincts.')]
  case 'sample_weighting':return [t('核对样本权重','Verify sample weighting','Pondération des exemples'),t('散布矩阵求和后除以','Scatter sum divided by','Somme des dispersions divisée par')+' '+c.divisor+' · '+t('尚不能据此认定类别平衡加权。','Class balancing is unverified.','L’équilibrage des classes reste à vérifier.')]
  case 'tail_slice':return [t('核对均值的数据来源','Check the mean’s input','Origine de la moyenne'),t('末尾列','Trailing columns','Dernières colonnes')+` [${c.start}, ${c.stop}) ⊆ [${c.block_start}, ${c.block_stop}) · `+(c.meaning==='predicted values'?t('落在预测值范围内。','Inside the prediction block.','Dans le bloc des prédictions.'):t('请核对输入布局。','Check the input layout.','Vérifier la structure des entrées.'))]
  case 'reassigned':return [t('初始值后续有更新','Initial values are updated','Valeurs initiales modifiées'),`${c.variable} · L${c.initial_line} → L${c.update_line}`]
  case 'foreground_excess':return [t('基线前景多报最多的训练样本','Largest baseline foreground excess','Excès de premier plan maximal'),t('训练索引','Fit index','Indice d’entraînement')+' '+c.fit_row_zero_based+' · '+t('标注','Label','Annotation')+' '+pct(c.truth_fraction)+' · '+t('基线','Baseline','Référence')+' '+pct(c.baseline_fraction)+' → '+t('候选','Candidate','Candidat')+' '+pct(c.candidate_fraction)+' · '+t('仅为单例面积，不能确认分割已修复。','Area of one example cannot establish a segmentation fix.','La surface d’un seul exemple ne prouve pas une correction.')]
  case 'paired':return [t('配对结果','Paired results','Résultats appariés'),t('正增益折','Positive folds','Plis positifs')+` ${c.positive}/${c.count} · `+t('负增益折','Negative folds','Plis négatifs')+` ${c.negative}/${c.count}`+(c.interval?' · '+t('区间','Interval','Intervalle')+' ['+c.interval.map(num).join(', ')+']':'')+(c.guard==null?'':' · '+(c.guard?t('保护指标通过','Guard met','Critère respecté'):t('保护指标未通过','Guard missed','Critère non respecté')))]
 }
}
const findings=computed(()=>Object.entries(props.report.checks).flatMap(([id,checks])=>{
 if(sources.value.some(source=>source.id===id&&source.conflict))return []
 const lines=new Map<string,string[]>()
 for(const c of checks){
  if(c.code==='paired')continue
  const [label,detail]=explain(c)
  lines.set(label,[...(lines.get(label)??[]),detail])
 }
 return Array.from(lines,([label,details])=>({id,label,text:details.join(' · ')}))
}))
function pairing(row:SourceCheck){
 const check=props.report.checks[row.id]?.find(c=>c.code==='paired')
 return check&&!row.conflict?explain(check)[1]:''
}
</script>

<template>
 <Drawer open :width="708" :title="t('核对记录','Fact check','Vérification')" @close="$emit('close')">
  <template #extra>
   <button type="button" :disabled="busy" @click="$emit('recheck')"><FileSearchOutlined/>{{busy?t('正在核对…','Checking…','Vérification…'):t('重新核对原稿','Recheck this brief','Revérifier le texte')}}</button>
  </template>
  <div class="review">
   <p v-if="failed" role="status" class="note">{{t('核对未完成，保留原稿。','Check incomplete. Previous brief retained.','Vérification incomplète. Texte précédent conservé.')}}</p>
   <p v-else-if="at" class="note" role="status">{{t('最近核对','Last checked','Dernière vérification')}} · {{new Date(at).toLocaleString(locale())}}</p>
   <div class="revision">
    <strong><RobotOutlined/> {{model}}</strong>
    <span v-if="!report.revisions.length">{{t('核对后未触发摘要修订','No revision triggered by the check','Aucune révision déclenchée')}}</span>
    <div v-for="(keys,i) in report.revisions" :key="i">
     {{t('修订','Revision','Révision')}} {{i+1}} · {{keys.map(k=>k==='title'?t('标题','Title','Titre'):sectionLabel(k)).join(' / ')}}
    </div>
   </div>
   <section v-if="findings.length">
    <h3><FileSearchOutlined/>{{t('程序核对发现','Program findings','Constats du programme')}}</h3>
    <div v-for="item in findings" :key="item.id+item.label" class="finding">
     <button :title="'Evidence Hub · '+item.id" @click="$emit('cite',item.id)">{{item.id}}<ArrowUpOutlined :rotate="45"/></button>
     <div><b>{{item.label}}</b><p>{{item.text}}</p></div>
    </div>
   </section>
   <section>
    <h3><AuditOutlined/>{{t('核对范围','Evidence coverage','Portée des vérifications')}}</h3>
    <p class="note">{{t('复算使用存档预测。回执仅核对记录，不重新计算。','Recomputation uses saved predictions. A receipt only verifies the record.','Le recalcul utilise les prédictions archivées. Un reçu vérifie uniquement le dossier.')}}</p>
    <div v-for="source in sources" :key="source.id" class="source">
     <button :title="'Evidence Hub · '+source.id" @click="$emit('cite',source.id)">{{source.id}}<ArrowUpOutlined :rotate="45"/></button>
     <div>
      <div class="reading"><b>{{basis(source.basis)}}</b>
       <strong v-if="source.conflict">{{t('记录冲突','Record conflict','Conflit de données')}}</strong>
       <span v-else-if="source.baseline!=null&&source.candidate!=null">{{source.metric}} · {{num(source.baseline)}} → {{num(source.candidate)}}<template v-if="source.n!=null"> · n = {{source.n}}</template></span>
      </div>
      <p v-if="pairing(source)">{{pairing(source)}}</p>
     </div>
    </div>
   </section>
  </div>
 </Drawer>
</template>

<style scoped>
.review{font-size:14px;color:var(--text);line-height:1.65;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.revision{display:flex;align-items:baseline;gap:6px 16px;flex-wrap:wrap;padding:13px 16px;background:var(--soft);border-radius:8px;font-size:13px}
.revision strong,.source strong{color:var(--tint)}
section{margin-top:24px}
h3{margin-bottom:12px}
h3 .anticon{color:var(--accent)}
.finding,.source{display:grid;grid-template-columns:58px minmax(0,1fr);gap:12px;padding:13px 0;border-top:1px solid var(--line);align-items:start}
.source{padding:8px 0;font-size:13px}
.reading{display:flex;gap:3px 15px;justify-content:space-between;flex-wrap:wrap}
p{margin-top:3px;font-size:13px;line-height:1.75}
.note{margin-bottom:12px;color:var(--muted)}
button{display:flex;align-items:center;justify-content:center;padding:4px 6px;gap:5px;font:600 13px/1.35 Consolas,monospace;border-radius:5px;color:var(--tint);background:var(--soft)}
button .anticon{font-size:11px}
button:hover{color:white;background:var(--accent)}
</style>
