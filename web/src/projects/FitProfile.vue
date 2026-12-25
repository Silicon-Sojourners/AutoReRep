<script setup lang="ts">
import {computed} from 'vue'
import {AimOutlined,ApartmentOutlined,DotChartOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {decimal,signed} from '../lab/model'
import {fitAccuracy,fitGain,type RepresentationProfile} from './benchmark'
import ErrorGeometryPanel from './ErrorGeometryPanel.vue'
const props=defineProps<{profile:RepresentationProfile,classes?:string[]}>()
const name=(id:number)=>props.classes?.[id]??'#'+id
const overlap=computed(()=>props.profile.full_training?.error_overlap?.shared)
const share=()=>fitAccuracy(props.profile.variance_shares_top8?.reduce((a,b)=>a+b,0)??null)
const comparisons=computed(()=>{
 const d=props.profile.error_structure
 if(!d)return []
 return [
  {icon:ApartmentOutlined,title:t('邻域投票与原模型','Local vote vs. model','Vote local et modèle'),
   rows:[{label:t('分歧','Disagree','Désaccord'),value:d.conflict},{label:t('一致','Agree','Accord'),value:d.agreement}]},
  {icon:AimOutlined,title:t('距离训练近邻','Distance to training neighbors','Distance aux voisins d’entraînement'),
   rows:[{label:t('最远组','Distant','Éloignés'),value:d.distant},{label:t('其余','Others','Autres'),value:d.nearer}]}
 ]
})
</script>
<template>
 <details class="fit-profile">
  <summary>
   <b>{{t('训练集神经表征','Training representations','Représentations d’entraînement')}}</b>
   <code>{{profile.site}}</code> · n = {{profile.n}}
   <span v-if="!profile.error_geometry">{{t('跨组近邻准确率','Cross-group NN accuracy','Exactitude intergroupes du plus proche voisin')}} <b>{{fitAccuracy(profile.neighbor_accuracy)}}</b></span>
   <span v-if="profile.full_training?.rows.length" class="hint"><DotChartOutlined/>
    {{t('拟合内共同错误','Shared in-sample errors','Erreurs communes sur les exemples fournis')}} {{profile.full_training.shared_errors}}
    <template v-if="profile.error_geometry"> · {{t('折外共同错误','Out-of-fold shared errors','Erreurs communes hors pli')}} {{profile.error_geometry.common_errors}}</template>
   </span>
   <span v-else-if="profile.error_geometry" class="hint"><DotChartOutlined/>
    {{t('共同错误','Shared errors','Erreurs communes')}} {{profile.error_geometry.common_errors}} ·
    {{t('稳定正确','Always correct','Toujours corrects')}} {{profile.error_geometry.stable_correct}}
   </span>
   <span v-else-if="comparisons.length" class="hint"><DotChartOutlined/> {{t('训练误差线索','Training error clues','Indices d’erreurs')}}</span>
  </summary>
  <div class="full-profile" v-if="profile.full_training?.rows.length">
   <b><DotChartOutlined/> {{t('原模型 · 已提供训练样本','Original model · supplied training samples','Modèle initial · exemples d’entraînement fournis')}} · n = {{profile.full_training.n}}</b>
   <table>
    <thead><tr>
     <th scope="col">{{t('读出种子','Readout seed','Graine de sortie')}}</th>
     <th scope="col">{{t('准确率','Accuracy','Exactitude')}}</th>
     <th scope="col">{{t('对数损失','Log loss','Perte log.')}}</th>
     <th scope="col">{{t('平均概率间隔','Mean probability margin','Marge moyenne de probabilité')}}</th>
    </tr></thead>
    <tbody><tr v-for="r in profile.full_training.rows" :key="r.seed">
     <th scope="row">S{{r.seed}}</th><td>{{fitAccuracy(r.baseline)}}</td>
     <td>{{decimal(r.loss_before)}}</td><td>{{decimal(r.margin_before)}}</td>
    </tr></tbody>
   </table>
   <div class="scope">{{t('这些训练样本用于定位原模型的错误。概率间隔为真实类别概率减去最高的其他类别概率。','Use these training examples to locate errors. Margin equals the true class probability minus the strongest rival probability.','Ces exemples servent à localiser les erreurs. La marge est la probabilité de la vraie classe moins celle de la classe rivale la plus probable.')}}</div>
   <template v-if="overlap">
    <dl class="overlap">
     <div><dt>{{t('仅拟合内错','In-sample only','Ajustement seul')}}</dt><dd>{{overlap.full_only}}</dd></div>
     <div><dt>{{t('仅折外错','Out-of-fold only','Hors pli seul')}}</dt><dd>{{overlap.fold_only}}</dd></div>
     <div><dt>{{t('两者都错','Both wrong','Deux erreurs')}}</dt><dd>{{overlap.both_wrong}}</dd></div>
     <div><dt>{{t('两者都对','Both correct','Deux réponses correctes')}}</dt><dd>{{overlap.both_correct}}</dd></div>
     <div><dt>{{t('随种子变化','Varies by seed','Variable selon la graine')}}</dt><dd>{{overlap.unstable}}</dd></div>
    </dl>
    <div class="scope">{{t('前四组要求所有种子一致。两者都错且始终错到同一类','The first four groups require agreement across seeds. Both always predict the same wrong class','Les quatre premiers groupes exigent l’accord de toutes les graines. Même mauvaise classe dans les deux cas')}} · {{overlap.same_rival}}</div>
   </template>
  </div>
  <ErrorGeometryPanel v-if="profile.error_geometry" :key="profile.layer_id" :record="profile.error_geometry" :classes="classes"/>
  <div v-if="comparisons.length" class="error-profile">
   <b v-if="profile.error_geometry">{{t('拟合内误判数 / 组内样本数','In-sample errors / group size','Erreurs sur les exemples fournis / effectif')}}</b>
   <b v-else>{{t('原模型训练误判数 / 组内样本数','Training errors / cases in each group','Erreurs du modèle initial / exemples par groupe')}}</b>
   <div v-if="profile.error_geometry" class="scope">{{t('读出层拟合时已见过这些样本。与折外结果比较，查看哪些错误随拟合样本变化。','The readout saw these examples during fitting. Compare with out-of-fold results to see how the errors differ.','La sortie a vu ces exemples. Comparez les erreurs à celles observées hors pli.')}}</div>
   <div class="groups">
    <div v-for="group in comparisons" :key="group.title">
     <strong><component :is="group.icon"/> {{group.title}}</strong>
     <div class="subset" v-for="{label,value} in group.rows" :key="label">
      <span>{{label}}</span>
      <div class="track" aria-hidden="true"><i v-if="value.n" :style="{width:fitAccuracy(value.errors/value.n)}"/></div>
      <b>{{value.n?value.errors+' / '+value.n:t('无样本','No cases','Aucun cas')}}</b>
      <span>{{value.n?fitAccuracy(value.errors/value.n):'—'}}</span>
     </div>
    </div>
   </div>
   <p>{{t('每个训练折从其余折中选取至多五个不同组的近邻。最远组约为平均余弦距离最大的四分之一样本。两种分组分别观察同一批训练样本，用于提出假设。','Each training fold uses up to five neighbors from distinct groups in the other folds. The distant group is roughly the top quarter by mean cosine distance. These two views of the same training cases suggest hypotheses only.','Chaque pli utilise au plus cinq voisins de groupes distincts des autres plis. Le groupe éloigné correspond environ au quart le plus distant selon la distance cosinus moyenne. Ces deux vues des mêmes exemples d’entraînement servent à formuler des hypothèses.')}}</p>
  </div>
  <dl>
   <div v-if="profile.width"><dt>{{t('表征维数','Dimensions','Dimensions')}}</dt><dd>{{profile.width}}</dd></div>
   <div v-if="profile.error_geometry"><dt>{{t('跨组近邻准确率','Cross-group NN accuracy','Exactitude intergroupes du plus proche voisin')}}</dt><dd>{{fitAccuracy(profile.neighbor_accuracy)}}</dd></div>
   <div><dt>{{t('训练集准确率','Train accuracy','Exactitude sur l’entraînement')}}</dt><dd>{{fitAccuracy(profile.accuracy)}}</dd></div>
   <div><dt>{{t('中心化矩阵秩','Centered matrix rank','Rang de la matrice centrée')}}</dt><dd>{{profile.rank}}</dd></div>
   <div v-if="profile.effective_rank!=null"><dt>{{t('有效秩','Effective rank','Rang effectif')}}</dt><dd>{{decimal(profile.effective_rank)}}</dd></div>
   <div><dt>{{t('类间平方和占比','Between-class share of total variation','Part interclasse de la variation')}}</dt><dd>{{fitAccuracy(profile.between_ratio)}}</dd></div>
   <div><dt>{{t('单侧置换检验','One-sided permutation test','Test de permutation unilatéral')}}</dt><dd>{{profile.permutation_p==null?t('未计算','Not computed','Non calculé'):'p = '+decimal(profile.permutation_p)}}</dd></div>
  </dl>
  <div v-if="profile.neighbor_accuracy!=null && profile.permutation_mean!=null" class="neighbor-comparison">
   <span>{{t('同类近邻占比','Same-class neighbor rate','Voisins de même classe')}} <b>{{fitAccuracy(profile.neighbor_accuracy)}}</b></span>
   <span>{{t('置换均值','Permutation mean','Moyenne permutée')}} <b>{{fitAccuracy(profile.permutation_mean)}}</b></span>
   <strong>{{fitGain(profile.neighbor_accuracy-profile.permutation_mean)}}</strong>
   <span v-if="profile.neighbor_separation!=null">{{t('归一化距离差均值','Mean normalized distance gap','Écart moyen de distances normalisé')}} <b>{{signed(Number(profile.neighbor_separation.toPrecision(4)))}}</b></span>
  </div>
  <section v-if="profile.boundaries?.pairs.length" class="pair-probe">
   <b>{{t('误判时，表征还分得清吗？','Can features still separate confused classes?','Les représentations séparent-elles encore les classes confondues ?')}}</b>
   <p>{{t('每折用其余样本估计两类中心。误判样本若更靠近真实类，表征中可能仍有区分信号。','Each fold uses class centers from the other folds. A mistake closer to its true center may retain a useful signal.','Les centres des deux classes sont estimés sur les autres plis. Une erreur plus proche du centre de sa classe peut conserver un signal utile.')}}</p>
   <table>
    <thead><tr>
     <th scope="col">{{t('易混类别','Confused classes','Classes confondues')}}</th>
     <th scope="col">{{t('误判中靠近真实类','Errors nearer true class','Erreurs plus proches de la vraie classe')}}</th>
     <th scope="col">{{t('答对中靠近另一类','Correct but nearer rival','Corrects plus proches de l’autre classe')}}</th>
     <th scope="col">{{t('同向折数','Aligned folds','Plis alignés')}}</th>
    </tr></thead>
    <tbody><tr v-for="r in profile.boundaries.pairs" :key="r.pair.join('-')">
     <th scope="row">{{r.pair.map(name).join(' ↔ ')}}</th>
     <td><b>{{r.correct_axis_on_errors}} / {{r.errors}}</b></td>
     <td>{{r.correct_at_risk?r.wrong_axis_on_correct+' / '+r.correct_at_risk:'—'}}</td>
     <td v-if="r.axis_cosines.length">
      <span>{{r.axis_cosines.filter(v=>v>0).length}} / {{r.axis_cosines.length}}</span>
      <div class="cosines" :title="r.axis_cosines.map(decimal).join(' · ')">
       <i v-for="(v,i) in r.axis_cosines" :key="i" :style="{left:50+50*v+'%'}"/>
      </div>
     </td>
     <td v-else>—</td>
    </tr></tbody>
   </table>
   <p>{{t('每个点对应一个可计算折。两类中心连线与其余折的方向余弦越接近右端的 +1 越一致，左半边为反向。样本少或另有竞争类时，不能据此推断最终纠正数。','Each dot is a usable fold. Cosine near +1 on the right means its class axis aligns with the other folds. Negative values on the left indicate reversal. Small samples and competing classes limit conclusions about corrections.','Chaque point représente un pli exploitable. À droite, un cosinus proche de +1 indique un accord avec les autres plis. À gauche, les directions s’opposent. Les petits effectifs et les classes concurrentes limitent les conclusions sur les corrections.')}}</p>
  </section>
  <div class="profile-charts" v-if="profile.variance_shares_top8?.length||profile.confidence_bins?.length">
   <section v-if="profile.variance_shares_top8?.length" class="spectrum">
    <b>{{t('主成分方差占比','Variance per component','Part de variance par composante')}}</b>
    <span> · {{t('合计','Total','Total')}} {{share()}}</span>
    <div class="components">
     <div v-for="(v,i) in profile.variance_shares_top8" :key="i">
      <span>{{fitAccuracy(v)}}</span>
      <i :style="{height:Math.round(46*v/profile.variance_shares_top8[0])+'px'}"/>
      <span>PC{{i+1}}</span>
     </div>
    </div>
   </section>
   <section v-if="profile.confidence_bins?.length">
    <b>{{t('按预测置信度分组的误判率','Error by confidence bin','Taux d’erreur par niveau de confiance')}}</b>
    <div class="errors" v-for="bin in profile.confidence_bins" :key="bin.low">
     <span>[{{fitAccuracy(bin.low)}}, {{fitAccuracy(bin.high)}}{{bin.high===1?']':')'}}</span>
     <span>n = {{bin.n}}</span>
     <div><i v-if="bin.error!=null" :style="{width:fitAccuracy(bin.error)}"/></div>
     <span>{{fitAccuracy(bin.error)}}</span>
    </div>
   </section>
  </div>
  <p>{{t('跨组近邻准确率按欧氏距离查找单个最近邻。置换只在大小相同的组之间进行。','Cross-group NN accuracy uses the single nearest neighbor by Euclidean distance. Permutations exchange equal-sized groups only.','L’exactitude intergroupes utilise le plus proche voisin selon la distance euclidienne. Les permutations se limitent aux groupes de même taille.')}}</p>
  <p v-for="w in profile.warnings" :key="w" class="warning">{{w}}</p>
 </details>
</template>
<style scoped>
.fit-profile{margin:0;padding:12px 0;border:0;font-size:13px;line-height:1.65;overflow-wrap:anywhere}
.full-profile{background:var(--canvas);padding:12px;border-radius:8px;overflow:auto;margin-top:12px}
.full-profile b{color:var(--tint);font-weight:550}
.overlap{display:grid;grid-template-columns:repeat(auto-fit,minmax(80px,1fr));gap:10px;line-height:1.45}
.overlap div{display:flex;flex-direction:column;justify-content:space-between;gap:4px}
summary{color:var(--accent);cursor:pointer}
summary b{color:var(--tint)}
summary span,code{margin-left:14px;color:var(--text)}
summary .hint{color:var(--accent)}
.error-profile{margin-top:12px;padding:12px 14px;background:var(--canvas);border-radius:8px;font-variant-numeric:tabular-nums}
.error-profile>b{font-weight:550;color:var(--ink)}
.scope{margin-top:5px;color:var(--muted);font-size:12px;line-height:1.5}
.groups{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr));gap:10px 26px;margin:8px 0}
.groups strong{display:flex;align-items:center;gap:6px;color:var(--tint);font-weight:550}
.groups strong .anticon{color:var(--accent)}
.subset{display:grid;grid-template-columns:minmax(68px,auto) 1fr minmax(72px,auto) 58px;align-items:center;gap:10px;margin-top:6px}
.subset b,.subset span:last-child{text-align:right;color:var(--ink);font-weight:500}
.track,.track i{height:7px;border-radius:6px;background:#dde5f3}
.track i{display:block;background:#7064b5}
.subset:last-child .track i{background:#218c8b}
dl{display:flex;flex-wrap:wrap;gap:12px 30px;margin-top:14px}
dt,p{color:var(--muted)}
dd{color:var(--ink);font-size:15px;font-weight:550}
p{margin-top:8px}
.warning{color:#6252a4}
.neighbor-comparison{display:flex;flex-wrap:wrap;align-items:baseline;gap:6px 16px;background:var(--soft);border-radius:6px;color:var(--muted);padding:8px 12px;margin-top:12px;font-variant-numeric:tabular-nums}
.neighbor-comparison b{font-weight:550;color:var(--ink)}.neighbor-comparison strong{color:var(--tint)}
.pair-probe{margin:14px 0}
.pair-probe p{margin:4px 0}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:6px 4px;text-align:right;border-bottom:1px solid var(--line)}
th{font-weight:500}
thead{color:var(--muted)}
th:first-child{text-align:left;padding-left:0;width:31%}
td:not(:first-child){white-space:nowrap}
td b{color:var(--tint)}
.cosines{position:relative;width:74px;height:6px;background:linear-gradient(to right,#e5def7 50%,var(--soft) 50%);margin:5px 3px 4px auto;border-radius:4px}
.cosines:before,.cosines i{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%)}
.cosines:before{content:'';height:12px;width:1px;background:#97a5bb}
.cosines i{width:7px;height:7px;border-radius:50%;background:var(--accent);box-shadow:0 0 0 1px white}
.profile-charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:16px 32px;margin:16px 0;font-variant-numeric:tabular-nums}
.profile-charts span{color:var(--muted);font-size:12px}
.profile-charts b{font-weight:550;color:var(--ink)}
.components{display:flex;gap:3px;margin-top:6px}
.components>div{display:flex;flex:1;min-width:0;flex-direction:column;align-items:center;justify-content:flex-end}
.components i{background:var(--accent);opacity:.78;width:56%;border-radius:2px 2px 0 0}
.errors{display:grid;grid-template-columns:92px 58px 1fr 58px;gap:6px;align-items:center;margin-top:9px}
.errors span:last-child{text-align:right;color:var(--ink)}
.errors div,.errors i{height:7px;border-radius:3px;background:var(--line)}
.errors i{display:block;background:#7966ae}
</style>
