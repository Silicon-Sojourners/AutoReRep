<script setup lang="ts">
import {computed} from 'vue'
import {AimOutlined,BranchesOutlined,BulbOutlined,ExperimentOutlined,ReadOutlined,CodeOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import Article from '../components/Article.vue'
import MathLabel from '../components/MathLabel.vue'
import {toolMeta} from './actions'
import {auditLabel,closure,formatReadout as number,fitInterpretation,fitLabel,gainText,indirectProbe,metricLabel,hostText,limitLabel,openQuestion,targetLabel,type ResearchStep} from './researchTrail'

const props=defineProps<{view:ResearchStep}>()
const scope=computed(()=>props.view.capabilities)
const end=computed(()=>closure(props.view))
const byNewest=computed(()=>[...props.view.comparisons].reverse())
const tests=computed(()=>[...(props.view.stress_tests??[])].reverse())
const forecast=computed(()=>props.view.benefit_forecast)
const outlooks=computed(()=>[...(props.view.outlooks??[])].reverse())
const rivals=computed(()=>props.view.operator_rivals)
const panels=computed(()=>rivals.value?.development?[rivals.value.development,...(rivals.value.fit_group_splits??[])]:[])
const profiles=computed(()=>tests.value.flatMap(x=>x.proxy_audit?[{...x.proxy_audit,id:x.id,rank:x.natural_ranking,restriction:x.restriction}]:[]))
const percent=(n:number)=>number(Math.round(n*1000)/10)+'%'
const optional=(x?:number|null)=>x==null?'—':number(x)
const condition=(i:number)=>t('条件','Context','Condition')+' '+(i+1)
const armLabel=(i:number)=>t('备选','Rival','Variante')+' '+(i+1)
const claim=(id:string)=>props.view.nodes?.find(n=>n.kind==='hypothesis'&&n.id===id)?.claim
</script>
<template>
 <div class="inquiry">
  <p v-if="!view.step" class="note">{{t('研究开始前，尚无记录。','No records before the first step.','Aucun élément avant la première étape.')}}</p>
  <section v-if="view.step&&(view.next_question||end.completed||end.receipt)">
   <h3><BranchesOutlined/>{{end.completed?t('本轮结论','Run summary','Bilan de l’étude'):end.receipt?t('评测进度','Evaluation status','État de l’évaluation'):t('下一步要回答什么','Next research question','Prochaine question')}}</h3>
   <Article :content="openQuestion(view)"/>
   <details v-if="end.rationale" class="reason">
    <summary>{{t('查看收束依据','Why this branch closed','Motif de clôture')}}</summary>
    <Article :content="end.rationale"/>
   </details>
  </section>
  <section v-if="scope" class="scope">
   <div>
    <span v-if="scope.requested">{{t('研究目标','Requested','Objectif')}} <b>{{scope.requested}}</b></span>
    <span>{{t('协议上限','Protocol ceiling','Limite du protocole')}} <b>{{scope.ceiling}} · {{limitLabel(scope.ceiling)}}</b></span>
    <span>{{t('目标集','Target set','Jeu cible')}} <b>{{targetLabel(view)}}</b></span>
   </div>
   <div v-if="scope.mode==='panels'">
    <span>{{t('剩余功能检验','Functional panels left','Tests fonctionnels restants')}} <b>{{scope.functional_left}}</b></span>
    <span>{{t('剩余干预检验','Intervention panels left','Tests d’intervention restants')}} <b>{{scope.intervention_left}}</b></span>
   </div>
   <p v-for="gap in scope.gaps.filter(x=>!end.receipt||x!=='Original target unavailable for further selection or testing.')" :key="gap">{{hostText(gap)}}</p>
  </section>
  <section v-if="forecast||outlooks.length">
   <h3><AimOutlined/>{{t('干预收益','Intervention gain','Gain de l’intervention')}}</h3>
   <div v-if="forecast" class="forecast">
    <div class="forecast-head">
     <div><small>{{t('目标预判','Target forecast','Prévision cible')}}<template v-if="forecast.hypothesis"> · {{forecast.hypothesis}}</template></small>
      <strong>{{metricLabel(forecast.metric)}}</strong></div>
     <b>{{forecast.gain===null?t('主动留空','Abstained','Abstention'):gainText(forecast.gain)}}</b>
    </div>
    <p><MathLabel :text="forecast.reference"/></p>
    <details class="reason">
     <summary>{{t('预判依据与风险','Basis and risks','Justification et risques')}}</summary>
     <Article :content="forecast.basis"/><Article :content="forecast.risk"/>
    </details>
   </div>
   <p class="note">{{t('正值代表改善。开发集读数与目标集实测分开记录。','Positive means improvement. Development readings and target outcomes are recorded separately.','Un gain positif indique une amélioration. Les mesures de développement et les résultats cibles sont distincts.')}}</p>
   <details v-for="(o,i) in outlooks" :key="i" :open="i===0">
    <summary><b>{{o.aggregation==='pooled'?t('开发集复算','Development rescore','Recalcul sur le développement'):t('分组预估','Group estimates','Estimations par groupe')}}</b> · {{metricLabel(o.metric)}} · {{o.hypothesis||o.path}}</summary>
    <template v-if="o.aggregation==='pooled'">
     <table>
      <thead><tr><th>{{t('汇总方式','Aggregation','Agrégation')}}</th><th>{{t('对照','Reference','Témoin')}}</th><th>{{t('候选','Candidate','Candidat')}}</th><th>{{t('收益','Gain','Gain')}}</th></tr></thead>
      <tbody>
       <tr class="featured"><th>{{t('总体','Pooled','Ensemble')}}</th><td>{{optional(o.estimate.reference)}}</td><td>{{optional(o.estimate.candidate)}}</td><td>{{gainText(o.estimate.gain)}}</td></tr>
       <tr v-if="o.estimate.equal_group"><th>{{t('分组等权','Equal groups','Groupes équipondérés')}}</th><td>{{number(o.estimate.equal_group.reference)}}</td><td>{{number(o.estimate.equal_group.candidate)}}</td><td>{{gainText(o.estimate.equal_group.gain)}}</td></tr>
       <tr v-if="o.estimate.reverse"><th>{{t('风险逆序','Reverse risk','Risque inversé')}}</th><td>{{number(o.estimate.reverse.reference)}}</td><td>{{number(o.estimate.reverse.candidate)}}</td><td>{{gainText(o.estimate.reverse.gain)}}</td></tr>
      </tbody>
     </table>
     <p class="note">n = {{o.estimate.rows}} · {{t('分组','Groups','Groupes')}} {{o.estimate.groups??'—'}}
      <template v-if="o.estimate.classes"> · {{t('实际 / 全部类别','Observed / all classes','Classes présentes / total')}} {{o.estimate.represented}} / {{o.estimate.classes}}</template>
      <template v-if="o.estimate.ties"> · {{o.estimate.ties.reference||o.estimate.ties.candidate?t('同风险取平均','Ties averaged','Égalités moyennées'):t('无并列','No ties','Sans égalité')}} · {{t('类别预测改变','Class changes','Changements de classe')}} {{o.estimate.changed_predictions}}</template>
     </p>
     <p class="note">{{t('按原始行复算，训练隔离仍需核对。','Rescored by row. Training exclusions remain unverified.','Recalcul par ligne. Exclusions d’entraînement à vérifier.')}}</p>
    </template>
    <template v-else>
     <dl class="compact">
      <dt>{{t('分组平均收益','Mean group gain','Gain moyen par groupe')}}</dt><dd>{{gainText(o.estimate.mean_gain)}} · n = {{o.estimate.environments}}</dd>
      <dt>{{t('留组 / 零增益 MAE','Held group / zero MAE','MAE groupe exclu / gain nul')}}</dt><dd>{{optional(o.estimate.held_environment_mae)}} / {{optional(o.estimate.zero_mae)}}</dd>
      <dt>{{t('探索性估计','Exploratory estimate','Estimation exploratoire')}}</dt><dd>{{gainText(o.estimate.exploratory_gain??o.estimate.working_gain)}}</dd>
     </dl>
     <p class="note">{{t('分数由研究员提供。分组均值可能偏离总体指标。','Researcher-supplied scores. Group means may differ from pooled metrics.','Scores fournis par le chercheur. Les moyennes de groupes peuvent différer du résultat global.')}}</p>
    </template>
    <details class="reason"><summary>{{t('对照与划分','Reference and split','Témoin et répartition')}} · {{o.path}}</summary>
     <Article :content="o.reference"/><Article :content="o.environment"/>
    </details>
   </details>
  </section>
  <section v-if="profiles.length">
   <h3><ExperimentOutlined/>{{t('代理能代表目标吗？','Does the proxy transfer?','Le signal est-il transférable ?')}}</h3>
   <p class="note">{{t('只观察开发样本和人为扰动。缺少真实阳性，无法估计目标集收益。','Development data and synthetic shifts only. Without real positives, target gain is unknown.','Données de développement et perturbations synthétiques. Sans vrais positifs, le gain cible est inconnu.')}}</p>
   <details v-for="(m,i) in profiles" :key="m.id" :open="i===0">
    <summary><b>{{m.id}}</b> · {{m.n}} {{t('个开发样本','development samples','observations')}} · {{m.risk.map(auditLabel).join(' · ')||t('未触发警示','No warning triggered','Aucune alerte')}}</summary>
    <template v-if="m.restriction">
     <table>
      <thead><tr><th>{{t('与参考排序比较','Rank vs reference','Rang et référence')}}</th><th>ρ</th><th>{{t('反转 / 可比对','Reversed / pairs','Inversions / paires')}}</th><th>{{t('新增并列','New ties','Égalités créées')}}</th></tr></thead>
      <tbody><tr v-for="(row,k) in [m.restriction.observed,m.restriction.restricted]" :key="k">
       <th>{{k===0?t('自然样本','Natural rows','Données réelles'):t('构造样本 · 均值填补','Mean-filled rows','Données imputées')}}</th>
       <td>{{optional(row.spearman)}}</td><td>{{row.reversed}} / {{row.comparable_pairs}}</td><td>{{row.ties_created}}</td>
      </tr></tbody>
     </table>
     <p class="note">{{t('参考排序来自研究员提供的算子。构造样本上的一致性未必能在自然样本中重现。','The researcher supplied the reference. Agreement on constructed inputs may fail on natural rows.','Référence fournie par le chercheur. L’accord sur les entrées construites peut échouer sur les données réelles.')}}</p>
    </template>
    <p>{{t('按训练特征离散度从低到高，比较各组扰动后分数上升的比例。平分计一半。','Rate of score increase by training dispersion, low to high. Ties count half.','Taux de hausse par dispersion croissante. Les égalités comptent pour moitié.')}}</p>
    <div class="profile">
     <div v-for="(value,j) in m.stratum_response" :key="j">
      <small>{{t('分组','Stratum','Strate')}} {{j+1}}</small>
      <span><i :style="{width:100*value+'%'}"></i></span>
      <b>{{percent(value)}}</b>
      <small v-if="m.blind_strata.includes(j)">{{t('无响应','Blind','Inerte')}}</small>
     </div>
    </div>
    <p class="note">{{t('全特征扰动','All features','Toutes les variables')}} {{percent(m.global_response)}} · {{t('真实样本秩相关（半径 / 极值）','Natural rank correlation (radius / extreme)','Corrélation de rang (rayon / extrême)')}} {{optional(m.rank_vs_radius)}} / {{optional(m.rank_vs_extreme)}}</p>
    <p v-if="m.responsive!=null">{{t('单独扰动后影响预测的特征','Features influencing prediction','Variables influençant la prédiction')}}　<b>{{m.responsive}} / {{m.available}}</b> · {{t('实际开销仍需核查执行代码','Verify cost against execution','Vérifier le coût à l’exécution')}}</p>
    <p class="note" v-if="m.completion">{{t('遗漏特征重建 MSE（均值 / 线性）','Omitted-feature MSE (mean / linear)','EQM des variables omises (moyenne / linéaire)')}} {{number(m.completion.mean_fill_mse)}} / {{number(m.completion.linear_fill_mse)}}</p>
    <div v-if="m.rank" class="reading">
     <b>{{t('完整输入参照','Full-input reference','Référence complète')}} · {{m.rank.anchor}}</b>
     <p>ρ = {{optional(m.rank.current.spearman)}} · {{t('次序反转','Inverted pairs','Paires inversées')}} {{m.rank.current.reversed}} / {{m.rank.current.comparable_pairs}}</p>
     <p v-if="m.rank.same_responsive_count">{{t('响应特征数相同的版本','Same responsive feature count','Même nombre de variables actives')}} {{m.rank.comparator}} · ρ = {{optional(m.rank.same_responsive_count.spearman)}}</p>
     <p class="note">{{t('保留原排序不保证异常识别能力。','Rank agreement cannot establish anomaly detection quality.','La concordance des rangs ne prouve pas la détection des anomalies.')}}</p>
    </div>
   </details>
  </section>
  <section v-if="rivals">
   <h3><BranchesOutlined/>{{t('同特征算子对照','Operators on the same features','Opérateurs à variables identiques')}} · {{rivals.id}}</h3>
   <p class="note">{{t('比较与参考算子的排序一致性，ρ 越高、次序反转越少，排序越接近。目标收益未知。','Higher ρ and fewer inversions mean closer ranks to the reference. Target gain is unknown.','Un ρ plus élevé et moins d’inversions indiquent un classement plus proche de la référence. Gain cible inconnu.')}}</p>
   <details v-for="(panel,i) in panels" :key="i" :open="i===0">
    <summary>{{i===0?t('自然开发样本','Natural development rows','Observations de développement'):t('训练内留组','Held training groups','Groupes d’entraînement exclus')+' '+i}} · n = {{panel.current.rows}}</summary>
    <table>
     <thead><tr><th>{{t('算子','Operator','Opérateur')}}</th><th>ρ</th><th>{{t('反转 / 可比对','Reversed / pairs','Inversions / paires')}}</th><th>{{t('与当前排序','Vs current order','Ordre actuel')}}</th></tr></thead>
     <tbody>
      <tr><th>{{t('当前','Current','Actuel')}}</th><td>{{optional(panel.current.spearman)}}</td><td>{{panel.current.reversed}} / {{panel.current.comparable_pairs}}</td><td>—</td></tr>
      <tr v-for="(arm,k) in panel.arms" :key="k">
       <th>{{armLabel(k)}}</th>
       <template v-if="arm.reference">
        <td>{{optional(arm.reference.spearman)}}</td><td>{{arm.reference.reversed}} / {{arm.reference.comparable_pairs}}</td>
        <td>{{arm.same_order?t('同序','Same','Identique'):arm.equivalent_scores?t('分数接近','Close scores','Scores proches'):t('未确认同序','Unconfirmed','Non confirmé')}}</td>
       </template>
       <td v-else colspan="3">{{arm.error||auditLabel('unmeasured')}}</td>
      </tr>
     </tbody>
    </table>
   </details>
   <p class="note" v-if="rivals.error">{{auditLabel('unmeasured')}} · {{rivals.error}}</p>
   <details class="reason" v-if="rivals.assumption||rivals.disagreement">
    <summary>{{t('数学前提与分歧','Assumptions and disagreement','Hypothèses et désaccord')}}</summary>
    <Article v-if="rivals.assumption" :content="rivals.assumption"/>
    <Article v-if="rivals.disagreement" :content="rivals.disagreement"/>
    <details v-for="(code,k) in rivals.arms" class="reason" :key="k"><summary>{{armLabel(k)}} · {{t('实现','Code','Code')}}</summary><pre><code>{{code}}</code></pre></details>
   </details>
  </section>
  <section v-if="tests.length">
   <h3><CodeOutlined/>{{t('算子压力测试','Operator stress tests','Tests de résistance')}}</h3>
   <p class="note">{{t('负余量标记待核查的反例。测试条件本身可能有误，结果不改变证据等级。','Negative margins flag possible counterexamples. The premise may be wrong. Evidence grades remain unchanged.','Une marge négative signale un contre-exemple possible. La prémisse peut être erronée. Le niveau de preuve reste inchangé.')}}</p>
   <details v-for="r in tests" :key="r.id">
    <summary><b>{{r.id}}</b><span v-if="r.replay_of"> ← {{r.replay_of}}</span> · {{r.path}} ·
     {{r.status.startsWith('uncalibrated')?auditLabel(r.status):r.status==='unmeasured'?t('未测得','Unmeasured','Non mesuré'):r.status==='counterexample'?t('待复核','Check witness','À vérifier'):t('未观察到违反','No violation observed','Aucune violation observée')}}
     <span v-if="r.tested"> ({{r.violations}} / {{r.tested}})</span>
    </summary>
    <Article v-if="r.premise" :content="r.premise"/>
    <div v-if="r.operator_calls" class="trace">
     <b>{{r.operator_calls.length?t('检测到算子调用','Operator call observed','Appel de l’opérateur détecté'):t('未检测到算子调用','No operator call observed','Aucun appel détecté')}}</b>
     <code v-if="r.operator_calls.length">{{r.operator_calls.join(' · ')}}</code>
     <p class="note">{{r.operator_calls.length?t('仍需确认返回值参与了测量。','Check that the measured arm uses its output.','Vérifier que le résultat sert à la mesure.'):t('仅导入模块或复写公式，无法验证实际实现。','An import or a reconstructed formula cannot verify the implementation.','Un import ou une formule réécrite ne valide pas l’implémentation.')}}</p>
    </div>
    <p v-if="r.replay_of" class="note">
     {{r.hypothesis}} · {{t('沿用旧检验。请核对本次算子与受测对象是否仍相同。','Replayed probe. Check that it still targets the revised operator.','Test rejoué. Vérifiez que la cible reste l’opérateur modifié.')}}
    </p>
    <div v-if="r.geometry_unavailable" class="reading">
     <b>{{t('合成分数检查未完成','Synthetic score check incomplete','Test des scores synthétiques incomplet')}}</b>
     <p>{{r.geometry_unavailable}}</p>
    </div>
    <div v-if="r.query_check" class="reading">
     <b>{{auditLabel(r.query_check.status)}}</b>
     <p v-if="r.query_check.changed.length">{{r.query_check.changed.join(' · ')}}</p>
     <p class="note">{{r.query_check.prediction_change_observed===true?t('相同输入行的预测发生变化，须核查数据协议。','Predictions changed on identical query rows. Check the protocol.','Prédictions différentes à entrées identiques. Vérifier le protocole.'):t('局部检查无法判定最终准确率的变化。','Local checks do not measure accuracy changes.','Ce test local ne mesure pas la précision.')}}</p>
    </div>
    <p v-if="r.repair_of" class="note">{{t('修复测量程序','Repaired instrument','Instrument corrigé')}} · {{r.repair_of}}</p>
    <p v-if="r.calibration" class="reading">
     <b>{{auditLabel(r.calibration.state)}}</b>
     <template v-if="r.calibration.good_violations!=null"> · {{t('正常参照误报','Reference violations','Fausses alertes')}} {{r.calibration.good_violations}}<template v-if="r.calibration.reference_rows!=null"> / {{r.calibration.reference_rows}}</template> · {{t('故障检出','Defect detections','Défauts détectés')}} {{r.calibration.broken_violations}}<template v-if="r.calibration.defect_rows!=null"> / {{r.calibration.defect_rows}}</template></template>
     <span v-if="r.calibration.literal_controls?.length"> · {{t('发现硬编码参照值','Literal controls detected','Témoins codés en dur')}}</span>
    </p>
    <div v-if="r.score_geometry" class="reading">
     <b>{{t('强输入下仍未获胜的类别','Classes losing on dominant inputs','Classes perdantes malgré un signal dominant')}}</b>
     <p>{{r.score_geometry.failed_dominant_inputs.join(', ')||'∅'}} · {{r.score_geometry.classes}} {{t('类','classes','classes')}}</p>
     <p v-if="r.score_geometry.conditional_exclusions.length">
      {{t('若观测半径是全局上界，可排除的类别','Excluded if the observed radius is a global bound','Classes exclues si le rayon observé est une borne globale')}}　{{r.score_geometry.conditional_exclusions.join(', ')}}
     </p>
     <p class="note">{{t('合成输入仅用于查错，全局界仍需从代码推导。','Synthetic probes only. Derive a global bound from the source.','Sondes synthétiques. La borne globale doit être établie à partir du code.')}}</p>
    </div>
    <p v-if="r.minimum!=null" class="reading">{{t('最小余量','Minimum margin','Marge minimale')}}　<b>{{number(r.minimum)}}</b></p>
    <Article v-if="r.scope" :content="r.scope"/>
    <template v-if="r.failure && r.violations && r.status!=='unmeasured'">
     <b>{{t('若前提成立，意味着什么','Implication if the premise holds','Conséquence si la prémisse est valide')}}</b>
     <Article :content="r.failure"/>
    </template>
    <p v-if="r.error" class="note">{{r.error}}</p>
   </details>
  </section>
  <section v-if="view.literature?.sources.length">
   <h3><ReadOutlined/>{{t('研究单元线索','Research leads','Pistes bibliographiques')}}</h3>
   <p class="note">{{t('按当前观测检索，是否采用取决于前提与实验。','Retrieved from observations. Adoption depends on tested assumptions.','Pistes issues des observations, à vérifier par des expériences.')}}</p>
   <details v-for="item in view.literature.sources" :key="item.index">
    <summary><b>{{item.method}}</b> · {{item.title}}</summary>
    <p class="note">{{item.source}}</p>
    <Article :content="item.operation"/>
    <Article v-if="item.assumption" :content="item.assumption"/>
    <Article v-if="item.challenge" :content="item.challenge"/>
   </details>
  </section>
  <section v-if="byNewest.length">
   <h3><ExperimentOutlined/>{{t('竞争解释的拟合集对照','Fit comparisons of rival explanations','Comparaisons sur les données d’entraînement')}}</h3>
   <details v-for="(q,i) in byNewest" :key="q.id" :open="i===0">
    <summary><b>{{q.id}} · {{q.hypothesis}} / {{q.rival}}</b> · {{fitLabel(q.status)}}<template v-if="indirectProbe(q)"> · {{t('仅检验中间推论','Intermediate implication only','Implication intermédiaire uniquement')}}</template></summary>
    <Article :content="q.question"/>
    <details v-if="q.indirect?.trim()" class="reason">
     <summary>{{t('尚未解决的识别缺口','Unresolved identification gap','Limite d’identification non résolue')}}</summary>
     <Article :content="q.indirect"/>
    </details>
    <p v-if="q.repair_of" class="note">{{t('沿用原问题和判据','Original question and criteria','Question et critères initiaux')}} · {{q.repair_of}}</p>
    <Article v-if="q.correction" :content="q.correction"/>
    <p v-if="q.partial" class="note">{{t('只完成首个条件，不能外推','First context only. No transfer conclusion.','Premier contexte uniquement. Aucun transfert établi.')}} · Δ {{number(q.partial.difference)}} · n = {{q.partial.rows}}</p>
    <div v-if="q.status==='measured'&&q.result" class="reading">
     <p v-if="q.result.discrimination||q.result.readout||q.readout" class="note"><template v-if="q.result.discrimination&&!indirectProbe(q)">{{auditLabel(q.result.discrimination.status)}} · </template>{{metricLabel(q.result.readout||q.readout||q.unit)}}</p>
     <div><b>{{t('左减右','Left − right','Gauche − droite')}} {{number(q.result.difference)}}</b><span>{{fitLabel(q.result.observed)}}</span></div>
     <p>{{t('预设容差','Declared tolerance','Tolérance prévue')}} ±{{number(q.margin)}} · {{q.unit}}</p>
     <p>{{q.result.groups}} {{t('组','groups','groupes')}} · {{t('逐组删除范围','Leave-one-group-out range','Plage par retrait d’un groupe')}} [{{q.result.deletion_range.map(number).join(' – ')}}]</p>
     <p v-if="q.result.groups_higher!=null">{{t('高于 / 低于容差带的分组','Groups above / below tolerance','Groupes au-dessus / au-dessous de la tolérance')}}　{{q.result.groups_higher}} / {{q.result.groups_lower}}</p>
     <p v-if="q.result.eligible">{{t('提交行数 / 可用行数','Submitted / eligible rows','Lignes soumises / admissibles')}}　{{q.result.evaluated}} / {{q.result.eligible}}</p>
     <p v-if="q.result.different_rows!=null">{{t('两臂读数不同的行','Rows with differing readings','Lignes de mesures distinctes')}}　{{q.result.different_rows}}</p>
     <table v-if="q.result.fingerprint">
      <thead><tr><th>{{t('预登记方向','Declared sign','Sens prévu')}}</th><th>{{condition(0)}}</th><th>{{condition(1)}}</th></tr></thead>
      <tbody>
       <tr v-for="(signs,id) in q.result.fingerprint.predictions" :key="id">
        <th>{{id}}</th><td v-for="(sign,k) in signs" :key="k">{{fitLabel(sign)}}</td>
       </tr>
       <tr class="featured"><th>{{t('实测','Observed','Observé')}}</th><td v-for="(sign,k) in q.result.fingerprint.observed" :key="k">{{fitLabel(sign)}}</td></tr>
      </tbody>
     </table>
     <p v-if="q.result.joint_zeros" class="note">{{q.result.joint_zeros}} {{t('行的双臂读数均为零。请核查是否存在未测量的占位值。','paired zeros. Check for unmeasured placeholders.','paires nulles. Vérifier les valeurs de remplissage.')}}</p>
     <div v-if="q.result.transfer" class="secondary">
      <b>{{auditLabel(q.result.transfer.status)}}</b>
      <span v-if="q.result.transfer.difference!=null">Δ {{number(q.result.transfer.difference)}}</span>
      <p v-if="q.result.transfer.mirrored_arms" class="note">{{t('两臂输出恰好交换，须核实干预。','Outputs swapped exactly. Verify the intervention.','Les sorties ont été inversées. Vérifier l’intervention.')}}</p>
      <Article :content="q.result.transfer.context"/>
     </div>
     <p>{{fitInterpretation(q.result,q.indirect)}}</p>
    </div>
    <p v-else-if="q.error" class="note">{{q.error}}</p>
    <details class="reason" v-if="q.status==='measured'&&q.result?.development_projection&&!indirectProbe(q)">
     <summary>{{t('留组收益 · 左侧相对右侧','Held-group gain · left over right','Gain sur groupes exclus · gauche vs droite')}}</summary>
     <template v-for="p in [q.result.development_projection]" :key="p.state">
      <p v-if="p.aligned_gain!=null">{{t('两条件同向估计','Aligned estimate','Estimation concordante')}}　<b>{{gainText(p.aligned_gain)}}</b></p>
      <p v-else class="note">{{t('未建立跨条件收益。','No shared gain established.','Gain commun non établi.')}}</p>
      <table v-if="p.primary">
       <thead><tr><th>{{t('留出组','Held groups','Groupes exclus')}}</th><th>{{t('平均收益','Mean gain','Gain moyen')}}</th><th>MAE</th><th>{{t('零增益 MAE','Zero MAE','MAE gain nul')}}</th></tr></thead>
       <tbody><template v-for="(row,k) in [p.primary,p.alternate]" :key="k"><tr v-if="row">
        <th>{{condition(k)}}</th><td>{{gainText(row.mean_gain)}}</td><td>{{optional(row.held_environment_mae)}}</td><td>{{optional(row.zero_mae)}}</td>
       </tr></template></tbody>
      </table>
      <template v-for="(row,k) in [p.pooled,p.alternate_pooled]" :key="k"><p v-if="row">{{condition(k)}} · {{t('总体收益','Pooled gain','Gain global')}} · {{metricLabel('accuracy')}} {{gainText(row.gain.accuracy)}} · Macro F1 {{gainText(row.gain.macro_f1)}}</p></template>
      <p class="note">{{t('仅限开发集内部留组，正值表示左侧改善。','Internal development groups only. Positive favors the left.','Groupes de développement uniquement. Un gain positif favorise la gauche.')}}</p>
     </template>
    </details>
    <details class="reason" :open="q.left.length+q.right.length+(claim(q.hypothesis)?.length??0)+(claim(q.rival)?.length??0)<340">
     <summary>{{t('假设预测与左右对照','Predictions and comparison arms','Prédictions et termes comparés')}}</summary>
     <dl>
     <template v-for="[id,value] in [[q.hypothesis,q.primary_prediction],[q.rival,q.rival_prediction]]" :key="id">
      <dt>{{id}}</dt>
      <dd><b v-if="!q.result?.fingerprint">{{fitLabel(value)}}<template v-if="q.second_primary_prediction&&q.second_rival_prediction"> → {{fitLabel(id===q.hypothesis?q.second_primary_prediction:q.second_rival_prediction)}}</template></b><MathLabel v-if="claim(id)" :text="claim(id)"/></dd>
     </template>
     <dt>{{t('左侧','Left','Gauche')}}</dt><dd><MathLabel :text="q.left"/></dd>
     <dt>{{t('右侧','Right','Droite')}}</dt><dd><MathLabel :text="q.right"/></dd>
     </dl>
     <p v-if="!q.result" class="note"><template v-if="q.readout">{{metricLabel(q.readout)}} · </template>{{t('预设容差','Declared tolerance','Tolérance prévue')}} ±{{number(q.margin)}} {{q.unit}}</p>
    </details>
    <details v-if="q.advisory" class="reason">
     <summary>{{t('独立审阅意见','Independent review notes','Avis indépendant')}}</summary>
     <p v-if="'unavailable' in q.advisory" class="note">{{t('审阅暂不可用','Review unavailable','Avis indisponible')}} · {{q.advisory.unavailable}}</p>
     <template v-else>
      <Article :content="q.advisory.observation"/>
      <pre><code>{{q.advisory.expression}}</code></pre>
      <b>{{t('反例与局限','Counterexample and limits','Contre-exemple et limites')}}</b>
      <Article :content="q.advisory.counterexample"/>
      <b>{{t('建议修正','Suggested correction','Correction proposée')}}</b>
      <Article :content="q.advisory.remedy"/>
     </template>
    </details>
    <details class="reason">
     <summary>{{t('对照依据与预定下一步','Rationale and planned response','Justification et suite prévue')}}</summary>
     <Article :content="q.justification"/><Article :content="q.consequence"/>
    </details>
    <div v-if="q.decision" class="choice">
     <b>{{t('随后采取','Action taken','Action menée')}} · {{toolMeta(q.decision.action)[1]}} {{q.decision.active}}</b>
     <details v-if="q.decision.reason&&q.decision.reason.length>220" class="reason">
      <summary>{{t('完整决策依据','Decision rationale','Motif de la décision')}}</summary>
      <Article :content="q.decision.reason"/>
     </details>
     <Article v-else-if="q.decision.reason" :content="q.decision.reason"/>
    </div>
   </details>
  </section>
  <section v-if="view.insights.length">
   <h3><BulbOutlined/>{{t('可借鉴的研究思路','Ideas to revisit','Pistes à réexaminer')}}</h3>
   <details v-for="row in view.insights" :key="row.id">
    <summary>{{row.id}} · <MathLabel :text="row.question"/></summary>
    <Article :content="row.idea"/>
     <p v-if="row.measurement?.candidate!=null && row.measurement.baseline!=null" class="note">
      {{row.measurement.metric}} · {{Number(row.measurement.baseline.toPrecision(5))}} → {{Number(row.measurement.candidate.toPrecision(5))}}
      <span v-if="row.measurement.guard_ok===false"> · {{t('保护指标未通过','Guard failed','Critère de protection non satisfait')}}</span>
     </p>
    <p class="note">{{row.sources.join(' · ')}} · {{hostText(row.limitation)}}</p>
     <template v-if="row.counterexample">
      <b>{{t('什么结果会推翻它','What would falsify it','Ce qui pourrait la réfuter')}}</b>
      <Article :content="row.counterexample"/>
     </template>
    <Article :content="row.next_test"/>
   </details>
  </section>
  <details v-if="view.changes.length">
   <summary>{{t('研究行动','Research actions','Actions de recherche')}} · {{view.changes.length}}</summary>
   <div v-for="(change,index) in view.changes" :key="index" class="choice">
    <b>{{toolMeta(change.action)[1]}}</b> {{[change.comparison,change.hypothesis,change.active!==change.hypothesis&&change.active].filter(Boolean).join(' · ')}}
    <Article v-if="change.reason" :content="change.reason"/>
   </div>
  </details>
 </div>
</template>
<style scoped>
.inquiry{display:grid;gap:20px;overflow-wrap:anywhere;color:var(--text);min-width:0;font-size:14px;line-height:1.65}
.inquiry>*{min-width:0}
h3,.scope>div,.reading>div{display:flex;align-items:baseline;gap:8px 17px;flex-wrap:wrap}
h3{align-items:center;gap:8px;margin:0 0 8px;font-size:15px}
h3 .anticon,summary>b,.reading b{color:var(--tint)}
.scope,.reading{background:var(--canvas);padding:12px 16px;font-size:13px;border-radius:9px}
.scope,.note{color:var(--muted)}
.scope b{color:var(--ink)}
.reading{background:var(--soft);font-variant-numeric:tabular-nums;margin:12px 0 5px}
.inquiry :deep(.math-label){max-width:100%;overflow-wrap:anywhere}
.inquiry :deep(.katex-display){max-width:100%;overflow-x:auto}
.reading>div{justify-content:space-between}
.reading b{font-size:15px}
.secondary{border-top:1px solid var(--line);margin-top:9px;padding-top:9px}
.profile{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:12px 0}
.profile>div{display:grid;gap:4px;align-content:start;color:var(--muted)}
.profile b{font-variant-numeric:tabular-nums;color:var(--ink)}
.profile span,.profile i{display:block;border-radius:4px;height:6px;background:var(--line)}
.profile i{background:var(--tint)}
details{border-top:1px solid var(--line)}
summary{cursor:pointer;padding:11px 0;line-height:1.6;color:var(--ink);font-weight:500}
summary::marker{color:var(--muted)}
details.reason{border:0}
.reason summary{font-size:13px;color:var(--tint);padding:7px 0}
.reason pre{padding:10px 14px;margin:9px 0;max-height:150px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;background:var(--canvas);border-radius:6px;font-size:13px}
.reason b{font-size:13px}
dl{display:grid;gap:9px 15px;grid-template-columns:auto minmax(0,1fr);margin:13px 0 8px}
dt{color:var(--muted)}
dd{margin:0}
dd b{font-size:13px;margin-right:8px}
p{margin:5px 0 0}
p.note{font-size:13px;margin:8px 0}
.choice{margin:8px 0 14px;border-left:3px solid var(--accent);padding-left:12px}
.choice .kb-article,.reason .kb-article{margin-top:6px}
.forecast,.trace{background:var(--canvas);border-left:3px solid var(--accent);border-radius:0 10px 10px 0;padding:12px 16px;margin:8px 0}
.forecast-head{display:flex;gap:12px;align-items:center;justify-content:space-between;flex-wrap:wrap}
.forecast-head small{display:block;color:var(--muted);font-size:12px}
.forecast-head strong{color:var(--ink);font-weight:600}
.forecast-head b{font-size:20px;font-variant-numeric:tabular-nums;color:var(--tint)}
.trace code{display:block;overflow-wrap:anywhere}
table{table-layout:fixed;width:100%;border-spacing:0;font-size:13px;line-height:1.5;margin:10px 0;color:var(--ink);font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:7px 5px;vertical-align:middle;overflow-wrap:anywhere;border-bottom:1px solid var(--line)}
th:first-child{text-align:left;width:30%}
th{font-weight:500}
thead th{font-size:12px;color:var(--muted)}
tbody tr:last-child>*{border:none}
tbody tr.featured>*{color:var(--tint);font-weight:600}
dl.compact{grid-template-columns:minmax(0,1fr) auto;gap:6px 12px;font-variant-numeric:tabular-nums}
.compact dd{text-align:right}
</style>
