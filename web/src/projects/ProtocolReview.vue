<script setup lang="ts">
import {computed,ref} from 'vue'
import {Alert,Button,Drawer,Input,InputNumber,Select,Textarea} from 'ant-design-vue'
import {ArrowRightOutlined,FileSearchOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {errorText} from '../api'
import {intake,type Draft} from '../intake/client'
import {algorithmKeys,comparisonStatus,constraintNames,decimalKeys,fieldName,incompleteFields,integerSetting,numericKeys,protocolEdit,protocolStatus,reviewLabel,settingName,sourceLabel,splitLabel,splitRows,trainingScope,unresolvedChoices,type ConstraintKey,type SourceProtocol} from './protocol'

const props=defineProps<{source:SourceProtocol,draftId?:string,disabled?:boolean,metric?:string}>()
const emit=defineEmits<{saved:[draft:Draft]}>()
const open=ref(false),saving=ref(false),issue=ref('')
const edit=ref(protocolEdit(props.source))
const data=computed(()=>props.source.inputs)
const comparison=computed(()=>props.source.comparison)
const split=computed(()=>splitRows(props.source))
const registered=computed(()=>props.source.status==='confirmed')
const names=computed(constraintNames)
const missing=computed(()=>[
 ...unresolvedChoices(props.source,edit.value).map(key=>names.value[key]),
 ...incompleteFields(props.source,edit.value).map(fieldName)
])
const conflicts=computed(()=>props.source.fields.filter(f=>f.status==='conflict').length)
const sections=computed(()=>[
 {id:'evaluation',title:t('样本与评测','Samples and evaluation','Exemples et évaluation'),keys:[...numericKeys,'metric'] as const,
  note:t('已提取的值不可改。仅当原论文规定少样本时选择每类数量。系统核对已提供的样本，不会重新抽样。','Extracted settings are locked. Choose a quota only for a paper-defined few-shot task. Supplied samples are checked without resampling.','Les réglages extraits sont verrouillés. Sélectionnez un quota uniquement si l’article l’exige. Les exemples fournis sont vérifiés sans rééchantillonnage.')},
 {id:'optimization',title:t('优化配置','Optimization','Optimisation'),keys:[...algorithmKeys,...decimalKeys] as const,
  note:t('名称沿用原英文。数值支持科学计数法，未知项留空。','Use the original English names. Scientific notation is accepted. Leave unknown values blank.','Gardez les noms anglais d’origine. La notation scientifique est acceptée. Laissez les valeurs inconnues vides.')}
])
const quota=computed(()=>edit.value.constraints.shots!=null)
function choices(key:ConstraintKey){
 if(props.source.constraints?.[key]!=null&&(key!=='shots'||registered.value))return []
 return (props.source.choices?.[key]??[]).map(value=>({value,label:String(value)}))
}
function reasonHint(key:string,conflict:boolean){
 if(key==='samples'&&quota.value)return t('必填 · 引用论文原文，并说明为何该配额适用于当前任务。','Required · Cite the paper and explain why its quota applies to this task.','Obligatoire · Citez l’article et justifiez ce quota pour la tâche actuelle.')
 return conflict?t('请说明采用此值的依据（必填）','Explain your choice (required)','Justifiez votre choix (obligatoire)'):t('补充说明（选填）','Note (optional)','Note (facultatif)')
}
const differences=computed(()=>{
 if(comparison.value)return []
 const expected=props.source.constraints
 const actual=props.metric
 const diff=[]
 if(expected?.metric&&actual&&expected.metric.toLowerCase()!==actual.toLowerCase())diff.push(constraintNames().metric+' · '+expected.metric+' → '+actual)
 if(expected?.seed!=null&&data.value?.seed!=null&&expected.seed!==data.value.seed)diff.push(constraintNames().seed+' · '+expected.seed+' → '+data.value.seed)
 return diff
})
function show(){
 edit.value=protocolEdit(props.source)
 issue.value=''
 open.value=true
}
async function confirm(){
 if(!props.draftId||saving.value||missing.value.length)return
 saving.value=true
 issue.value=''
 try{
   emit('saved',await intake.confirm(props.draftId,props.source,edit.value))
   open.value=false
 }catch(e){issue.value=errorText(e)}
 finally{saving.value=false}
}
</script>
<template>
 <section class="protocol">
  <header class="row">
   <h3><FileSearchOutlined/>{{t('实验协议与来源','Protocol and sources','Protocole et sources')}}</h3>
   <span class="state" :class="{done:registered}">{{protocolStatus(source)}}</span>
  </header>
  <p>{{sourceLabel(source)}} · {{source.fields.filter(f=>f.evidence.length).length}} / {{source.fields.length}} {{t('项有出处','fields sourced','champs sourcés')}}
   <span v-if="!registered&&conflicts"> · {{conflicts}} {{t('项冲突','conflicts','conflits')}}</span>
  </p>
  <p v-if="data" :class="{caution:data.split_origin==='generated'}">{{splitLabel(data.split_origin)}}</p>
  <p class="training-scope" v-if="source.coverage||data?.rows?.fit!=null">{{trainingScope(source)}}</p>
  <div class="seed-plan" v-if="source.seed_panel">
   <p>{{t('开发种子','Development seeds','Graines de développement')}} <b>{{source.seed_panel.development.join(' · ')}}</b></p>
   <p>{{t('验证种子','Held-out seeds','Graines de validation')}} <b>{{source.seed_panel.replication.join(' · ')}}</b></p>
  </div>
  <p v-if="!draftId" :class="{caution:comparison?.status!=='matched'}">{{comparisonStatus(source)}}</p>
  <p v-if="draftId&&data?.split_origin==='generated'">{{t('请提供 role 或原分区数组，相关样本请提供 groups。','Supply role or separate arrays for the original splits. Include groups for related samples.','Fournissez role ou les partitions séparées. Ajoutez groups pour les exemples liés.')}}</p>
  <p v-if="data?.groups_inferred" class="caution">{{t('按行分组，样本独立性待核实。','Rows treated as groups. Independence unverified.','Groupes définis par ligne. Indépendance à vérifier.')}}</p>
  <p v-if="draftId&&!registered">{{t('使用自有数据优化或干预前，请登记源协议。仅分析时可先观察。','Register the source protocol before optimization or intervention on your data. Analysis can start earlier.','Enregistrez le protocole avant optimisation ou intervention sur vos données. L’analyse peut commencer avant.')}}</p>
  <p class="caution" v-for="diff in differences" :key="diff">{{t('配置差异','Settings differ','Écart')}} · {{diff}}</p>
  <button type="button" class="text-link" :disabled="disabled" @click="show">{{draftId?t('核对配置与出处','Review settings and sources','Vérifier les réglages et sources'):t('查看配置与出处','View settings and sources','Voir les réglages et sources')}} <ArrowRightOutlined/></button>
  <Drawer v-model:open="open" :width="'min(824px, 92vw)'" :title="t('实验协议与来源','Protocol and sources','Protocole et sources')" :keyboard="!saving" :closable="!saving" :mask-closable="!saving" destroy-on-close>
   <div class="protocol-sheet" :inert="saving||undefined">
    <div class="row">
     <b>{{sourceLabel(source)}} · {{protocolStatus(source)}}</b>
     <span>{{source.assisted?t('模型辅助提取','Model-assisted extraction','Extraction assistée'):t('本机解析','Local extraction','Extraction locale')}}</span>
     <span>{{t('修订','Revision','Révision')}} {{source.revision}}</span>
    </div>
    <p>{{draftId?t('对照原文核实每一项。缺项请补充或说明为何不适用，冲突项需写明取舍依据。','Check each setting against its source. Fill gaps or explain why a field does not apply. Explain any conflicting choices.','Vérifiez les valeurs dans les sources. Complétez les champs ou justifiez leur absence. Expliquez les choix en cas de conflit.'):t('此处记录预定配置。执行情况与可比性以实测记录为准。','These are planned settings. Check the recorded execution to assess comparability.','Réglages prévus. Vérifiez les mesures réalisées pour évaluer la comparabilité.')}}</p>
    <p v-for="warning in source.warnings" :key="warning" class="caution">{{warning}}</p>
    <section v-if="comparison">
     <h3>{{comparisonStatus(source)}}</h3>
     <div v-if="comparison.observed" class="parameters">
      <span v-for="(value,key) in comparison.observed" :key="key">{{settingName(source,key)}} <b>{{typeof value==='boolean'?(value?t('是','Yes','Oui'):t('否','No','Non')):value}}</b></span>
     </div>
     <p v-for="diff in comparison.mismatches" :key="diff.key" class="caution">{{settingName(source,diff.key)}} · {{diff.expected}} → {{diff.actual}}</p>
     <p v-if="comparison.missing.length">{{t('未自动核实','Not automatically verified','Sans vérification automatique')}} · {{comparison.missing.map(key=>settingName(source,key)).join(' / ')}}</p>
    </section>
    <section v-if="data">
     <h3>{{t('导入数据','Imported data','Données importées')}} · {{splitLabel(data.split_origin)}}</h3>
     <p>{{[data.dataset,data.dtype,data.shape?.join(' × '),metric].filter(Boolean).join(' · ')}} <span v-if="data.seed!=null"> · {{constraintNames().seed}} {{data.seed}}</span></p>
     <p>{{trainingScope(source)}}</p>
     <p v-if="source.coverage?.note">{{source.coverage.note}}</p>
     <div v-if="split.length" class="partitions">
      <div v-for="row in split" :key="row.label">{{row.label}} <b>{{row.n}}</b> <small v-if="row.groups!=null"> · {{row.groups}} {{t('组','groups','groupes')}}</small></div>
     </div>
     <p class="caution" v-for="diff in differences" :key="diff">{{t('配置差异','Settings differ','Écart')}} · {{diff}}</p>
     <p v-if="data.manifest?.matched">{{t('样本清单与分区、标签一致','Manifest matches splits and labels','Manifeste conforme aux partitions et étiquettes')}} · {{data.manifest.rows}}</p>
     <details v-if="data.weights?.length"><summary>{{t('原始权重','Original weights','Poids initiaux')}} · {{data.weights.length}}</summary>
      <p v-for="weight in data.weights" :key="weight.path">{{weight.path}} · {{weight.bytes.toLocaleString()}} B</p>
     </details>
    </section>
    <section v-for="group in sections" :key="group.id" class="settings">
     <h3>{{group.title}}</h3>
     <p v-if="draftId">{{group.note}}</p>
     <div class="parameters" :class="{pairs:group.id==='optimization'}">
      <template v-for="key in group.keys" :key="key">
       <span v-if="!draftId">{{names[key]}} <b>{{source.constraints?.[key]??reviewLabel()}}</b></span>
       <label v-else :data-setting="key">
        <span>{{names[key]}}<small v-if="key==='metric'&&data?.split_origin==='provided'"> · {{t('必填','Required','Requis')}}</small></span>
        <Select v-if="choices(key).length" v-model:value="edit.constraints[key]" :options="choices(key)" :allow-clear="key==='shots'" :aria-label="names[key]" :placeholder="key==='shots'?t('不设每类配额','No per-class quota','Aucun quota par classe'):t('选择原值','Choose source value','Valeur de la source')"/>
        <InputNumber v-else-if="integerSetting(key)" v-model:value="edit.constraints[key]" :disabled="key==='shots'||source.constraints?.[key]!=null" :aria-label="names[key]" :precision="0" :min="key==='shots'||key.endsWith('batch_size')?1:0" :max="key==='test_batch_size'?65536:4294967295" :placeholder="key==='shots'?t('未提供论文依据','No paper evidence','Sans preuve publiée'):reviewLabel()"/>
        <Input v-else v-model:value="edit.constraints[key]" :disabled="source.constraints?.[key]!=null" :aria-label="names[key]" :maxlength="80" :placeholder="reviewLabel()" autocomplete="off" spellcheck="false"/>
       </label>
      </template>
     </div>
     <p v-if="draftId&&quota&&group.id==='evaluation'" class="caution">{{reasonHint('samples',false)}}</p>
    </section>
    <section v-for="f in source.fields" :key="f.key" class="field">
     <div>
      <b>{{fieldName(f)}}</b>
      <small :class="{caution:f.status==='conflict'&&!registered}">{{f.status==='conflict'?t('来源冲突','Conflicting sources','Sources divergentes'):f.status==='missing'?t('原文缺失','Missing source','Source manquante'):t('提取值','Extracted','Valeur extraite')}}</small>
     </div>
     <div>
      <Textarea v-if="draftId" v-model:value="edit.values[f.key]" :aria-label="fieldName(f)" :auto-size="{minRows:1,maxRows:6}" :maxlength="1200" :placeholder="t('请补充原始配置或说明不适用','Enter the setting or explain why it does not apply','Précisez la valeur ou justifiez son absence')"/>
      <p v-else class="value">{{f.value||reviewLabel()}}</p>
      <p v-if="draftId&&f.value&&!registered&&f.status!=='candidate'">{{t('待核对的提取值','Proposed for review','Valeur à vérifier')}} · {{f.value}}</p>
      <p v-if="f.suggested&&f.suggested!==f.value">{{t('原提取值','Initial proposal','Valeur proposée')}} · {{f.suggested}}</p>
      <p v-if="f.note">{{f.note}}</p>
      <details v-if="f.evidence.length" :open="!registered&&f.status==='conflict'">
       <summary>{{t('核查原文','Inspect sources','Vérifier les sources')}} · {{f.evidence.length}}</summary>
       <blockquote v-for="(e,i) in f.evidence" :key="i">
        <code>{{e.path}}<span v-if="e.page"> · p. {{e.page}}</span><span v-if="e.line">:{{e.line}}</span></code>
        <span v-if="f.citations?.includes(i+1)"> · {{t('模型引用','Model citation','Cité par le modèle')}}</span>
        <p>{{e.quote}}</p>
       </blockquote>
      </details>
      <Textarea v-if="draftId&&(f.status==='conflict'||edit.values[f.key]!==f.value||f.reason||edit.reasons[f.key]||f.key==='samples'&&quota)" v-model:value="edit.reasons[f.key]" class="rationale" :aria-label="fieldName(f)+' · '+t('依据','Reason','Motif')" :auto-size="{minRows:1,maxRows:4}" :maxlength="600" :placeholder="reasonHint(f.key,f.status==='conflict')"/>
      <p v-else-if="f.reason"><b>{{t('核对说明','Reviewer note','Note de vérification')}}</b> · {{f.reason}}</p>
     </div>
    </section>
   </div>
   <template v-if="draftId" #footer>
    <Alert v-if="issue" type="error" show-icon :message="issue"/>
    <div class="protocol-actions row">
     <span class="grow" role="status">{{missing.length?t('待补全','Incomplete','À compléter')+' · '+missing.join(' / '):t('仅登记配置，运行后核实可比性。','Register settings now and check comparability after execution.','Enregistrez les réglages puis vérifiez la comparabilité après exécution.')}}</span>
     <Button :disabled="saving" @click="open=false">{{t('取消','Cancel','Annuler')}}</Button>
     <Button type="primary" :disabled="!!missing.length" :loading="saving" @click="confirm">{{t('确认协议','Confirm protocol','Confirmer le protocole')}}</Button>
    </div>
   </template>
  </Drawer>
 </section>
</template>
<style scoped>
.seed-plan{padding:4px 0}
.seed-plan p{display:flex;align-items:center;justify-content:space-between;gap:5px 12px;flex-wrap:wrap;font-size:12px}
.seed-plan b{color:var(--ink);font-weight:550;font-variant-numeric:tabular-nums}
.protocol,.protocol-sheet,.protocol-actions{font-size:13px;color:var(--muted);line-height:1.65;overflow-wrap:anywhere}
.protocol header,.protocol-sheet .row,.protocol-actions{flex-wrap:wrap}
.protocol .state{margin-left:auto;color:#5448a5}
.protocol .done{color:#067972}
.protocol p,.protocol-sheet p{margin-top:5px;color:var(--muted);line-height:1.65}
.protocol .training-scope{background:var(--canvas);color:var(--text);font-variant-numeric:tabular-nums;padding:7px 10px;border-radius:6px;margin-block:8px}
.protocol .caution,.protocol-sheet .caution{color:#5448a5}
.protocol button{margin-top:9px}
.protocol button:disabled{color:var(--muted)}
.protocol-sheet section{margin-top:16px;padding-top:16px;border-top:1px solid var(--line)}
.protocol-sheet h3,.protocol h3{font-size:15px}
.protocol-sheet .row b,.field b{font-size:14px}
.partitions{display:flex;flex-wrap:wrap;gap:10px 22px;background:var(--canvas);padding:10px 13px;margin-top:10px;border-radius:6px}
.partitions b{margin-left:5px}
.partitions small,.field small{font-size:12px}
.parameters,.field{display:grid;gap:10px 18px;grid-template-columns:repeat(3,minmax(0,1fr));margin-top:11px}
.parameters label{display:flex;flex-direction:column;justify-content:space-between;gap:4px}
.parameters.pairs{grid-template-columns:repeat(2,minmax(0,1fr))}
.parameters .ant-input-number,.parameters .ant-select{width:100%}
.settings .parameters>span{display:grid;gap:3px}
.settings .parameters b{color:var(--text);font-variant-numeric:tabular-nums}
.settings .parameters small{color:var(--accent)}
.settings :deep(input:disabled){color:var(--text)}
.field{grid-template-columns:21% minmax(0,1fr)}
.field small{display:block;margin-top:5px}
.field .value{margin:0;color:var(--text);font-size:14px;white-space:pre-line}
.field details{margin:7px 0 0;border:0;padding:0}
.field summary{cursor:pointer;color:var(--accent);font-size:13px}
.field blockquote{margin:8px 0;background:var(--canvas);padding:9px 14px;border-left:2px solid var(--accent)}
.field blockquote p{white-space:pre-line;color:var(--text)}
.field code{color:var(--tint);font:12px/1.6 Consolas,monospace}
.field .rationale{margin-top:10px}
.protocol-actions{padding:7px 6px}
.protocol-actions .grow{min-width:178px}
</style>
