<script setup lang="ts">
import {t,ui} from "../i18n"
import {ref,reactive,computed,watch,shallowRef,defineAsyncComponent,onBeforeUnmount} from 'vue'
import {Button,Alert,Input,InputNumber,Select,Upload,Steps,Segmented,Drawer,Textarea} from 'ant-design-vue'
import {FormOutlined,ArrowRightOutlined,ArrowLeftOutlined,SettingOutlined,QuestionCircleOutlined,CloudUploadOutlined,DatabaseOutlined,CodeOutlined,ApartmentOutlined,CloseOutlined,CheckCircleFilled,ExperimentOutlined,ThunderboltFilled} from '@ant-design/icons-vue'
import {api,errorText,type Hit,type ResearchInput,type Run,type Summary,type Settings,type Status} from '../api'
import type {VisualData} from '../visual/model'
import SearchPlan from './SearchPlan.vue'
import StudyMode from '../lab/StudyMode.vue'
import {datasets,objectiveTitle} from '../format'
const Viewer=defineAsyncComponent(()=>import('./VisualSession.vue'))
const props=defineProps<{status:Status, settings:Settings, initial?:Summary}>()
const emit=defineEmits<{created:[run:Run],settings:[]}>()
const src=props.initial
const form=reactive<Omit<ResearchInput,'seed'>&{seed?:number}>({title:src?src.title+t(' · 复验',' · Replication',' · Réplication'):'',question:src?.question||'',dataset:src?.dataset||'npz',
  seed:src?.seed,rounds:src?.rounds??12,objective:src?(src.objective??'focused'):'explore',max_minutes:src?.max_minutes??null,goal:src?.goal||'intervention',mode:src?.mode??props.settings.mode,
  strategy:src?.strategy??'auto',fraction:src?.fraction??null})
const ratio=ref<number|null>(form.fraction===null?null:Math.round(form.fraction*100))
const formats=ref(false),advanced=ref(false),working=ref(false),issue=ref('')
const prepared=shallowRef<{id:string,data:VisualData}>()
const files=shallowRef<{data?:File,model?:File,code?:File}>({})
type Slot=keyof typeof files.value
const templates=computed(()=>[
 {title:t('比较两种压缩方法','Compare strategies','Comparer'),icon:'hypothesis',question:t('固定分类头，从保留一半维度开始，等维比较低秩投影和通道筛选，再探索其他维数。请分析哪种方案更能保持分类能力，并核对概率变化。','Keep the classifier fixed. Compare low-rank projection with channel selection at half width, then at other matched widths. Check accuracy and probability shifts.','Gardez le classifieur fixe. Comparez la projection de rang faible et la sélection de canaux à mi-largeur puis à d’autres largeurs égales. Vérifiez précision et probabilités.'),strategy:'auto',goal:'intervention'},
 {title:t('检验低秩结构','Low rank','Rang faible'),icon:'experiment_design',question:t('分类信息是否集中在高方差方向？对比主成分投影、读出范数基线和等秩随机投影。','Is class information concentrated along high-variance axes? Compare PCA, a readout-norm baseline and a random projection of equal rank.','L’information de classe se concentre-t-elle sur les axes de forte variance ? Comparez ACP, norme de lecture et projection aléatoire de même rang.'),strategy:'subspace',goal:'diagnosis'},
 {title:t('从通道筛选出发','Channels first','Canaux'),icon:'bounded_intervention',question:t('优先按通道的离散互信息选择一半维度。若独立审计不支持，请修订假设并选择新的压缩操作，对通过对照的方向进行独立验证。','Select half the channels by discrete mutual information. If the audit does not support this hypothesis, revise it and try another compression. Independently validate directions that pass the controls.','Sélectionnez la moitié des canaux par information mutuelle discrète. Si l’audit est défavorable, révisez l’hypothèse et la compression. Validez séparément les pistes qui passent les contrôles.'),strategy:'auto',goal:'intervention'}
] as const)
const slots=computed(()=>[
 {key:'data',icon:DatabaseOutlined,title:t('数据文件','Data file','Fichier'),accept:'.npz',hint:t('NPZ · X 或 Z 及标签 y','NPZ · X or Z with labels y','NPZ · X ou Z et étiquettes y')},
 {key:'model',icon:ApartmentOutlined,title:t('模型权重','Weights','Poids'),accept:'.npz,.safetensors',hint:t('NPZ 或 Safetensors','NPZ or Safetensors','NPZ ou Safetensors')},
 {key:'code',icon:CodeOutlined,title:t('模型代码','Code','Code'),accept:'.py,.zip',hint:t('Python 文件或 ZIP','Python or ZIP','Python ou ZIP')}
] as const)
const Article=defineAsyncComponent(()=>import('./Article.vue'))
const previews=shallowRef<Hit[]>([])
const comparing=ref(false)
const previewError=ref('')
let previewSeq=0
watch(()=>form.question,(q,_,cleanup)=>{
 const seq=++previewSeq
 previews.value=[]
 previewError.value=''
 comparing.value=q.trim().length>=3
 if(!comparing.value)return
 const timer=setTimeout(async()=>{
  try{const hits=await api.match(q.trim());if(seq===previewSeq)previews.value=hits}
  catch(e){if(seq===previewSeq)previewError.value=errorText(e)}
  finally{if(seq===previewSeq)comparing.value=false}
 },400)
 cleanup(()=>clearTimeout(timer))
},{immediate:true})
const selected=computed(()=>props.status.datasets.find(d=>d.id===form.dataset))
const valid=computed(()=>form.question.trim()&&selected.value?.available&&(form.dataset!=='npz'||files.value.data)
 && Number.isInteger(form.rounds)&&form.rounds>=1&&form.rounds<=32&&(form.max_minutes==null||Number.isInteger(form.max_minutes)&&form.max_minutes>=1&&form.max_minutes<=1440)&&(form.seed==null||Number.isInteger(form.seed)&&form.seed>=0&&form.seed<=4294967292)
 && (ratio.value===null||(ratio.value>=10&&ratio.value<=90)))
const online=computed(()=>form.mode!=='offline')
function pick(t:typeof templates.value[number]){
 form.question=t.question
 form.strategy=t.strategy
 form.goal=t.goal
 issue.value=''
}
function assign(key:Slot,file?:File){
 files.value={...files.value,[key]:file}
 issue.value=''
 return false
}
watch(()=>props.settings.mode,(mode,before)=>{if(form.mode===before)form.mode=mode})
let departed=false
function discard(){
 const temp=prepared.value
 prepared.value=undefined
 if(temp)api.discard(temp.id).catch(()=>{})
}
onBeforeUnmount(()=>{departed=true;if(!working.value)discard()})
async function next(){
 if(!valid.value||working.value)return
 working.value=true
 issue.value=''
 try{
   if(prepared.value){
    const run=await api.create({...form,seed:prepared.value.data.card.seed,title:form.title.trim(),question:form.question.trim(),fraction:ratio.value===null?null:ratio.value/100,initialization:prepared.value.id})
    prepared.value=undefined
    emit('created',run)
   }else{
    const body=new FormData()
    body.set('dataset',form.dataset)
    if(form.seed!=null)body.set('seed',String(form.seed))
    for(const [key,file] of Object.entries(files.value)){
     if(file&&(key!=='data'||form.dataset==='npz'))body.set(key,file)
    }
    prepared.value=await api.initialize(body)
    document.querySelector('.viewport')?.scrollTo(0,0)
   }
 }catch(e){issue.value=errorText(e)}
 finally{working.value=false;if(departed)discard()}
}
</script>
<template>
 <div class="page builder" :class="{review:prepared}">
  <div class="build-title">
   <div><h1><FormOutlined/>{{ prepared?t('初始化预览','Preview','Aperçu'):src?t('复用研究配置','Reuse study','Reprendre une étude'):t('新建研究','New study','Nouvelle étude') }}</h1>
    <p>{{prepared?t('检查各层形状和诊断分布，研究将复用此处的模型。','Verify the layers and distributions before starting.','Vérifiez les couches et distributions avant de démarrer.'):t('研究固定分类头下的表征压缩。先确定问题与探索范围，再检查模型。','Test representation compression with a fixed classifier.','Testez la compression avec un classifieur fixe.')}}</p></div>
   <StudyMode v-if="!prepared" :open="false"/>
   <Steps v-else size="small" :current="prepared?1:0" :items="[{title:t('研究材料','Inputs','Données')},{title:t('初始化','Initialize','Initialiser')},{title:t('启动研究','Run','Lancer')}]"/>
  </div>
  <Alert v-if="src" type="info" show-icon :message="t('已复制问题和实验配置。若原研究包含外部数据、模型或代码，请重新选择对应文件。','Objective and settings copied. Reattach any external data, model or code files.','Objectif et paramètres copiés. Joignez à nouveau les fichiers de données, de modèle ou de code.')"/>
  <Alert v-if="issue" :message="issue" show-icon type="error" closable @close="issue=''"/>
  <div v-if="!prepared" class="build-grid" :inert="working||undefined">
   <section class="panel question-block">
    <div class="row"><h3><ExperimentOutlined/>{{t('研究问题','Question','Question')}}</h3><div class="grow"/><Button type="text" @click="advanced=true"><SettingOutlined/>{{t('实验配置','Configuration','Configuration')}}</Button></div>
    <div class="query-field">
     <Input v-model:value="form.title" :maxlength="100" :bordered="false" :placeholder="t('研究名称（选填）','Study name (optional)','Titre facultatif')" :aria-label="t('研究名称','Study name','Nom de l’étude')"/>
     <Textarea v-model:value="form.question" :maxlength="4000" :bordered="false" :auto-size="{minRows:3,maxRows:8}" :placeholder="t('希望在哪一层，验证什么假设？可以写明保留的维度和对照方法。','Describe the layer, hypothesis and controls.','Précisez la couche, l’hypothèse et les contrôles.')" :aria-label="t('研究问题','Question','Question')" @keydown.ctrl.enter="next"/>
    </div>
    <div class="samples"><small>{{t('从示例填入','Examples','Exemples')}}</small>
     <button v-for="t in templates" :key="t.title" :class="{pick:form.question===t.question}" @click="pick(t)"><img :src="'/icons/icon_'+t.icon+'.png'" alt=""/>{{t.title}}</button>
    </div>
    <div class="matches" v-if="form.question.trim().length>=3">
      <div class="row"><b>{{t('相关研究单元','Related units','Unités liées')}}</b><span class="small-note">{{t('本地预览 · 供选题参考','Local suggestions','Suggestions locales')}}</span></div>
      <span class="muted" v-if="comparing">{{t('检索中…','Searching…','Recherche…')}}</span>
      <p v-else-if="!previews.length">{{previewError||t('未匹配到单元','No match','Aucun résultat')}}</p>
      <details v-for="hit in previews.slice(0,3)" :key="hit.id">
        <summary><span>{{hit.id}}</span> {{hit.title}}</summary>
        <p>{{hit.match?.reason}}</p><Article :content="hit.facets?.problem||hit.summary||''" excerpt/>
        <div v-if="hit.facets?.limit"><b>{{t('边界','Limits','Limites')}}</b><Article :content="hit.facets.limit" excerpt/></div>
      </details>
    </div>
    <SearchPlan v-model:objective="form.objective" v-model:rounds="form.rounds" v-model:minutes="form.max_minutes" :fixed="ratio!=null"/>
   </section>
   <section class="panel materials">
    <div class="row"><h3><DatabaseOutlined/>{{t('研究材料','Inputs','Données')}}</h3><div class="grow"/><button class="text-link" @click="formats=true"><QuestionCircleOutlined/> {{t('导入说明','Import guide','Guide')}}</button></div>
    <div class="source-fields">
     <label>{{t('数据集','Dataset','Jeu de données')}}
     <Select v-model:value="form.dataset" :aria-label="t('实验数据','Data','Données')" :options="status.datasets.map(d=>({label:(d.id==='npz'?'':t('示例','Example','Exemple')+' · ')+datasets[d.id]+(d.available?'':t(' · 未就绪',' · unavailable',' · indisponible')),value:d.id,disabled:!d.available}))"/></label>
     <label>{{t('随机种子','Random seed','Graine aléatoire')}} <InputNumber v-model:value="form.seed" :min="0" :max="4294967292" :precision="0" :placeholder="form.dataset==='npz'?t('从 NPZ 读取','From NPZ','Du NPZ'):t('沿用示例','From example','Selon l’exemple')"/></label>
    </div>
    <p v-if="form.dataset==='npz'">{{t('请在 NPZ 中保留原划分，用 role 标记 fit、diagnosis 和 target。','Preserve the original NPZ partitions using fit, diagnosis and target in role.','Conservez les partitions du NPZ dans role (fit, diagnosis, target).')}}</p>
    <p v-else>{{selected?.description}}</p>
    <template v-for="s in slots" :key="s.key">
     <div v-if="s.key!=='data'||form.dataset==='npz'" class="material">
      <Upload v-if="!files[s.key]" :accept="s.accept" :before-upload="(f:File)=>assign(s.key,f)" :show-upload-list="false">
       <button class="material-row"><component :is="s.icon"/><span><b>{{s.title}}</b> <small>{{s.key==='data'?t('必填','Required','Requis'):t('选填','Optional','Facultatif')}}</small><em>{{s.hint}}</em></span><CloudUploadOutlined/></button>
      </Upload>
      <div v-else class="material-row set"><CheckCircleFilled/><span class="clip"><b>{{files[s.key]?.name}}</b><em>{{s.title}} · {{(files[s.key]!.size/1024).toFixed(1)}} KB</em></span><Button type="text" :aria-label="t('移除','Remove ','Retirer ')+s.title" @click="assign(s.key)"><CloseOutlined/></Button></div>
     </div>
    </template>
    <div v-if="form.dataset==='npz'" class="material-note">{{t('请附已训练权重，或在 Z、y 之外提供固定分类头 W、b。原始种子 seed 可写在 NPZ 中或手动填写。','Supply trained weights or include W and b with Z and y. Provide the original seed in the NPZ or enter it here.','Joignez les poids appris ou W et b avec Z et y. Indiquez la graine d’origine dans le NPZ ou ici.')}}</div>
    <div v-else class="material-note">{{files.code?t('静态解析层声明，不执行上传脚本。','Static code inspection only.','Lecture statique du code.'):files.model?t('初始化将核对输入、权重和类别数。','Check weights and class counts.','Vérifier les poids et les classes.'):t('可直接用内置数据初始化，无需上传模型。','Built-in data needs no weights.','Les données intégrées suffisent.')}}</div>
    <div class="goal-line">
      <div><h3>{{t('证据目标','Goal','Objectif')}}</h3><p>{{form.goal==='intervention'?t('通过诊断和对照后，另用一次独立留出试验验证。','Validate on a holdout if eligible.','Valider sur une réserve si admissible.'):t('只探索诊断集，保留独立目标数据。','Keep holdout untouched.','Réserver le jeu de validation.')}}</p></div>
      <Segmented v-model:value="form.goal" :options="[{label:t('仅诊断','Diagnose','Diagnostic'),value:'diagnosis'},{label:t('诊断与干预','Intervene','Intervention'),value:'intervention'}]"/>
    </div>
   </section>
  </div>
  <template v-else>
   <div class="row ready-strip">
    <CheckCircleFilled/><b>{{prepared.data.card.model_source==='imported'?t('权重已载入','Weights loaded','Poids chargés'):prepared.data.card.model_source==='trained'?t('拟合完成','Fitted','Ajusté'):t('模型就绪','Model ready','Modèle prêt')}}</b>
    <span>{{prepared.data.card.model}} · {{t('种子','Seed','Graine')}} {{prepared.data.card.seed}}</span>
    <span v-if="prepared.data.card.code">{{prepared.data.card.code.summary}}</span>
    <div class="grow"/><Button type="link" :disabled="working" @click="discard">{{t('返回修改','Edit','Modifier')}}</Button>
   </div>
   <Viewer :id="prepared.id" :initial="prepared.data" :online="online&&settings.connected"/>
  </template>
  <div class="launch-row panel">
   <div><div class="row"><ThunderboltFilled/><b>{{form.mode==='offline'?t('离线规划','Offline','Hors ligne'):settings.model}}</b><span class="small-note">{{form.mode==='model'?t('仅在线模型','Online only','En ligne'):form.mode==='auto'?t('允许离线接续','Offline fallback','Relais hors ligne'):t('本机运行','Local','Local')}} · {{objectiveTitle(form.objective)}} · {{t('最多 '+form.rounds+' 轮','Up to '+form.rounds+' rounds',form.rounds+' tours max.')}}{{form.max_minutes?' · '+form.max_minutes+' min':''}}</span><button class="text-link" :disabled="working" @click="emit('settings')">{{t('本地设置','Settings','Paramètres')}}</button></div>
    <p>{{online?t('模型将收到研究问题、方法片段与统计摘要。权重、代码和原始样本保留在本机。','The model receives your question, method excerpts and summary statistics. Weights, code and samples stay local.','Le modèle reçoit la question, des extraits et les statistiques. Les poids, le code et les données restent sur cet appareil.'):t('离线规划不使用外部服务。','No external service is used.','Aucun service externe.')}}</p></div>
   <Button v-if="prepared" :disabled="working" @click="discard"><ArrowLeftOutlined/>{{t('上一步','Back','Retour')}}</Button>
   <Button type="primary" size="large" :loading="working" :disabled="!valid" @click="next">{{prepared?t('开始研究','Start study','Démarrer'):working?t('正在初始化','Preparing','Préparation'):t('初始化模型','Initialize','Initialiser')}}<ArrowRightOutlined/></Button>
  </div>
  <Drawer v-model:open="formats" :title="t('导入说明','Import guide','Guide')" :width="ui.secondary?680:536">
   <div class="prefs import-guide">
    <h3><DatabaseOutlined/>{{t('数据与表征','Data and representations','Données et représentations')}}</h3>
    <p>{{t('直接使用 Digits 或 KMNIST，也可以上传 NPZ 文件，包含二维输入 X 或目标层表征 Z，以及一维类别标签 y。样本按行排列。','Use Digits, KMNIST or an NPZ with a two-dimensional input X or representation Z and a vector of labels y. Each row is one sample.','Utilisez Digits, KMNIST ou un NPZ avec une matrice X ou Z et un vecteur d’étiquettes y. Une ligne par exemple.')}}</p>
    <p>{{t('请用 role 标记既有 fit、diagnosis、target 分区。若仅有训练与测试分区，请使用自主实验。','Use role to mark existing fit, diagnosis and target rows. For train/test data, use autonomous experiments.','Identifiez les partitions fit, diagnosis et target dans role. Pour train/test, utilisez les expériences autonomes.')}}</p>
    <p>{{t('如果要研究大型网络，将指定层的输出导出为 Z，并配上该层的固定分类头。','For larger networks, export the layer output as Z and attach its fixed classifier.','Pour les grands réseaux, exportez la sortie en Z et joignez le classifieur fixe.')}}</p>
    <h3><ApartmentOutlined/>{{t('模型权重','Weights','Poids')}}</h3>
    <p>{{t('权重文件接受 NPZ 或 Safetensors。线性分类头使用 W 和 b，带一个 ReLU 隐藏层时再加入 input_weights 和 input_bias。','Use NPZ or Safetensors. Supply W and b for a linear head, plus input_weights and input_bias for one hidden ReLU layer.','Formats NPZ ou Safetensors. Fournissez W et b pour une tête linéaire. Ajoutez input_weights et input_bias pour une couche cachée ReLU.')}}</p>
    <p>{{t('以 Digits 的 64 维输入、48 维隐藏层和 10 个类别为例','Digits example with 64 inputs, 48 hidden units and 10 classes','Exemple Digits avec 64 entrées, 48 unités cachées et 10 classes')}}</p>
    <pre>input_weights   [64, 48]   0.weight [48, 64]
input_bias      [48]       0.bias   [48]
W               [48, 10]   2.weight [10, 48]
b               [10]       2.bias   [10]</pre>
    <p>{{t('左侧为 NumPy 命名，右侧为 PyTorch 命名，任选一组。请确认外部模型训练和选参没有使用留出样本。','Choose either the NumPy names (left) or PyTorch names (right). Check that the holdout was excluded from training and tuning.','Utilisez les noms NumPy (gauche) ou PyTorch (droite). Vérifiez que la réserve est exclue de l’entraînement et du réglage.')}}</p>
    <h3><CodeOutlined/>{{t('模型代码','Code','Code')}}</h3>
    <p>{{t('上传 Python 文件或 ZIP，静态读取 Sequential 中的层声明。导入代码不会执行其中的训练或自定义 forward。','Upload Python or ZIP. This viewer reads Sequential layer declarations without running training or custom forward code.','Importez Python ou ZIP pour lire les couches Sequential sans exécuter l’entraînement ni une méthode forward personnalisée.')}}</p>
    <pre>from torch import nn
model = nn.Sequential(
    nn.Linear(64, 48), nn.ReLU(),
    nn.Linear(48, 10)
)</pre>
    <p>{{t('未识别到支持的声明时只展示代码结构。初始化后可核对实际使用的层、权重来源及参数量。','If no compatible declarations are found, only the code structure appears. After initialization, check layers, weight sources and parameter counts.','Si aucune déclaration n’est reconnue, seule la structure s’affiche. Vérifiez couches, provenance et paramètres après initialisation.')}}</p>
   </div>
  </Drawer>
  <Drawer v-model:open="advanced" :title="t('实验配置','Configuration','Configuration')" :width="ui.secondary?620:440">
   <div class="prefs config-panel">
    <label>{{t('规划方式','Planner','Planification')}}<Select v-model:value="form.mode" :options="[{label:t('仅在线模型 · 未连接时暂停','Online only','En ligne uniquement'),value:'model'},{label:t('自动 · 允许离线接续','Auto · offline fallback','Auto · relais hors ligne'),value:'auto'},{label:t('离线','Offline','Hors ligne'),value:'offline'}]"/></label>
    <label>{{t('方法偏好','Method preference','Méthode préférée')}}<Select v-model:value="form.strategy" :options="[{label:t('自主选择','Automatic','Automatique'),value:'auto'},{label:t('低秩投影','Low-rank','Rang faible'),value:'subspace'},{label:t('通道筛选','Channel selection','Canaux'),value:'channel'}]"/></label>
    <label>{{t('维度保留比例','Dimensions retained','Dimensions gardées')}} (%)<InputNumber :value="ratio ?? undefined" @update:value="v=>ratio=v==null?null:Number(v)" :min="10" :max="90" :precision="0" :placeholder="t('由研究问题或模型确定','Automatic','Automatique')"/></label>
    <p class="small-note">{{t('留空时按问题或探索目标分配维数。填写比例会固定所有轮次的维数。','Enter a ratio to fix the rank across all rounds.','Un taux fixe la dimension pour tous les tours.')}}</p>

   </div>
   <template #footer><div class="row end"><Button type="primary" @click="advanced=false">{{t('完成配置','Done','Terminé')}}</Button></div></template>
  </Drawer>
 </div>
</template>
<style scoped>
.page.builder:not(.review){padding:var(--desk-top) var(--desk-gutter);max-width:1860px;display:flex;flex-direction:column;height:100%;min-height:590px}
.builder:not(.review) .build-title{flex-direction:row;align-items:center}
.builder:not(.review) .build-title>div:first-child{max-width:none;min-width:0}
.build-title :deep(.ol-mode){flex:none;max-width:50%}
.build-title{margin:0 0 var(--desk-gap);gap:18px;flex:none}
.build-title h1{display:flex;align-items:center;gap:11px;font-size:22px}
.build-title h1 .anticon,.import-guide h3 .anticon{color:var(--accent)}
.build-title p{font-size:13px}
.build-title :deep(.ol-mode a){padding:7px 14px}
.build-grid{grid-template-columns:minmax(0,1.6fr) minmax(364px,1fr);grid-template-rows:minmax(0,1fr);flex:1;min-height:0;gap:var(--desk-gap)}
.build-grid>.panel{padding:clamp(18px,1.45vw,27px);overflow:auto;overscroll-behavior:contain;min-height:0}
.build-grid>.panel>*{flex:none}
.build-grid>.panel>.row:first-child{min-height:34px}
.build-grid h3{font-size:15px}
.question-block .ant-btn-text{margin:0;padding-inline:6px}
.question-block .matches summary{white-space:normal;overflow-wrap:anywhere}
.question-block .query-field{margin-top:14px;background:#fff}
.query-field:focus-within{border-color:var(--accent);box-shadow:0 0 0 3px var(--halo)}
.samples button:hover,.samples button.pick,.material-row:hover{border-color:var(--accent);color:var(--tint);background:var(--soft)}
.source-fields{display:grid;grid-template-columns:1.35fr 1fr;gap:12px;margin-top:14px}
.source-fields label{display:flex;flex-direction:column;justify-content:space-between;gap:7px;min-width:0;margin:0}
.source-fields label>*{width:100%}
.goal-line{margin-top:16px;padding-top:15px;gap:10px}
.goal-line .ant-segmented{width:100%;flex-shrink:1}
.goal-line :deep(.ant-segmented-item){flex:1;min-width:0;margin:0}
.goal-line :deep(.ant-segmented-item-label){white-space:normal;line-height:1.5;padding:6px}
.goal-line p{margin-bottom:0}
.material-note{margin-top:0;padding-top:10px}
.material-row{border:1px solid var(--line);background:#f9fbfe;text-align:left;padding:10px 13px}
.material-row .anticon:first-child{background:var(--soft);color:var(--accent)}
.material{margin-top:9px}
.builder:not(.review) .launch-row{flex-wrap:nowrap;gap:14px;margin:var(--desk-gap) 0 0;padding:14px clamp(18px,1.45vw,27px);flex:none}
.launch-row>div:first-child{min-width:0}
.launch-row .row{flex-wrap:wrap;row-gap:4px}
.launch-row .ant-btn{flex:none}
.matches{margin-top:14px}
.import-guide h3{margin-bottom:10px;font-size:15px}
.import-guide h3:not(:first-child){margin-top:16px;padding-top:16px}
.import-guide p{line-height:1.65}
.import-guide pre{padding:12px 15px;background:var(--canvas);border:1px solid var(--line);color:var(--ink)}
.config-panel label{font-size:14px;margin:0 0 16px}
@media(max-width:1368px){
 .build-grid{grid-template-columns:minmax(0,1.54fr) minmax(350px,1fr)}
 .samples{gap:6px}
 .samples button{font-size:12px;padding:6px}
}
@media(max-height:835px){
 .build-grid>.panel{padding:12px 18px}
 .question-block .query-field{margin:8px 0 10px;padding:9px 13px 11px}
 .query-field input.ant-input{padding-bottom:9px;font-size:16px}
 .query-field textarea.ant-input{margin-top:8px}
 .material-row{padding:7px 10px}
 .source-fields{margin-top:8px}
 .material{margin-top:7px}
 .goal-line{margin-top:10px;padding-top:10px;gap:8px}
 .builder:not(.review) .launch-row{padding:10px 18px}
}
</style>
