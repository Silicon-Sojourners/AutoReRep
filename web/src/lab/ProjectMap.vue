<script setup lang="ts">
import {computed,nextTick,ref,watch} from 'vue'
import {Button,Drawer,Input,Tree} from 'ant-design-vue'
import {ApartmentOutlined,ArrowRightOutlined,BookOutlined,CodeOutlined,DeploymentUnitOutlined,FileSearchOutlined,NodeIndexOutlined,SearchOutlined,AimOutlined} from '@ant-design/icons-vue'
import {t,locale} from '../i18n'
import Article from '../components/Article.vue'
import ProjectScan from '../intake/ProjectScan.vue'
import PythonSource from './PythonSource.vue'
import EntryTrace from './EntryTrace.vue'
import {decimal,intervention,moduleTree,verdict,tone,type Takeover,type TorchProject,type Trial} from './model'

const props=defineProps<{project:TorchProject,model?:Takeover,trial?:Trial}>()
const emit=defineEmits<{visit:[view:string,id?:string],knowledge:[id:string]}>()
const plan=computed(()=>props.trial?.plan)
const pane=ref<''|'source'|'modules'|'tree'>('')
const title=computed(()=>({
 source:t('接管代码','Integration code','Code d’intégration'),
 modules:t('原工程结构','Source structure','Structure source'),
 tree:t('模块层级','Module tree','Arbre des modules'),
 '':''
})[pane.value])
const filter=ref(''),list=ref<HTMLElement>()
const layers=computed(()=>props.model?.layers??[])
const tree=computed(()=>moduleTree(layers.value))
const rows=computed(()=>{
 const q=filter.value.toLowerCase().trim()
 return layers.value.map((row,index)=>({...row,index})).filter(row=>!q||[row.name,row.type].some(s=>s.toLowerCase().includes(q)))
})
const peak=computed(()=>Math.max(1,...layers.value.map(r=>r.parameters)))
const site=computed(()=>layers.value.find(r=>r.name===plan.value?.site))
const inspected=ref<number>()
async function focusSite(row?:number){
 filter.value='';pane.value='';inspected.value=row
 await nextTick()
 const box=list.value,active=box?.querySelector<HTMLElement>(row==null?'[aria-current=true]':'[data-index="'+row+'"]')
 if(!box)return
 const center=active?active.offsetTop-(box.clientHeight-active.clientHeight)/2:0
 box.scrollTop=Array.from(box.querySelectorAll<HTMLElement>('.tk-grid')).filter(row=>row.offsetTop<=center).at(-1)?.offsetTop||0
}
watch([list,()=>props.trial?.id,()=>site.value?.name],()=>focusSite(),{flush:'post'})
</script>
<template>
 <section class="tk-layout">
  <header class="panel tk-head">
   <DeploymentUnitOutlined/>
   <div class="grow">
    <h2>{{model?.model||t('原始工程','Source project','Projet source')}}</h2>
    <small v-if="model">{{model.parameters.toLocaleString(locale())}} {{t('参数','parameters','paramètres')}} ·
     {{model.checkpoint?t('已加载权重','Checkpoint loaded','Poids chargés')+' '+project.checkpoint?.toUpperCase():t('工程初始化','Project initialization','Initialisation du projet')}}
    </small>
    <small v-else>{{t('已提取结构摘要，尚无实测网络。','Structure extracted. No measured layers yet.','Structure extraite. Pas encore de couches mesurées.')}}</small>
   </div>
   <template v-if="model">
    <div><small>{{t('优化器','Optimizer','Optimiseur')}}</small><b>{{model.optimizer}}</b></div>
    <div><small>{{t('学习率','Learning rate','Taux d’apprentissage')}}</small><b>{{decimal(model.lr)}}</b></div>
    <div><small>{{t('批量大小','Batch size','Taille du lot')}}</small><b>{{model.batch_size}}</b></div>
   </template>
   <div class="tk-actions">
    <Button @click="pane='modules'"><FileSearchOutlined/>{{t('原工程结构','Source structure','Structure source')}}</Button>
    <Button v-if="model?.source" @click="pane='source'"><CodeOutlined/>{{t('接管代码','Integration code','Code d’intégration')}}</Button>
   </div>
  </header>
  <section v-if="!model" class="panel ol-body tk-pending"><ProjectScan :facts="project"/></section>
  <template v-else>
   <EntryTrace v-if="model.native_trace" class="tk-full" :entry="model.entry" :trace="model.native_trace"/>
   <section class="panel tk-network">
    <div class="tk-controls">
     <h3><ApartmentOutlined/>{{t('拟合区前向','Fit forward pass','Propagation sur le jeu d’entraînement')}} <small>{{layers.length}}</small></h3>
     <Input v-if="layers.length>6" v-model:value="filter" allow-clear :placeholder="t('查找模块','Find module','Rechercher')" :aria-label="t('查找模块','Find module','Rechercher')"><template #prefix><SearchOutlined/></template></Input>
     <Button size="small" class="tk-tree-open" @click="pane='tree'">{{t('模块层级','Module tree','Arbre des modules')}}</Button>
     <Button size="small" @click="emit('visit','visual',trial?.id)">{{t('可视化','Visual lab','Visualisation')}} <ArrowRightOutlined/></Button>
     <Button v-if="site" type="link" size="small" @click="focusSite()"><AimOutlined/>{{t('定位干预','Locate site','Localiser')}}</Button>
    </div>
    <div class="tk-grid tk-legend">
     <span>#</span><span>{{t('模块 / 算子','Module / type','Module / type')}}</span>
     <span>{{t('单样本输出','Per sample','Par exemple')}}</span>
     <span>{{t('自身参数','Own parameters','Paramètres directs')}}</span>
    </div>
    <ol ref="list" tabindex="0" class="tk-list" :aria-label="t('实测模块','Measured modules','Modules observés')">
     <li v-for="row in rows" :key="row.index" class="tk-grid" :data-index="row.index" :class="{inspected:inspected===row.index}" :aria-current="row.name===site?.name">
      <span class="tk-idx"><AimOutlined v-if="row.name===site?.name"/><template v-else>{{String(row.index+1).padStart(2,'0')}}</template></span>
      <div><code>{{row.name}}</code><small>{{row.type}}</small></div>
      <span class="tk-shape">{{row.shape.join(' × ')||t('标量','Scalar','Scalaire')}}
       <small v-if="row.std!=null" :title="t('均值与标准差','Mean and standard deviation','Moyenne et écart-type')">μ {{decimal(row.mean)}} · σ {{decimal(row.std)}}</small>
      </span>
      <span class="tk-count">{{row.parameters.toLocaleString(locale())}}<i><em :style="{width:row.parameters/peak*100+'%'}"/></i></span>
     </li>
     <li v-if="!rows.length" class="tk-note">{{t('没有符合条件的模块。','No matching modules.','Aucun module correspondant.')}}</li>
    </ol>
    <p class="tk-note">{{t('按前向返回顺序，仅列出调用一次且输出批量浮点张量的模块。元组取首项。','In return order. Only modules called once with a batched floating-point output are shown. Tuples use the first item.','Par ordre de retour. Modules appelés une fois avec sortie flottante par lot. Pour les tuples, seul le premier élément est retenu.')}}</p>
    <div v-if="model.gradient_norm!=null" class="tk-probe">
     <span><small>{{t('拟合区试步','Fit dry run','Essai d’entraînement')}}</small><b>n = {{model.probe_rows}}</b></span>
     <span><small>{{t('初始损失','Initial loss','Perte initiale')}}</small><b>{{decimal(model.loss)}}</b></span>
     <span><small>{{t('梯度范数','Gradient norm','Norme du gradient')}}</small><b>{{decimal(model.gradient_norm)}}</b></span>
     <span><small>{{t('可训练参数','Trainable parameters','Paramètres entraînables')}}</small><b>{{model.trainable?.toLocaleString(locale())}}</b></span>
    </div>
   </section>
   <div class="ol-stack">
    <section v-if="plan&&trial" class="panel ol-body tk-design">
     <div class="row">
      <h3><NodeIndexOutlined/>{{trial.id}} · {{intervention(plan.mode)}}</h3>
      <span class="ol-verdict" :class="tone(trial.audit)">{{verdict(trial.audit)}}{{trial.audit?.level?' · '+trial.audit.level:''}}</span>
     </div>
     <div v-if="plan.site" class="tk-site">
      <code>{{plan.site}}</code><span v-if="site">{{site.type}} · {{t('输出','Output','Sortie')}} {{site.shape.join(' × ')||t('标量','Scalar','Scalaire')}}</span>
      <template v-if="plan.mode==='gradient'">
       <span class="tk-weight" v-for="(dims,key) in site?.weights" :key="key">{{t('可训练权重','Trainable weight','Poids entraînable')}} · {{key}} {{dims.join(' × ')}}</span>
      </template>
     </div>
     <button class="text-link tk-unit" @click="emit('knowledge',plan.unit_id)"><BookOutlined/>{{plan.unit_title}} <ArrowRightOutlined/></button>
     <p class="ol-help" v-if="plan.source_use">{{plan.source_use==='operator'?t('登记使用所引算子','Registered operator','Opérateur déclaré'):t('原理启发','Analogy','Analogie')}} · {{t('组件校准样本','Calibration rows','Échantillons de calibrage')}} {{plan.calibration_rows}}</p>
     <p v-if="plan.condition_on_input" class="ol-help"><code>f(h, x)</code> · {{t('该层激活和当前样本的模型输入','Layer activation and current model input','Activation et entrée de l’exemple courant')}}</p>
     <Article v-if="plan.principle" :content="plan.principle"/>
     <h4>{{t('算法增量','Algorithmic contribution','Apport algorithmique')}}</h4>
     <Article :content="plan.invention||plan.adaptation"/>
     <details v-if="plan.counterexample"><summary>{{t('怎样推翻前提','Falsifying the premise','Réfuter la prémisse')}}</summary><Article :content="plan.counterexample"/>
      <p class="ol-help" v-if="plan.counterexample_expected!=null">{{t('反例登记预期值','Registered counterexample value','Valeur prévue du contre-exemple')}} · {{decimal(plan.counterexample_expected)}}</p>
     </details>
     <div class="tk-actions">
      <Button @click="emit('visit','code',trial.from||trial.id)"><CodeOutlined/>{{t('算法代码','Algorithm code','Algorithme')}}</Button>
      <Button v-if="trial.audit" type="primary" @click="emit('visit','evidence',trial.id)">{{t('核对证据','View evidence','Voir les preuves')}}<ArrowRightOutlined/></Button>
     </div>
    </section>
    <section class="panel ol-body tk-recipe">
     <h3><DeploymentUnitOutlined/>{{t('接管记录','Integration record','Intégration')}}</h3>
     <code>{{model.entry}}</code>
     <p v-if="model.module" class="ol-help">{{t('实测类型','Observed type','Type observé')}} · {{model.module}}.{{model.model}}</p>
     <h4>{{t('Agent 接管说明','Agent explanation','Explication de l’agent')}}</h4>
     <Article :content="model.reason"/>
     <h4>{{t('Agent 描述的训练配方','Training recipe described by the agent','Entraînement décrit par l’agent')}}</h4>
     <Article v-if="model.objective" class="ol-help" :content="model.objective"/>
     <p v-if="model.objective" class="ol-help">{{model.shuffle?t('打乱样本','Shuffled','Ordre aléatoire'):t('顺序训练','Sequential','Ordre séquentiel')}}<template v-if="model.scheduler"> · {{model.scheduler}}</template></p>
     <p v-if="model.reconstruct_input" class="ol-help">{{t('原生自重建 · 未向训练、校准、内验及探查提供干净目标','Input reconstruction · clean targets excluded from training, calibration, validation and probes','Auto-reconstruction · cibles propres exclues de l’entraînement, du calibrage, de la validation et des sondes')}}</p>
     <Article :content="model.recipe"/>
     <details v-if="model.review">
      <summary>{{t('Agent 复核意见 · 工程与训练配方','Agent review of project and recipe','Avis de l’agent sur le projet et l’entraînement')}}</summary>
      <Article :content="model.review"/>
     </details>
    </section>
   </div>
  </template>
 </section>
 <Drawer :open="!!pane" :width="pane==='source'?840:630" :title="title" @close="pane=''">
  <template v-if="pane==='tree'&&model">
   <h3><ApartmentOutlined/>{{model.model}}</h3>
   <p class="tk-note">{{t('按实测模块名组织，层级表示归属。选择模块可定位该次前向。','Grouped by module path. Select a measured module to find its forward output.','Arborescence des modules observés. Sélectionnez un module pour retrouver sa sortie.')}}</p>
   <Tree class="tk-tree" block-node default-expand-all :tree-data="tree" :selected-keys="site?[site.name]:[]" :show-line="{showLeafIcon:false}"
    @select="(_,info)=>focusSite(layers.findIndex(r=>r.name===info.node.key))">
    <template #title="node">
     <span class="tk-path"><code :title="node.key">{{node.title}}</code>
      <template v-if="node.row!=null"><span>{{layers[node.row].type}}</span>
       <b v-if="site?.name===node.key"><AimOutlined/> {{intervention(plan?.mode)}}</b>
       <small>{{layers[node.row].shape.join(' × ')}}</small>
      </template>
     </span>
    </template>
   </Tree>
  </template>
  <template v-if="pane==='source'&&model">
   <h3>{{model.model}}</h3>
   <p class="tk-note">{{t('由 Agent 编写','Written by the agent','Écrit par l’agent')}} · {{model.attempts}} {{t('次尝试','attempts','tentatives')}}</p>
   <PythonSource :text="model.source"/>
  </template>
  <template v-else-if="pane==='modules'">
   <ProjectScan :facts="project"/>
   <p class="tk-note">{{t('以下为静态分析提取的结构摘要。','Static analysis summary.','Résumé de l’analyse statique.')}} <template v-if="project.omitted">{{t('未纳入摘要','Omitted','Omis')}} · {{project.omitted}}</template></p>
   <details class="tk-module" v-for="(module,i) in project.modules" :key="module.module" :open="i===0">
    <summary>{{module.module}}</summary>
    <template v-for="entry in module.classes" :key="entry.name">
     <h4>{{entry.name}}<span v-if="entry.bases.length"> ({{entry.bases.join(', ')}})</span></h4>
     <code v-for="(sig,j) in entry.methods" :key="j">{{sig}}</code>
    </template>
    <template v-for="[title,parts] in [
      [t('函数','Functions','Fonctions'),module.functions],
      [t('训练设置','Settings','Paramètres'),module.constants],
      [t('实例','Instances','Instances'),module.instances],
      [t('调用线索','Call sites','Appels'),module.calls],
      [t('导入','Imports','Imports'),module.imports]
     ] as const" :key="title">
     <template v-if="parts.length"><h4>{{title}}</h4><code v-for="(part,j) in parts" :key="j">{{part}}</code></template>
    </template>
   </details>
  </template>
 </Drawer>
</template>
<style scoped>
.tk-layout{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(340px,1fr);align-items:start;gap:18px}
.ol-progress+.tk-layout{margin-top:16px}
@media(min-height:820px){.tk-network{position:sticky;top:16px}}
.tk-layout>.panel{margin:0;min-width:0;overflow-wrap:anywhere}
.tk-head,.tk-controls,.tk-actions,.tk-site{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
.tk-head,.tk-pending,.tk-full{grid-column:1/-1}
.tk-head{gap:13px clamp(16px,1.7vw,30px);padding:16px var(--pad)}
.tk-head>.anticon{color:var(--accent);font-size:27px}
.tk-head .grow{flex:1 1 12em}
.tk-head h2{margin:0;font-size:19px;line-height:1.4}
.tk-head b{display:block;font-size:15px;font-weight:600}
.tk-layout small{font-size:12px;color:var(--muted);font-weight:400}
.tk-controls{padding:16px var(--pad) 12px}
.tk-controls h3{margin-right:auto}
.tk-controls .ant-input-affix-wrapper{width:min(100%,168px)}
.tk-controls .anticon,.tk-unit .anticon{color:var(--accent)}
.tk-grid{display:grid;grid-template-columns:30px minmax(0,1.35fr) minmax(0,1.15fr) minmax(65px,.65fr);align-items:center;gap:14px;padding:10px var(--pad)}
.tk-grid>span:last-child{text-align:right}
.tk-legend{font-size:12px;background:var(--canvas);color:var(--muted)}
.tk-list{position:relative;margin:0;padding:0;max-height:clamp(300px,calc(100dvh - 576px),680px);overflow:auto}
.tk-list li{font-size:13px;border-top:1px solid var(--line);line-height:1.5}
.tk-list li[aria-current=true]{background:var(--soft);box-shadow:inset 4px 0 var(--accent)}
.tk-list li.inspected:not([aria-current=true]){background:var(--canvas);box-shadow:inset 4px 0 var(--muted)}
.tk-idx{font-size:12px;align-self:stretch;color:var(--muted);display:grid;place-items:center}
.tk-idx .anticon{color:var(--accent);font-size:19px}
.tk-list [aria-current=true] code{color:var(--tint)}
.tk-list small,.tk-module code,.tk-recipe code{display:block}
.tk-list code,.tk-site code{font-size:14px;font-weight:600}
.tk-count i,.tk-count em{display:block;height:5px;border-radius:4px}
.tk-count i{background:#e2e8f1;margin-top:4px}
.tk-count em{background:var(--accent)}
.tk-note{font-size:12px;color:var(--muted);line-height:1.7;padding:12px 0}
.tk-network .tk-note{padding-inline:var(--pad);border-top:1px solid var(--line)}
.tk-probe{display:flex;gap:8px 18px;flex-wrap:wrap;justify-content:space-between;background:var(--canvas);padding:12px var(--pad);border-radius:0 0 12px 12px}
.tk-probe span{flex:1 1 6em}
.tk-probe b{display:block}
.tk-design .row{justify-content:space-between;flex-wrap:wrap}
.tk-site,.tk-recipe>code{margin:13px 0;padding:10px 13px;background:var(--soft);border-radius:7px;color:var(--tint);font-size:13px;overflow-wrap:anywhere;justify-content:space-between}
.tk-unit{display:flex;align-items:center;gap:5px;margin:2px 0 10px;overflow-wrap:anywhere}
.tk-unit .anticon{margin-right:6px}
.tk-design .tk-actions{margin-top:16px}
.tk-weight{flex-basis:100%;font-size:12px}
.tk-module{padding:13px 0;border-top:1px solid var(--line);overflow-wrap:anywhere}
.tk-module summary{font-weight:600;color:var(--tint);cursor:pointer}
.tk-module h4{margin:14px 0 4px;color:var(--ink)}
.tk-module code{padding:3px 9px;background:var(--canvas);color:var(--text);font-size:13px}
.tk-tree :deep(.ant-tree-node-content-wrapper){min-width:0;padding-block:6px}
.tk-tree :deep(.ant-tree-switcher){padding-top:6px}
.tk-tree :deep(.ant-tree-node-selected){background:var(--soft)}
.tk-path{display:flex;gap:6px 14px;align-items:center;flex-wrap:wrap;font-size:13px;color:var(--muted);overflow-wrap:anywhere}
.tk-path b{color:var(--tint);font-size:12px}
.tk-path code{font-size:14px;font-weight:600;color:var(--ink)}
.tk-path small{margin-left:auto;font-size:13px}
@media(max-width:1180px){.tk-layout{grid-template-columns:minmax(0,1.1fr) minmax(315px,1fr)}.tk-grid{padding-inline:14px;gap:10px}}
</style>
