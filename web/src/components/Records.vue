<script setup lang="ts">
import {t} from "../i18n"
import { watch,ref,computed, nextTick, onMounted } from 'vue'
import { Input,Button,Segmented,Select,Dropdown,Menu,MenuItem,Empty } from 'ant-design-vue'
import {verifiedDemo} from '../lab/views'
import PaperResults from '../gallery/PaperResults.vue'
import TaskResults from '../gallery/TaskResults.vue'
import Article from './Article.vue'
import { goalLabel,decimal,measure } from '../lab/model'
import { SearchOutlined, ExperimentOutlined, PlusOutlined, MoreOutlined, DeleteOutlined, CopyOutlined, FileMarkdownOutlined, PictureOutlined } from '@ant-design/icons-vue'
import { isLive, datasets, states, timestamp } from '../format'
import type { Summary } from '../api'
const props=defineProps<{items:Summary[],demo?:boolean,papers?:boolean,tasks?:boolean}>()
defineEmits<{mode:[value:string],open:[id:string],remove:[run:Summary],create:[],copy:[id:string]}>()
const search=ref(''),status=ref('all')
const field=ref<{focus:()=>void}>()
onMounted(()=>{if(!props.demo&&!props.papers)nextTick(()=>field.value?.focus())})
watch(()=>[props.demo,props.papers,props.tasks].join(),()=>{status.value='all'})
const taskRuns=computed(()=>props.items.filter(r=>r.lab_kind==='taskbench'))
const pretrained=computed(()=>props.items.filter(r=>r.lab_kind==='pretrained'&&r.engine==='openlab'))
const verified=computed(()=>props.items.filter(verifiedDemo))
const editions=computed(()=>['1.0','6.0','5.9'].map(value=>({value,count:verified.value.filter(r=>r.engine_version===value).length})).filter(item=>item.count))
const selectedEdition=ref('')
const edition=computed(()=>editions.value.find(item=>item.value===selectedEdition.value)?.value||editions.value[0]?.value)
const cases=computed(()=>verified.value.filter(r=>r.engine_version===edition.value))
const categories=computed(()=>[
 {value:'all',label:t('返回项目','All projects','Tous les projets')},
 ...(taskRuns.value.length||props.tasks?[{value:'tasks',label:t('任务评测','Task studies','Évaluations')+'  '+taskRuns.value.length}]:[]),
 ...(pretrained.value.length||props.papers?[{value:'papers',label:t('论文实验','Paper studies','Études publiées')+'  '+pretrained.value.length}]:[]),
 {value:'demos',label:t('留出支持','Holdout support','Validation positive')+'  '+verified.value.length}
])
const filtered=computed(()=> (props.papers?pretrained.value:props.demo?cases.value:props.tasks?taskRuns.value:props.items).filter(r=>(status.value==='all'||r.status===status.value) &&
  [r.title,r.presentation?.title,r.presentation?.scope,r.question,r.dataset,r.brief?.title,r.task_id,r.profile,r.model,r.holdout?.metric,r.diagnosis?.metric,datasets[r.dataset],r.engine==='openlab'?goalLabel(r)+' 自主实验 代码实验 Open Lab':''].join(' ').toLowerCase().includes(search.value.trim().toLowerCase())))
</script>
<template>
 <div class="page records">
  <div class="row categories"><h1>{{t('案例集','Case studies','Études de cas')}}</h1><Segmented :options="categories" :value="tasks?'tasks':papers?'papers':demo?'demos':'all'" @change="$emit('mode',String($event))"/><div class="grow"/>
   <Input ref="field" v-model:value="search" :aria-label="t('搜索研究','Find study','Rechercher')" :placeholder="t('搜索名称、问题或数据集','Title, question or dataset','Titre, question ou données')" allow-clear style="width:260px"><template #prefix><SearchOutlined class="muted"/></template></Input>
   <Select v-if="!demo&&!papers" v-model:value="status" :aria-label="t('筛选状态','Status','Statut')" style="width:118px" :options="[{label:t('全部状态','All','Tous'),value:'all'},...Object.entries(states).map(([value,label])=>({value,label}))]"/>
  </div>
  <TaskResults v-if="tasks" :items="filtered"/>
  <PaperResults v-else-if="papers" :items="filtered" :total="pretrained.length" :verified="pretrained.filter(verifiedDemo).length"/>
  <section v-else-if="demo" class="demonstrations">
   <header>
    <img src="/icons/icon_evidence_audit.png" alt="">
    <div><h3>{{t('独立留出支持的干预','Interventions supported on holdout','Interventions validées sur réserve')}}</h3>
    <p>{{t('仅展示本版本已完成且独立留出结论为正的研究。每项分数仅在同一任务内比较。','Completed studies in this version with positive holdout evidence. Compare scores within each task only.','Études terminées de cette version avec validation positive. Comparer les scores au sein de chaque tâche.')}}</p></div>
    <Segmented v-if="editions.length>1" :value="edition" :options="editions.map(item=>({value:item.value,label:(item.value==='1.0'?'':t('归档','Archived','Archive')+' ')+'v'+item.value+' · '+item.count}))" @change="selectedEdition=String($event)"/>
   </header>
   <div class="demo-grid">
    <button v-for="r in filtered" :key="r.id" @click="$emit('open',r.id)">
     <span><b>{{r.presentation?.scope||t('留出支持','Supported','Validée')}}</b> n = {{r.holdout?.n}}</span>
     <h3>{{r.presentation?.title||r.title}}</h3>
     <div class="demo-score">{{measure(r.holdout?.metric)}} · {{t('基线 → 干预','Baseline → Intervention','Référence → Intervention')}}</div>
     <span class="pair"><span class="values">{{decimal(r.holdout?.scores?.baseline)}} → <strong>{{decimal(r.holdout?.scores?.candidate)}}</strong></span>
       <small v-if="(r.holdout?.scores?.baseline??0)>0">{{((r.holdout!.scores!.candidate!/r.holdout!.scores!.baseline!-1)*100).toFixed(2)}}%</small>
     </span>
     <span>{{t('机制对照','Control','Témoin')}} <b>{{decimal(r.holdout?.scores?.control)}}</b></span>
     <Article v-if="r.presentation?.note" class="annotation" :content="r.presentation.note"/>
    </button>
   </div>
   <div v-if="!filtered.length" class="no-cases">
    <Empty :image="Empty.PRESENTED_IMAGE_SIMPLE" :description="t('没有符合条件的研究','No qualifying studies','Aucune étude éligible')">
     <Button v-if="search" @click="search=''">{{t('清除搜索','Clear search','Effacer la recherche')}}</Button>
     <Button v-else href="#workspace">{{t('返回项目','Back to projects','Retour aux projets')}}</Button>
    </Empty>
   </div>
  </section>
  <template v-else>
  <p class="muted">{{t('选择研究继续查看结果，或从更多操作复用配置和导出报告。','Open a study, reuse its settings or export a report.','Ouvrez une étude, reprenez sa configuration ou exportez le rapport.')}}</p>
  <div class="record-table">
    <div class="record-line record-head"><span>{{t('研究名称','Study','Étude')}}</span><span>{{t('数据集','Dataset','Données')}}</span><span>{{t('目标','Goal','Objectif')}}</span><span>{{t('状态','Status','Statut')}}</span><span>{{t('最近更新','Updated','Mise à jour')}}</span></div>
    <div v-for="r in filtered" :key="r.id" class="record-line clickable" @click="$emit('open',r.id)">
      <button class="record-title"><b class="clip">{{ r.title }}</b><span class="clip muted">{{r.question}}</span></button>
      <span class="clip">{{ (r.lab_kind==='taskbench'&&r.brief?.title)||datasets[r.dataset] }}</span><span><template v-if="r.engine==='openlab'"><ExperimentOutlined class="code-mark"/> {{goalLabel(r)}}</template><template v-else>{{ r.goal==='diagnosis'?t('表征诊断','Diagnostics','Diagnostic'):t('干预验证','Intervention','Intervention') }}</template></span><span><i class="beacon" :class="r.status"/>{{ states[r.status] }}</span><span class="muted">{{ timestamp(r.updated_at,true) }}</span>
      <Dropdown :trigger="['click']">
        <Button type="text" :aria-label="t('更多操作','More','Autres actions')" @click.stop><MoreOutlined/></Button>
        <template #overlay><Menu>
          <MenuItem @click="$emit('copy',r.id)"><CopyOutlined/> {{t('复用配置','Reuse settings','Réutiliser')}}</MenuItem>
          <MenuItem v-if="r.engine==='openlab'"><a :href="'#run/'+r.id+'/gallery'"><PictureOutlined/> {{t('样本展厅','Sample gallery','Galerie')}}</a></MenuItem>
          <MenuItem><a :href="'/api/runs/'+r.id+'/report.md'" download><FileMarkdownOutlined/> {{t('导出报告','Export','Exporter')}}</a></MenuItem>
          <MenuItem danger :disabled="isLive(r.status)" @click="$emit('remove',r)"><DeleteOutlined/> {{t('删除研究','Delete study','Supprimer')}}</MenuItem>
        </Menu></template>
      </Dropdown>
    </div>
    <Empty v-if="!filtered.length" :description="items.length?t('没有匹配的研究','No results','Aucun résultat'):t('暂无研究记录','No studies','Aucune étude')"><Button v-if="!items.length" type="primary" @click="$emit('create')"><PlusOutlined/> {{t('新建研究','New study','Nouvelle étude')}}</Button></Empty>
  </div>
  </template>
 </div>
</template>
<style scoped>
.no-cases{min-height:clamp(260px,45vh,530px);display:grid;place-items:center;background:white;border:1px solid var(--line);border-radius:12px}
.no-cases .ant-btn{margin-top:6px}
.categories{flex-wrap:wrap;gap:10px 14px}
.records>.row{flex-wrap:wrap;gap:12px 20px}
.demonstrations header{display:flex;gap:16px;align-items:center;margin:28px 0 20px}
.demonstrations header .ant-segmented{margin-left:auto;flex:none}
.demonstrations img{width:52px;height:52px;object-fit:contain}
.demonstrations p{font-size:13px;color:var(--muted);margin:4px 0 0}
.demo-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:17px}
@media(max-width:1210px){.demo-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
.demo-grid button{display:flex;flex-direction:column;gap:6px;text-align:left;background:var(--panel,#fff);border:1px solid var(--line);border-radius:14px;color:var(--muted);padding:20px;font-size:13px;font-variant-numeric:tabular-nums}
.demo-grid button:hover{border-color:var(--accent);box-shadow:0 8px 24px #1d465411}
.demo-grid button>span{display:flex;width:100%;justify-content:space-between;align-items:center;gap:12px}
.demo-grid button>span:first-child b{padding:3px 9px;border-radius:6px;color:var(--tint);background:var(--soft);font-weight:500}
.demo-grid h3{margin:8px 0 10px;line-height:1.45;overflow-wrap:anywhere}
.pair{font-size:17px;border-bottom:1px solid var(--line);width:100%;padding-bottom:12px;margin-bottom:4px;flex-wrap:wrap}
.pair small{color:var(--tint);font-weight:600}
.annotation{font-size:12px;line-height:1.6;margin-top:4px}
.demo-grid .pair .values{display:inline;width:auto}.pair strong{color:var(--tint);font-size:26px;letter-spacing:-.03em}
.code-mark{font-size:14px;color:var(--accent)}
@media(max-height:820px),(min-width:1211px) and (max-width:1390px){
 .demonstrations header{margin:15px 0 14px;gap:12px}
 .demonstrations img{width:42px;height:42px}
 .demo-grid{gap:12px}
 .demo-grid button{padding:14px 16px;gap:4px}
 .demo-grid h3{margin:5px 0;font-size:16px}
 .demo-grid .pair{font-size:16px;gap:5px;padding-bottom:7px;margin-bottom:1px}
 .pair strong{font-size:23px}
 .annotation{line-height:1.55;margin-top:2px}
}
</style>

