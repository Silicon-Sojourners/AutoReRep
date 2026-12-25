<script setup lang="ts">
import {computed,onMounted,onUnmounted,ref,watch} from 'vue'
import {Alert,Button,Checkbox,Drawer,Empty,Modal,Pagination,Popover,Segmented,Select,Spin,Tooltip} from 'ant-design-vue'
import {ArrowRightOutlined,BarChartOutlined,ColumnWidthOutlined,ExpandOutlined,LeftOutlined,RightOutlined,RobotOutlined,SyncOutlined,InfoCircleOutlined,EyeOutlined} from '@ant-design/icons-vue'
import {api,errorText,type Run} from '../api'
import {t,locale} from '../i18n'
import {isLive} from '../format'
import {decimal,signed} from '../lab/model'
import {outcome,splitName,lossChange,classChange,curatorText,visiblePanels,type Sample,type Gallery,type Choice,type Panel} from './model'
import Article from '../components/Article.vue'
import GalleryAsset from './GalleryAsset.vue'

const props=defineProps<{run:Run,trial?:string}>()
const emit=defineEmits<{visit:[view:string,id?:string]}>()
const gallery=defineModel<Gallery>('gallery')
const waiting=ref(!gallery.value),curating=ref(false),error=ref('')
const hidden=ref<string[]>([]),choice=ref<Choice>('all'),page=ref(1)
const drawer=ref(false),modal=ref(false)
const active=ref({index:0,view:''})
const pageSize=12
const samples=computed(()=>gallery.value?.samples??[])
const available=computed(()=>gallery.value?visiblePanels(gallery.value):[])
const panels=computed(()=>available.value.filter(p=>!hidden.value.includes(p.id)))
const filtered=computed(()=>samples.value.filter(s=>choice.value==='all'||outcome(s)===choice.value))
const visible=computed(()=>filtered.value.slice((page.value-1)*pageSize,page.value*pageSize))
const selected=computed(()=>filtered.value[active.value.index])
const panel=computed(()=>panels.value.find(p=>p.id===active.value.view))
const cols=computed(()=>({'--views':Math.max(panels.value.length,1)}))
const options=computed(()=>{
 const items=[
  {value:'all',label:t('全部','All','Tous')},
  {value:'better',label:gallery.value?.sample_metric?t('误差降低','Error down','Erreur réduite'):t('损失降低','Lower loss','Perte réduite')},
  {value:'worse',label:gallery.value?.sample_metric?t('误差升高','Error up','Erreur accrue'):t('损失升高','Higher loss','Perte accrue')},
  {value:'flat',label:t('持平','Unchanged','Stable')}
 ]
 return items.flatMap(({label,value})=>{
  const count=value==='all'?samples.value.length:samples.value.filter(s=>outcome(s)===value).length
  return count?[{label:label+'  '+count,value}]:[]
 })
})
const label=(v?:number|string)=>typeof v==='number'?decimal(v):v||'—'
const dataSplit=computed(()=>splitName(gallery.value?.split))
const isHoldout=computed(()=>['holdout','target'].includes(gallery.value?.split||''))
const emptyHint=computed(()=>gallery.value?.summary||(isLive(props.run.status)
 ?t('实验完成后在这里查看已记录的样本。','Recorded samples will appear after evaluation.','Les exemples seront disponibles après évaluation.')
 :t('没有可展示的逐例输出。可在研究结果页查看已有的统计记录。','No observations available. Review aggregate results instead.','Aucun exemple disponible. Consulter les résultats agrégés.')))
const agentName=computed(()=>t('结果整理 Agent','Results agent','Agent de synthèse'))
const changeLabel=computed(()=>gallery.value?.sample_metric?gallery.value.sample_metric+' Δ':t('损失变化','Loss Δ','Δ perte'))
let revision=0
async function load(curate=false){
 if(curating.value)return
 const ticket=++revision
 error.value=''
 if(curate)curating.value=true
 else waiting.value=true
 try{
  const data=await api.gallery(props.run.id,curate,props.trial||(curate?gallery.value?.trial:undefined))
  if(ticket!==revision)return
  gallery.value=data
  page.value=1;choice.value='all';hidden.value=[];modal.value=false
 } catch(e){if(ticket===revision)error.value=errorText(e)}
 finally{if(ticket===revision){waiting.value=false;curating.value=false}}
}
onMounted(()=>{if(!gallery.value||isLive(props.run.status)||(props.run.lab?.kind==='taskbench'&&props.trial!==gallery.value.trial))load()})
onUnmounted(()=>{revision++})
watch(()=>props.trial,()=>{
 gallery.value=undefined
 drawer.value=false
 curating.value=false
 load()
})
watch(()=>props.run.status,(newStatus,old)=>{
 if(isLive(old)&&!isLive(newStatus))load()
})
function change(value:string|number){
 choice.value=value as Choice
 page.value=1
}
function inspect(sample:Sample,p:Panel){
 active.value={index:filtered.value.indexOf(sample),view:p.id}
 modal.value=true
}
function move(d:number){
 const next=active.value.index+d
 if(next<0||next>=filtered.value.length)return
 active.value.index=next
 page.value=Math.floor(next/pageSize)+1
}
function toggle(id:string,show:boolean){
 if(show)hidden.value=hidden.value.filter(k=>k!==id)
 else if(panels.value.length>1)hidden.value.push(id)
}
function results(){
 emit('visit','evidence',gallery.value?.trial||(isHoldout.value?props.run.lab?.target?.id:undefined))
}
</script>

<template>
 <section class="gallery">
  <div v-if="waiting" class="wait"><Spin/>{{t('读取逐例记录…','Loading records…','Chargement des exemples…')}}</div>
  <Alert v-else-if="error&&!gallery" type="error" show-icon :message="error">
   <template #action><Button size="small" @click="load()">{{t('重试','Retry','Réessayer')}}</Button></template>
  </Alert>
  <div v-else-if="!samples.length" class="blank panel">
   <Empty :description="emptyHint"><Button @click="results"><BarChartOutlined/>{{t('研究结果','Results','Résultats')}}</Button></Empty>
  </div>
  <template v-else-if="gallery">
   <header class="intro">
    <div class="story">
     <div class="heading">
      <Select v-if="gallery.trials?.length&&gallery.trials.length>1" :aria-label="t('切换实验','Trial','Essai')" :value="gallery.trial" :options="gallery.trials.map(v=>({value:v,label:v}))" style="min-width:76px" :disabled="curating" @change="v=>emit('visit','gallery',String(v))"/>
      <span class="split"><template v-if="gallery.trial&&gallery.trials?.length===1">{{gallery.trial}} · </template>{{dataSplit}}</span>
      <h2>{{gallery.title||run.presentation?.title||t('样本对照','Paired observations','Exemples appariés')}}</h2>
     </div>
     <div class="sources">
      <span v-if="gallery.source">{{gallery.source}}</span>
      <span v-if="gallery.n!=null">n = {{gallery.n.toLocaleString(locale())}}</span>
      <span>{{t('展示','Showing','Affichés')}} {{samples.length}}</span>
      <Tooltip v-if="gallery.selection" :title="gallery.selection">
       <button class="scope" @click="drawer=true">{{t('选样依据','Selection','Sélection')}} <InfoCircleOutlined/></button>
      </Tooltip>
     </div>
    </div>
    <div class="tools">
     <Button @click="results"><BarChartOutlined/>{{t('研究结果','Results','Résultats')}}</Button>
     <Button type="primary" @click="drawer=true"><RobotOutlined/>{{agentName}}</Button>
    </div>
   </header>
   <div class="board panel">
    <div class="filterbar">
     <Segmented v-if="options.length>1" :options="options" :value="choice" @change="change"/>
     <span v-else>{{t('记录样本','Recorded observations','Exemples enregistrés')}} · {{samples.length}}</span>
     <div class="flex"/>
     <span class="note">{{gallery.sample_metric?gallery.sample_metric+' ↓ · '+t('只比较展出样本','Displayed samples only','Exemples affichés seulement'):t('仅按展出样本统计','Counts within the displayed selection','Comptage sur les exemples affichés')}}</span>
     <Popover placement="bottomRight" trigger="click">
      <template #content>
       <div class="component-list">
        <Checkbox v-for="p in available" :key="p.id" :checked="!hidden.includes(p.id)" :disabled="panels.length===1&&p.id===panels[0].id" @change="toggle(p.id,$event.target.checked)">
         {{p.title}}<small v-if="p.description">{{p.description}}</small>
        </Checkbox>
       </div>
      </template>
      <Button v-if="available.length>1" type="text"><ColumnWidthOutlined/> {{t('显示列','Columns','Colonnes')}}</Button>
     </Popover>
    </div>
    <div class="sheet" :style="cols">
     <table>
      <thead><tr>
       <th scope="col" class="sample-col">{{t('样本与真值','Sample · Truth','Exemple · Cible')}}</th>
       <th v-for="p in panels" :key="p.id" scope="col" :class="{focus:p.id==='focus'}">
        <RobotOutlined v-if="p.id==='focus'" :aria-label="agentName"/> {{p.title}}
        <Tooltip v-if="p.description" :title="p.description"><InfoCircleOutlined tabindex="0" :aria-label="p.description"/></Tooltip>
       </th>
       <th scope="col" class="readout">{{t('基线 → 干预','Baseline → Intervention','Référence → Intervention')}}</th>
      </tr></thead>
      <tbody>
       <tr v-for="s in visible" :key="s.id">
        <th scope="row">
         <span class="identifier">{{s.id}}</span>
         <b v-if="s.truth!=null" class="truth">{{label(s.truth)}}</b>
         <small v-if="classChange(s)" class="classification">{{classChange(s)}}</small>
         <button v-if="panels.length" class="inspect" @click="inspect(s,panels[0])"><EyeOutlined/> {{t('细看','Inspect','Examiner')}}</button>
        </th>
        <td v-for="p in panels" :key="p.id" class="image">
         <button class="tile" :disabled="!s.views?.[p.id]" :aria-label="s.id+' · '+p.title" :title="s.views?.[p.id]?.caption||p.title" @click="inspect(s,p)">
          <GalleryAsset :panel="p" :run="run.id" :asset="s.views?.[p.id]"/>
          <ExpandOutlined v-if="s.views?.[p.id]"/>
         </button>
        </td>
        <td class="result">
         <div v-if="s.baseline!=null||s.candidate!=null" class="prediction">
          <span>{{label(s.baseline)}}</span> <ArrowRightOutlined/> <b>{{label(s.candidate)}}</b>
         </div>
         <template v-if="lossChange(s)!=null">
          <div class="numbers">{{decimal(s.before)}} → {{decimal(s.after)}}</div>
          <span class="delta" :class="outcome(s)">{{changeLabel}} {{signed(lossChange(s)!)}}</span>
         </template>
         <span v-else-if="s.baseline==null&&s.candidate==null">—</span>
        </td>
       </tr>
      </tbody>
     </table>
    </div>
    <div v-if="filtered.length>pageSize" class="pagebar">
     <Pagination v-model:current="page" :page-size="pageSize" :total="filtered.length" :show-size-changer="false" size="small"/>
    </div>
   </div>
   <p v-if="gallery.selection" class="footnote">{{gallery.selection}}</p>
   <Drawer v-model:open="drawer" :title="agentName" :width="500">
    <div class="curation">
     <h3><img src="/icons/icon_evidence_audit.png" alt="">{{gallery.title||dataSplit}}</h3>
     <div class="meta">{{dataSplit}} · {{gallery.source}}　{{samples.length}} / {{gallery.n??'—'}}</div>
     <Article v-if="gallery.summary" :content="curatorText(gallery.summary)"/>
     <section v-if="gallery.selection">
      <h3>{{t('样本如何选出','How samples were chosen','Sélection des exemples')}}</h3>
      <Article :content="gallery.selection"/>
     </section>
     <section v-if="gallery.agent">
      <h3>{{t('Agent 解读','Agent interpretation','Analyse de l’agent')}}</h3>
      <Article :content="curatorText(gallery.agent)"/>
     </section>
     <section>
      <h3>{{t('展示内容','Display components','Vues disponibles')}}</h3>
      <div v-for="p in available" :key="p.id" class="role"><b><RobotOutlined v-if="p.id==='focus'" :aria-label="agentName"/> {{p.title}}</b><span>{{p.description||p.kind}}</span></div>
     </section>
     <Alert v-if="error" type="error" show-icon :message="error"/>
     <div class="controls">
      <Button type="primary" :loading="curating" @click="load(true)"><SyncOutlined/>{{gallery.agent?t('重新整理','Curate again','Réorganiser'):t('让 Agent 整理','Curate with agent','Organiser avec l’agent')}}</Button>
      <Button @click="results">{{t('查看研究结果','View results','Voir les résultats')}}<ArrowRightOutlined/></Button>
      <p>{{t('模型只接收样本摘要。解读用于展示，不参与评分。','Only summaries are sent to the model. Its commentary does not affect scoring.','Seuls les résumés sont transmis au modèle. Ses commentaires ne modifient pas les scores.')}}</p>
     </div>
    </div>
   </Drawer>
   <Modal v-model:open="modal" :width="'min(1120px, 90vw)'" :footer="null" centered destroy-on-close>
    <template #title>{{selected?.id}}　{{panel?.title}}</template>
    <div v-if="selected&&panel" class="inspection">
     <div class="view-select"><Segmented v-model:value="active.view" :options="panels.map(p=>({label:p.title,value:p.id}))"/></div>
     <div class="full">
      <GalleryAsset :key="selected.id+'-'+panel.id" :panel="panel" :run="run.id" :asset="selected.views?.[panel.id]" large/>
     </div>
     <div class="view-summary">
      <b v-if="selected.truth!=null">{{t('真值','Truth','Cible')}} · {{label(selected.truth)}}</b>
      <span v-if="selected.baseline!=null||selected.candidate!=null">{{label(selected.baseline)}} → {{label(selected.candidate)}}</span>
      <span v-if="classChange(selected)">{{classChange(selected)}}</span>
      <span v-if="lossChange(selected)!=null" class="delta" :class="outcome(selected)">{{changeLabel}} {{signed(lossChange(selected)!)}}</span>
      <div class="flex"/>
      <Button :disabled="!active.index" @click="move(-1)" :aria-label="t('上一个样本','Previous sample','Précédent')"><LeftOutlined/></Button>
      <span>{{active.index+1}} / {{filtered.length}}</span>
      <Button :disabled="active.index===filtered.length-1" @click="move(1)" :aria-label="t('下一个样本','Next sample','Suivant')"><RightOutlined/></Button>
     </div>
     <div class="caption">{{panel.kind==='text'?panel.description:selected.views?.[panel.id]?.caption||panel.description}}</div>
    </div>
   </Modal>
  </template>
 </section>
</template>

<style scoped>
.gallery{--sheet-pad:clamp(15px,1.7vw,29px);font-variant-numeric:tabular-nums}
.wait,.blank{display:grid;align-content:center;justify-items:center;gap:16px;min-height:310px;color:var(--muted)}
.blank{padding:25px}
.intro,.heading,.tools,.sources,.filterbar,.view-summary,.controls,.role{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.flex,.story{flex:1;min-width:0}
.intro{margin:4px 1px 17px;gap:15px}
.split,.delta{display:inline-block;line-height:1.65;background:var(--soft);color:var(--tint);border-radius:5px;padding:2px 8px;font-size:12px;font-weight:550}
h2{font-size:clamp(17px,1.25vw,21px);line-height:1.5;letter-spacing:-.01em;overflow-wrap:anywhere;margin:0;color:var(--ink);font-weight:600}
.sources{gap:5px 0;margin-top:6px;font-size:13px;color:var(--muted)}
.sources span{overflow-wrap:anywhere}
.sources span+span:before{content:'·';margin:0 9px}
.scope,.inspect{font-size:12px;display:inline-flex;align-items:center;gap:5px;color:var(--tint)}
.scope{margin-left:14px}
.scope:hover,.inspect:hover{color:var(--accent)}
.board{margin:0;overflow:hidden;padding:0}
.filterbar{padding:13px var(--sheet-pad);border-bottom:1px solid var(--line);font-size:13px;color:var(--text)}
.note,.meta,.caption,.footnote,.controls p{font-size:13px;color:var(--muted);line-height:1.65}
.footnote{margin:12px 2px}
.component-list{display:grid;gap:14px;padding:7px 3px;max-width:330px}
.component-list :deep(label){align-items:baseline}
.component-list small{display:block;margin-top:3px;color:var(--muted);font-size:12px}
.sheet{overflow:auto;max-height:max(420px,calc(100vh - 295px));overscroll-behavior-x:contain;--pad:clamp(6px,.7vw,12px)}
.sheet table{width:100%;min-width:calc(310px + var(--views)*143px);table-layout:fixed;border-spacing:0}
.sheet th,.sheet td{text-align:left;border-bottom:1px solid var(--line);padding:14px var(--pad);font-size:13px;color:var(--text);font-weight:400;overflow-wrap:anywhere;vertical-align:middle}
.sheet .sample-col{width:clamp(105px,9vw,154px)}
.sheet .readout{width:clamp(170px,14vw,230px)}
.sheet th:first-child{padding-left:var(--sheet-pad)}
.sheet th:last-child,.sheet td:last-child{padding-right:var(--sheet-pad)}
.sheet thead th{position:sticky;top:0;z-index:1;background:#f5f8fc;color:#485e79;font-weight:500;line-height:1.55;padding-block:10px}
.sheet thead .anticon{font-size:12px;margin-left:4px;color:#76879f}
.sheet thead .focus,.sheet thead .focus .anticon-robot{color:var(--tint)}
.sheet thead .focus .anticon-robot{font-size:14px;margin:0 2px 0 0}
.sheet tbody tr:hover{background:#fafcff}
.sheet tbody tr:last-child>*{border-bottom:0}
.identifier,.truth{display:block}
.identifier{font-size:12px;color:var(--muted);font-family:Consolas,monospace}
.truth{font-size:14px;line-height:1.5;margin-top:5px}
.classification{display:block;color:var(--muted);font-size:12px;margin-top:2px}
.inspect{margin-top:12px}
.tile{display:block;width:100%;height:clamp(112px,9vw,170px);border-radius:8px;position:relative}
.tile>.anticon{position:absolute;right:6px;top:6px;color:white;background:#172e53bd;font-size:14px;padding:6px;border-radius:6px;opacity:0}
.tile:not(:disabled):hover>.anticon,.tile:focus-visible>.anticon{opacity:1}
.tile:not(:disabled):hover{outline:2px solid var(--halo);outline-offset:1px}
.prediction{display:flex;align-items:center;gap:4px;flex-wrap:wrap;line-height:1.5}
.prediction .anticon{font-size:11px;color:var(--muted)}
.numbers{margin:6px 0;font-size:12px;color:var(--muted)}
.delta{background:#f1f4f8;color:#526984}
.better{color:#087863;background:#e2f6f0}
.worse{color:#af4b26;background:#fff0e8}
.pagebar{padding:14px var(--sheet-pad);border-top:1px solid var(--line);display:flex;justify-content:flex-end}
.curation,.inspection{display:grid;gap:17px;grid-template-columns:minmax(0,1fr);color:var(--text)}
.curation h3{font-size:15px}
.curation img{width:34px;height:34px;object-fit:contain}
.curation h3+div,.curation section h3{margin-bottom:10px}
.curation section,.controls{border-top:1px solid var(--line);padding-top:17px}
.role{display:grid;grid-template-columns:100px minmax(0,1fr);align-items:baseline;font-size:13px;padding:5px 0}
.role span{color:var(--muted);line-height:1.65}
.full{height:clamp(260px,56vh,700px)}
.inspection{max-height:calc(100vh - 140px);overflow:auto;gap:11px}
.view-select{overflow-x:auto}
.view-summary{margin-top:3px}
@media(max-width:1250px){.note{display:none}.sheet th,.sheet td{font-size:12px}.intro{align-items:flex-start}.sheet table{min-width:calc(280px + var(--views)*130px)}}
@media(max-height:820px){.intro{margin:0 0 13px}.filterbar{padding-block:9px}.sheet thead th{padding-block:8px}.sheet tbody tr>*{padding-block:10px}.tile{height:108px}}
</style>
