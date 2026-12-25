<script setup lang="ts">
import MathLabel from '../components/MathLabel.vue'
import {computed,nextTick,onBeforeUnmount,onMounted,reactive,ref,watch} from 'vue'
import {Button,Dropdown,Empty,Input,Menu,MenuItem,Popover,Select} from 'ant-design-vue'
import {
  AppstoreOutlined,ArrowRightOutlined,BookOutlined,CheckCircleFilled,CheckOutlined,ClockCircleOutlined,
  ExperimentOutlined,FilterOutlined,InboxOutlined,OrderedListOutlined,PlayCircleOutlined,PushpinFilled,
  PushpinOutlined,SearchOutlined,SortAscendingOutlined,TableOutlined,ThunderboltOutlined,
  BranchesOutlined,BarChartOutlined,DotChartOutlined,CodeOutlined,ApartmentOutlined,PictureOutlined,FolderOpenOutlined
} from '@ant-design/icons-vue'
import {t,ui} from '../i18n'
import {states,timestamp} from '../format'
import {statusText} from './model'
import {origin,type StudyItem} from './catalog'
import {basisLabel,defaultTab,projectRow,shelfTabs,signalText,visibleProjects,type ShelfLocation,type ShelfOrder,type ShelfTab} from './shelf'
import ProjectReading from './ProjectReading.vue'

const props=defineProps<{items:StudyItem[],focus:number,showCases:boolean,resume?:ShelfLocation,preferAll?:boolean}>()
const emit=defineEmits<{rename:[row:StudyItem],remove:[row:StudyItem],archive:[row:StudyItem],create:[],leave:[state:ShelfLocation]}>()
const key='autorerep.project-shelf'
const shortcuts=computed(()=>[
  {key:'design',icon:BranchesOutlined,label:t('研究过程','Research process','Démarche')},
  {key:'hub',icon:ApartmentOutlined,label:'Evidence Hub'},
  {key:'visual',icon:DotChartOutlined,label:t('可视化实验室','Visual lab','Visualisation')},
  {key:'evidence',icon:BarChartOutlined,label:t('研究结果','Results','Résultats')},
  {key:'gallery',icon:PictureOutlined,label:t('样本展厅','Sample gallery','Galerie')},
  {key:'code',icon:CodeOutlined,label:t('实验沙箱','Sandbox','Bac à sable')}
])
function preferences(){
  try{
    const value=JSON.parse(localStorage.getItem(key)||'{}')
    return {pins:new Set<string>(Array.isArray(value.pins)?value.pins.filter((id:unknown)=>typeof id==='string'):[]),list:value.list===true}
  }catch{return {pins:new Set<string>(),list:false}}
}
const view=reactive(preferences())
watch(view,()=>{
  try{localStorage.setItem(key,JSON.stringify({pins:[...view.pins],list:view.list}))}catch{/* Private browsing. */}
})
const field=ref<{focus:()=>void}>()
const panel=ref<HTMLElement>()
const tabs=computed(()=>shelfTabs(props.items.map(projectRow),view.pins))
const emptyFilters={query:'',source:'all',state:'all',basis:'all',result:'all'}
const browse=reactive<ShelfLocation>({tab:props.preferAll?'all':defaultTab(tabs.value),selected:'',...emptyFilters,order:'recent',top:0,...props.resume})
const rows=computed(()=>visibleProjects(tabs.value[browse.tab],view.pins,browse))
const selected=computed(()=>rows.value.find(s=>s.id===browse.selected)??rows.value[0])
const filters=computed(()=>[browse.source,browse.state,browse.basis,browse.result].filter(s=>s!=='all').length)
const categories=computed(()=>[
  {key:'positive',label:t('正向结果','Positive','Positifs'),icon:ThunderboltOutlined},
  {key:'live',label:t('运行中','Active','En cours'),icon:PlayCircleOutlined},
  {key:'pinned',label:t('置顶','Pinned','Épinglés'),icon:PushpinOutlined},
  {key:'all',label:t('全部项目','All projects','Tous les projets'),icon:TableOutlined},
  {key:'archived',label:t('归档','Archive','Archives'),icon:InboxOutlined}
] as const)
const sources=computed(()=>[
 {value:'all',label:t('全部类型','All types','Tous les types')},
 {value:'current',label:t('自主立项','Autonomous','Autonome')},
 {value:'history',label:t('历史项目','Previous studies','Études antérieures')}
])
const statuses=computed(()=>[{value:'all',label:t('全部状态','All states','Tous les états')},...Object.entries(states).map(([value,label])=>({value,label})),{label:statusText('retired'),value:'retired'}])
const bases=computed(()=>[{value:'all',label:t('全部来源','Any source','Toutes les sources')},...(['replication','test','holdout','probe','none'] as const).map(value=>({value,label:basisLabel(value)}))])
const results=computed(()=>[{value:'all',label:t('全部结论','All findings','Tous les résultats')},
  ...[...new Set(tabs.value[browse.tab].map(r=>r.signal))].map(value=>({value,label:signalText(value)}))])
const order=computed<Record<ShelfOrder,string>>(()=>({
  recent:t('最近更新','Recently updated','Dernière mise à jour'),
  oldest:t('最早更新','Oldest update','Mise à jour la plus ancienne'),
  name:t('项目名称','Project name','Nom du projet'),
  dataset:t('数据集','Dataset','Données')
}))
const empty=computed(()=>{
  if(filters.value||browse.query)return t('没有匹配的项目','No matching projects','Aucun projet trouvé')
  if(!props.items.length)return t('从第一个研究目标开始','Start with a research goal','Définissez un objectif')
  return {
    live:t('当前没有运行的研究','No active studies','Aucune étude en cours'),
    positive:t('暂无正向结果','No positive findings yet','Aucun résultat positif'),
    pinned:t('点击项目上的图钉，即可置顶到列表前端。','Pin a project to keep it at the top.','Épinglez un projet pour le garder en tête.'),
    all:t('当前没有未归档的项目','No unarchived studies','Aucune étude non archivée'),
    archived:t('暂无归档项目','No archived projects','Aucune archive')
  }[browse.tab]
})
function reset(){Object.assign(browse,emptyFilters)}
function choose(tab:ShelfTab){
  if(tab===browse.tab)return
  reset()
  browse.tab=tab
}
function search(){
  if(browse.tab!=='archived')choose('all')
  nextTick(()=>field.value?.focus())
}
function reveal(){
  panel.value?.querySelector('[aria-current="true"]')?.scrollIntoView({block:'nearest'})
}
function togglePin(id:string){
  if(view.pins.has(id))view.pins.delete(id)
  else view.pins.add(id)
  browse.selected=id
  nextTick(reveal)
}
function jump(e:KeyboardEvent){
  if(e.ctrlKey||e.metaKey||e.altKey||!(e.target instanceof HTMLElement))return
  const from=e.target.closest<HTMLElement>('.pick')
  if(!from||!panel.value)return
  const buttons=[...panel.value.querySelectorAll<HTMLElement>('.pick')]
  // Each button has a positioned card parent. Its own offsetTop is always zero.
  const first=buttons[0].getBoundingClientRect().top
  const cols=buttons.findIndex(b=>b.getBoundingClientRect().top!==first)
  const stride=cols<1?buttons.length:cols
  const index=buttons.indexOf(from)
  const next=({ArrowLeft:index-1,ArrowRight:index+1,ArrowDown:index+stride,ArrowUp:index-stride,Home:0,End:buttons.length-1} as Record<string,number>)[e.key]
  if(next==null)return
  e.preventDefault()
  const target=Math.max(0,Math.min(next,buttons.length-1))
  browse.selected=rows.value[target].id
  buttons[target].focus()
}
watch(()=>props.focus,search,{immediate:!!props.focus})
watch(()=>[browse.tab,browse.state,browse.basis,browse.result,browse.source,browse.query,browse.order],()=>{
  browse.selected=''
  panel.value?.scrollTo(0,0)
})
watch(rows,value=>{
  if(!value.some(r=>r.id===browse.selected))browse.selected=value[0]?.id||''
},{immediate:true})
onMounted(()=>{
  if(props.resume&&!props.focus){
    panel.value?.scrollTo(0,browse.top)
    nextTick(reveal)
  }
})
onBeforeUnmount(()=>emit('leave',{...browse,top:panel.value?.scrollTop||0}))
</script>
<template>
 <div class="page project-view shelf" :class="{dual:ui.secondary}">
  <header class="shelf-head">
   <h1>{{t('研究项目','Research projects','Projets de recherche')}}</h1>
   <Button v-if="showCases" type="text" href="#workspace/demos"><BookOutlined/>{{t('历史案例集','Past cases','Cas antérieurs')}}</Button>
   <div class="grow"/>
   <Input ref="field" v-model:value="browse.query" allow-clear :placeholder="t('搜索项目、目标或数据集','Find a project, goal or dataset','Rechercher un projet ou des données')" :aria-label="t('搜索项目','Search projects','Rechercher un projet')" @keydown.esc="browse.query=''">
    <template #prefix><SearchOutlined/></template>
    <template #suffix v-if="!browse.query&&!ui.secondary"><kbd>Ctrl K</kbd></template>
   </Input>
   <Popover trigger="click" placement="bottomRight" :get-popup-container="(node:HTMLElement)=>node.parentElement!">
    <Button :class="{chosen:filters}" :aria-label="t('筛选项目','Filter projects','Filtrer les projets')" class="filters">
     <FilterOutlined/><span>{{t('筛选','Filter','Filtrer')}}</span><b v-if="filters">{{filters}}</b>
    </Button>
    <template #content>
     <div class="criteria">
      <label>{{t('结果判定','Finding','Conclusion')}}<Select v-model:value="browse.result" :options="results" :get-popup-container="(node:HTMLElement)=>node.parentElement!"/></label>
      <label>{{t('证据来源','Evidence source','Source des preuves')}}<Select v-model:value="browse.basis" :options="bases" :get-popup-container="(node:HTMLElement)=>node.parentElement!"/></label>
      <label>{{t('项目类型','Project type','Type de projet')}}<Select v-model:value="browse.source" :options="sources" :get-popup-container="(node:HTMLElement)=>node.parentElement!"/></label>
      <label>{{t('运行状态','Status','État')}}<Select v-model:value="browse.state" :options="statuses" :get-popup-container="(node:HTMLElement)=>node.parentElement!"/></label>
      <Button type="link" @click="reset">{{t('重置筛选','Clear filters','Réinitialiser')}}</Button>
     </div>
    </template>
   </Popover>
  </header>
  <div class="controls">
   <nav class="categories" :aria-label="t('项目分组','Project groups','Groupes de projets')">
    <button v-for="c in categories" :key="c.key" type="button" :aria-pressed="browse.tab===c.key" @click="choose(c.key)">
     <component :is="c.icon"/>{{c.label}}
     <span :class="{pulse:c.key==='live'&&tabs.live.length}">{{tabs[c.key].length}}</span>
    </button>
   </nav>
   <div class="utilities">
    <span v-if="filters||browse.query" class="match" aria-live="polite">{{t('匹配','Matches','Résultats')}} {{rows.length}}</span>
    <Dropdown :trigger="['click']" placement="bottomRight">
     <Button type="text" class="sort" :aria-label="t('排序方式','Sort projects','Trier les projets')"><SortAscendingOutlined/><span>{{order[browse.order]}}</span></Button>
     <template #overlay><Menu :selected-keys="[browse.order]">
      <MenuItem v-for="(label,id) in order" :key="id" @click="browse.order=id">{{label}} <CheckOutlined v-if="browse.order===id"/></MenuItem>
     </Menu></template>
    </Dropdown>
    <div class="layout">
     <button type="button" :title="t('卡片视图','Card view','Cartes')" :aria-label="t('卡片视图','Card view','Cartes')" :aria-pressed="!view.list" @click="view.list=false;nextTick(reveal)"><AppstoreOutlined/></button>
     <button type="button" :title="t('紧凑列表','Compact list','Liste compacte')" :aria-label="t('紧凑列表','Compact list','Liste compacte')" :aria-pressed="view.list" @click="view.list=true;nextTick(reveal)"><OrderedListOutlined/></button>
    </div>
   </div>
  </div>
  <div v-if="selected" class="split">
   <section class="collection">
    <nav ref="panel" class="projects" :class="{compact:view.list,single:!view.list&&rows.length===1}" :aria-label="t('研究项目','Research projects','Projets de recherche')" @keydown="jump">
     <article v-for="row in rows" :key="row.id" :class="['entry',row.result.status,{probe:row.result.basis==='probe',live:row.live}]" :aria-current="row.id===selected.id">
      <button class="pick" type="button" :title="row.item.hint" :aria-pressed="row.id===selected.id" @click="browse.selected=row.id">
       <span class="title">
        <span v-if="!view.list" class="project-glyph" aria-hidden="true">
         <PlayCircleOutlined v-if="row.live"/>
         <BarChartOutlined v-else-if="row.score.gain"/>
         <FolderOpenOutlined v-else/>
        </span>
        <span class="identity">
         <b class="clip-two"><MathLabel :text="row.heading"/></b>
         <small v-if="row.subtitle" class="clip" :title="row.subtitle">{{row.subtitle}}</small>
        </span>
       </span>
       <span v-if="!view.list&&row.item.goal&&row.item.goal!==row.heading" class="goal clip-two" :title="row.item.goal"><MathLabel :text="row.item.goal"/></span>
       <span class="reading-score">
        <span v-if="row.score.gain" class="change">
         <b>{{row.score.gain}} <small>{{row.score.unit}}</small></b>
         <span class="clip">{{row.score.metric}}</span>
        </span>
        <span v-else class="basis clip" :title="row.item.model">{{row.item.model||origin(row.item)}}</span>
        <span class="signal" :title="row.label">
         <CheckCircleFilled v-if="row.result.status==='supported'&&row.result.basis!=='probe'"/>
         <ExperimentOutlined v-else-if="row.result.basis==='probe'"/>
         <i v-else class="beacon"/>
         <span class="clip">{{row.label}}</span>
        </span>
       </span>
       <span class="tail">
        <span class="basis clip" :title="row.basis">{{row.result.basis==='none'?origin(row.item):row.basis}}</span>
        <time :datetime="row.item.updated_at"><ClockCircleOutlined/> {{timestamp(row.item.updated_at,true)}}</time>
       </span>
      </button>
      <button class="pin" :aria-pressed="view.pins.has(row.id)" :aria-label="(view.pins.has(row.id)?t('取消置顶','Unpin','Désépingler'):t('置顶','Pin','Épingler'))+' · '+row.item.title" :title="view.pins.has(row.id)?t('取消置顶','Unpin','Désépingler'):t('置顶','Pin','Épingler')" @click="togglePin(row.id)">
       <PushpinFilled v-if="view.pins.has(row.id)"/><PushpinOutlined v-else/>
      </button>
      <a class="open" :href="'#run/'+row.id" @click="browse.selected=row.id" :aria-label="t('进入研究','Open study','Ouvrir')+' · '+row.item.title" :title="t('进入研究','Open study','Ouvrir')"><ArrowRightOutlined/></a>
     </article>
     <div v-if="!view.list&&rows.length===1&&selected.item.autonomous" class="destinations">
      <a v-for="link in shortcuts" :key="link.key" :href="'#run/'+selected.id+'/'+link.key">
       <component :is="link.icon"/><span>{{link.label}}</span><ArrowRightOutlined/>
      </a>
     </div>
    </nav>
   </section>
   <ProjectReading :key="selected.id" :row="selected" @archive="emit('archive',$event)" @remove="emit('remove',$event)" @rename="emit('rename',$event)"/>
  </div>
  <div v-else class="panel nothing">
   <Empty :description="empty">
    <Button v-if="!items.length" type="primary" @click="emit('create')">{{t('新建研究','New study','Nouvelle étude')}}</Button>
    <Button v-else-if="filters||browse.query" @click="reset">{{t('清除筛选','Clear filters','Effacer les filtres')}}</Button>
    <Button v-else-if="browse.tab!=='all'" @click="choose('all')">{{t('查看全部项目','View all projects','Voir tous les projets')}}</Button>
   </Empty>
  </div>
 </div>
</template>
<style scoped src="./shelf.css"></style>
