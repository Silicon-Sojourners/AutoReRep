<script setup lang="ts">
import { computed, defineAsyncComponent, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import { Button as AButton, ConfigProvider, Dropdown as ADropdown, Menu as AMenu, MenuItem as AMenuItem, Modal, Input as AInput, Tooltip, Spin, Empty, message } from 'ant-design-vue'
import {t,ui,palettes,useSingleLanguage} from './i18n'
import enUS from 'ant-design-vue/es/locale/en_US'
import frFR from 'ant-design-vue/es/locale/fr_FR'
import zhCN from 'ant-design-vue/es/locale/zh_CN'
import { PlusOutlined, DeploymentUnitOutlined, AppstoreOutlined, SettingOutlined,
  DownloadOutlined, MoreOutlined, EditOutlined, DeleteOutlined, PauseOutlined, CaretRightOutlined,
  MenuFoldOutlined, MenuUnfoldOutlined, ReloadOutlined, DownOutlined, CopyOutlined, FileMarkdownOutlined,
  FileZipOutlined, SearchOutlined, HistoryOutlined, GlobalOutlined, CheckOutlined,
  ExpandOutlined, CompressOutlined, PlaySquareOutlined } from '@ant-design/icons-vue'
import { api, errorText, type Run } from './api'
import {isLive} from './format'
import {projects} from './projects/model'
import {useWorkspace} from './projects/useWorkspace'
import {destination,isCurrent,origin,recentStudies,routePage,sidebarTitle,type StudyItem} from './projects/catalog'
import type {ShelfLocation} from './projects/shelf'
import './projects/project.css'
const ResearchForm = defineAsyncComponent(() => import('./components/ResearchForm.vue'))
const Intake=defineAsyncComponent(()=>import('./intake/Intake.vue'))
const StudyDesk=defineAsyncComponent(()=>import('./projects/ProjectDesk.vue'))
const ProjectShelf=defineAsyncComponent(()=>import('./projects/ProjectShelf.vue'))
const Notebook=defineAsyncComponent(()=>import('./lab/Notebook.vue'))
const Workbench = defineAsyncComponent(() => import('./components/Workbench.vue'))
const Records = defineAsyncComponent(() => import('./components/Records.vue'))
const Preferences = defineAsyncComponent(() => import('./components/Preferences.vue'))
const Library = defineAsyncComponent(() => import('./components/Library.vue'))
const Exhibition = defineAsyncComponent(() => import('./gallery/Exhibition.vue'))
const antLocale=computed(()=>({zh:zhCN,en:enUS,fr:frFR})[ui.primary])
const theme = computed(()=>({
  token: { colorPrimary:palettes[ui.palette], colorInfo:palettes[ui.palette], colorSuccess:'#138570', colorWarning:'#436eac',colorError:'#664d9c',colorText:'#182a4a',
    colorTextSecondary:'#62728a', colorBorder:'#d8dfea', colorBgLayout:'#f2f5f7',borderRadius:7,
    colorSplit:'#e8edf1',controlHeight:ui.density==="compact"?32:ui.density==="large"?39:35, fontSize:ui.density==="large"?15:14, 
    fontFamily:'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei UI", "Microsoft YaHei", sans-serif' },
  components: { Button:{primaryShadow:'none',defaultShadow:'none'} }
}))
const focus=ref(0),editing=shallowRef<StudyItem>()
const shelfLocation=shallowRef<ShelfLocation>()
function readSidebar(){
  try{return localStorage.getItem('sidebar')!=='collapsed'}catch{return true}
}
const sidebar=ref(readSidebar())
// Temporary for a recording. Preserve the user's saved sidebar layout.
const presenting = ref(false)
const exhibitRevision = ref(0)
const presentationLabel = computed(() => presenting.value
  ? t('退出展示','Exit presentation','Quitter la présentation')
  : t('专注展示','Presentation view','Mode présentation'))
const showSettings = ref(false)
const renameOpen = ref(false)
const nameDraft = ref('')
const working = ref(false)
const locationHash=ref(destination(location.hash.slice(1)))
const page=computed(()=>routePage(locationHash.value))
const requestedId=computed(()=>page.value==='run'?locationHash.value.split('/')[1]:'')
const {status,settings,runs,run,study,items,active,registered,initializing,issue,refresh,updateStudy,remember}=
  useWorkspace(requestedId,()=>go('workspace'))
const recent=computed(()=>recentStudies(items.value))
const category=computed(()=>page.value==='workspace'&&locationHash.value.split('/')[1])
const isCreate=computed(()=>page.value==='new'||page.value==='copy')
const name=computed(()=>isCreate.value?t('新建研究','New study','Nouvelle étude'):page.value==='knowledge'?t('方法知识库','Knowledge base','Base de connaissances'):page.value==='exhibition'?t('实验展厅','Experiments','Expériences'):t('研究工作台','Workspace','Espace de travail'))
const copyFrom=computed(()=>page.value==='copy'?runs.value.find(r=>r.id===locationHash.value.slice(5)):undefined)
const startPage='new/open'
const createOpen=computed(()=>copyFrom.value?.engine!=='compression'&&locationHash.value.split('?')[0]!=='new/compression')
function search(){
 focus.value++
 go('workspace')
}
function renameItem(item:StudyItem){
 editing.value=item
 nameDraft.value=item.title
 renameOpen.value=true
}
function archiveItem(item:StudyItem){
 const archived=!item.archived
 mutate(()=>item.legacy?projects.patch(item.id,{archived}):api.archive(item.id,archived))
}
function showUnit(id:string){go('knowledge/'+encodeURIComponent(id)+'?from='+encodeURIComponent(locationHash.value))}

function go(target:string) {
  location.hash = target
}
function syncHash(){
  const previousId=requestedId.value,previousPage=page.value
  locationHash.value=destination(location.hash.slice(1))
  if(locationHash.value!=='workspace')focus.value=0
  document.querySelector('.viewport')?.scrollTo(0,0)
  // Navigation inside the same study consumes its existing snapshot and timer.
  if(previousPage!==page.value||previousId!==requestedId.value||issue.value)void refresh()
}
watch(name,t=> {document.title=t+' · AutoReRep'},{immediate:true})

function handleKey(e:KeyboardEvent) {
  if (e.defaultPrevented || e.isComposing || e.repeat) return
  if (e.altKey && e.shiftKey && e.code==='KeyP' && !showSettings.value && !renameOpen.value) {
    e.preventDefault()
    presenting.value=!presenting.value
    return
  }
  if (e.key.toLowerCase()==='k' && (e.ctrlKey || e.metaKey)) {
    if (renameOpen.value || showSettings.value) return
    e.preventDefault()
    search()
  }
}
onMounted(()=>{
  addEventListener('hashchange',syncHash)
  addEventListener('keydown',handleKey)
  refresh()
})
onBeforeUnmount(()=>{
  removeEventListener('hashchange',syncHash)
  removeEventListener('keydown',handleKey)
})
function toggleMenu() {
  sidebar.value=!sidebar.value
  try{localStorage.setItem('sidebar',sidebar.value?'expanded':'collapsed')}catch{/* Session only. */}
}
function openRun(id:string) { go('run/'+id) }
function created(result:Run) {
  remember(result)
  openRun(result.id)
}
async function mutate(action:()=>Promise<unknown>) {
  working.value=true
  try { await action(); await refresh() }
  catch(err) { message.error(errorText(err)) }
  finally {working.value=false}
}
function rename() {
  const item=editing.value,title=nameDraft.value.trim()
  if(!item||!title)return
  mutate(async()=>{
    if(item.legacy)await projects.patch(item.id,{title})
    else await api.rename(item.id,title)
    renameOpen.value=false
  })
}
function remove(item:StudyItem) {
  if(item.legacy)return
  Modal.confirm({
    title:t('删除这项研究？','Delete this study?','Supprimer cette étude ?'),content:item.title+' · '+t('运行记录与实验文件将永久删除。','All records and files will be permanently deleted.','Les résultats et les fichiers seront définitivement supprimés.'),
    okText:t('删除','Delete','Supprimer'), cancelText:t('取消','Cancel','Annuler'), okType:'danger', centered:true, onOk:()=>mutate(async()=>{
      await api.remove(item.id)
      if(requestedId.value===item.id)go('workspace')
    })
  })
}
const nav=computed(()=>[
  {key:'workspace',label:t('研究工作台','Workspace','Espace de travail'),icon:AppstoreOutlined},
  ...(status.value?.exhibition?[{key:'exhibition',label:t('实验展厅','Experiments','Expériences'),icon:PlaySquareOutlined}]:[]),
  {key:'knowledge',label:t('方法知识库','Knowledge base','Base de connaissances'),icon:DeploymentUnitOutlined}
])
</script>

<template>
<ConfigProvider :theme="theme" :locale="antLocale">
  <div class="app-shell" :class="{presenting,folded:!sidebar,wideNav:ui.secondary||ui.primary==='fr'}">
    <aside class="side" v-show="!presenting">
      <a class="brand" href="#" :aria-label="t('AutoReRep 主页','AutoReRep home','Accueil AutoReRep')"><img src="/logo.png" alt="AutoReRep"/></a>
      <AButton class="create-btn" type="primary" @click="go(startPage)" :aria-label="t('新建研究','New study','Nouvelle étude')"><PlusOutlined/><span v-if="sidebar">{{t('新建研究','New study','Nouvelle étude')}}</span></AButton>
      <nav class="side-nav">
        <Tooltip v-for="n in nav" :key="n.key" :title="!sidebar?n.label:null" placement="right">
          <button :class="{chosen:page===n.key||n.key==='workspace'&&page==='run'}" :aria-label="n.label" @click="go(n.key)">
            <component :is="n.icon"/><span v-if="sidebar">{{ n.label }}</span>
            <kbd v-if="sidebar && page!=='workspace' && !ui.secondary && ui.primary!=='fr' && n.key==='workspace'">Ctrl K</kbd>
          </button>
        </Tooltip>
      </nav>
      <div v-if="sidebar&&recent.length" class="side-recent">
        <div class="cap-row">{{t('最近项目','Recent projects','Projets récents')}} <button :aria-label="t('搜索项目','Search projects','Rechercher un projet')" @click="search"><SearchOutlined/></button></div>
        <nav class="recent">
          <button v-for="item in recent" :key="item.id" :title="origin(item)+' · '+item.hint" :aria-label="origin(item)+' · '+item.hint" :class="{current:item.id===requestedId}" @click="openRun(item.id)">
            <i class="beacon" :class="item.retired?'':item.status"/>
            <span class="recent-title" :class="{split:!!item.condition}">
              <span>{{item.heading}}</span>
              <small v-if="item.retired||item.condition">{{item.retired?t('已撤回','Withdrawn','Retiré'):item.condition}}</small>
            </span>
            <HistoryOutlined v-if="!isCurrent(item)" class="recent-source"/>
          </button>
        </nav>
      </div>
      <div class="side-end">
        <div v-if="sidebar" class="local-state"><i class="beacon" :class="issue?'failed':'completed'"/>{{ issue?t('连接中断','Disconnected','Déconnecté'):t('本地工作区','Local','Local') }}
          <small v-if="status">{{status.version.startsWith('2.0.0.dev')?t('V2 预览','V2 Preview','V2 Aperçu'):'v'+status.version.replace(/^1\.0\.0$/,'1.0')}}</small>
        </div>
        <button :title="t('本地设置','Settings','Paramètres')" @click="showSettings=true" :aria-label="t('本地设置','Settings','Paramètres')"><SettingOutlined/><span v-if="sidebar">{{t('本地设置','Settings','Paramètres')}}</span></button>
      </div>
    </aside>
    <div class="workspace">
      <header class="topbar">
        <a v-if="presenting" href="#workspace" class="presentation-home"><img src="/logo.png" alt="AutoReRep"/></a>
        <button v-else class="fold" :title="sidebar?t('收起侧栏','Collapse sidebar','Réduire le panneau'):t('展开侧栏','Expand sidebar','Ouvrir le panneau')" @click="toggleMenu"><MenuFoldOutlined v-if="sidebar"/><MenuUnfoldOutlined v-else/></button>
        <div class="crumb">
          <button class="text-link" v-if="active||category" @click="go('workspace')">{{name}}</button>
          <span v-else>{{name}}</span>
          <template v-if="active||category">
            <span class="crumb-slash">/</span><span class="clip" :title="active?.title">{{active?sidebarTitle(active.title).heading:t('案例集','Case studies','Études de cas')}}</span>
          </template>
        </div>
        <div class="toolbar">
          <Tooltip :title="presentationLabel+' · Alt + Shift + P'">
            <AButton class="presentation-action" type="text" :aria-label="presentationLabel" :aria-pressed="presenting" aria-keyshortcuts="Alt+Shift+P" @click="presenting=!presenting">
              <CompressOutlined v-if="presenting"/><ExpandOutlined v-else/>
            </AButton>
          </Tooltip>
          <ADropdown v-if="!presenting" :trigger="['click']" placement="bottomRight">
           <AButton type="text" class="language-switch" :aria-label="t('切换界面与摘要语言','Switch interface and summary language','Langue de l’interface et des synthèses')">
            <GlobalOutlined/>{{ui.primary.toUpperCase()}}{{ui.secondary?' · '+ui.secondary.toUpperCase():''}}<DownOutlined/>
           </AButton>
           <template #overlay>
            <AMenu class="language-menu">
             <AMenuItem key="en" @click="useSingleLanguage('en')">English <CheckOutlined v-if="ui.primary==='en'&&!ui.secondary"/></AMenuItem>
             <AMenuItem key="zh" @click="useSingleLanguage('zh')">{{t('简体中文','Simplified Chinese','Chinois simplifié')}} <CheckOutlined v-if="ui.primary==='zh'&&!ui.secondary"/></AMenuItem>
             <AMenuItem key="fr" @click="useSingleLanguage('fr')">Français <CheckOutlined v-if="ui.primary==='fr'&&!ui.secondary"/></AMenuItem>
             <AMenuItem key="settings" @click="showSettings=true"><SettingOutlined/> {{t('更多语言设置','More language options','Autres options linguistiques')}}</AMenuItem>
            </AMenu>
           </template>
          </ADropdown>
          <template v-if="active && !active.autonomous && run && run.id===active.id">
            <AButton v-if="isLive(run.status)" :loading="working" @click="mutate(()=>api.action(run!.id,'stop'))"><PauseOutlined/> {{t('暂停','Pause','Suspendre')}}</AButton>
            <AButton v-if="['failed','paused'].includes(run.status)" type="primary" :loading="working" @click="mutate(()=>api.action(run!.id,'resume'))"><CaretRightOutlined/> {{t('继续运行','Resume','Reprendre')}}</AButton>
            <ADropdown :trigger="['click']" placement="bottomRight">
              <AButton><DownloadOutlined/>{{t('导出','Export','Exporter')}}<DownOutlined style="font-size:10px"/></AButton>
              <template #overlay><AMenu>
                <AMenuItem><a :href="'/api/runs/'+run.id+'/report.md'" download><FileMarkdownOutlined/> {{t('研究报告 · Markdown','Report · Markdown','Rapport · Markdown')}}</a></AMenuItem>
                <AMenuItem><a :href="'/api/runs/'+run.id+'/bundle.zip'" download><FileZipOutlined/> {{t('完整实验记录 · ZIP','Experiment files · ZIP','Expériences · ZIP')}}</a></AMenuItem>
              </AMenu></template>
            </ADropdown>
            <ADropdown :trigger="['click']" placement="bottomRight">
              <AButton type="text" class="icon-button" :aria-label="t('更多操作','More actions','Autres actions')"><MoreOutlined/></AButton>
              <template #overlay><AMenu>
                <AMenuItem :disabled="isLive(run.status)" @click="renameItem(active!)"><EditOutlined/> {{t('修改研究名称','Rename','Renommer')}}</AMenuItem>
                <AMenuItem @click="go('copy/'+run!.id)"><CopyOutlined/> {{t('复用研究配置','Reuse settings','Réutiliser la configuration')}}</AMenuItem>
                <AMenuItem danger :disabled="isLive(run.status)" @click="remove(active!)"><DeleteOutlined/> {{t('删除研究','Delete study','Supprimer l’étude')}}</AMenuItem>
              </AMenu></template>
            </ADropdown>
          </template>
          <AButton v-else-if="!presenting" type="text" :aria-label="t('刷新页面数据','Refresh page','Actualiser la page')" @click="page==='exhibition' ? exhibitRevision++ : refresh(true)"><ReloadOutlined/> {{t('刷新','Refresh','Actualiser')}}</AButton>
        </div>
      </header>
      <div v-if="issue" class="error-line" role="alert">{{ issue }} <button @click="refresh(true)">{{t('重新连接','Reconnect','Reconnecter')}}</button></div>
      <main class="viewport">
        <div v-if="status?.notice" class="error-line">{{ status.notice }} <button @click="showSettings=true">{{t('设置知识库','Set up knowledge base','Configurer la base')}}</button></div>
        <div v-if="initializing" class="busy"><Spin/></div>
        <Empty v-else-if="!status || !settings" :description="t('等待本地服务连接…','Connecting…','Connexion…')"/>
        <Library v-else-if="page==='knowledge'" :key="settings.kb_path" :settings="settings" :path="locationHash" @visit="go"/>
        <Exhibition v-else-if="page==='exhibition' && status.exhibition" :key="exhibitRevision" :path="locationHash" @visit="go"/>
        <Empty v-else-if="page==='exhibition'" :description="t('此工作区未加载实验展厅','No exhibition loaded','Aucune exposition chargée')"/>
        <Records v-else-if="category" :demo="category==='demos'" :papers="category==='papers'" :tasks="category==='tasks'" @mode="go($event==='all'?'workspace':'workspace/'+$event)" :items="runs.filter(s=>s.lab_kind!=='autonomous')" @open="openRun"/>
        <ProjectShelf v-else-if="page==='workspace'" :items="items" :focus="focus" :resume="shelfLocation" :prefer-all="!!registered.length" :show-cases="runs.some(s=>s.lab_kind!=='autonomous')" @leave="shelfLocation=$event" @remove="remove" @archive="archiveItem" @rename="renameItem" @create="go(startPage)"/>
        <KeepAlive v-else-if="isCreate">
          <Intake v-if="createOpen" :key="locationHash" :settings="settings" :initial="copyFrom" :registered="registered" @started="openRun" @created="created" @settings="showSettings=true"/>
          <ResearchForm v-else :key="locationHash" :status="status" :settings="settings" :initial="copyFrom" @created="created" @settings="showSettings=true"/>
        </KeepAlive>
        <div class="page project-view" v-else-if="active?.autonomous&&study?.id===active.id">
          <StudyDesk :key="study.id" :study="study" :path="locationHash" @update="updateStudy" @knowledge="showUnit"/>
        </div>
        <Notebook v-else-if="!active?.autonomous&&run&&run.id===active?.id&&run.engine==='openlab'" :key="run.id" :run="run" :path="locationHash" @knowledge="showUnit" @created="created"/>
        <Workbench v-else-if="!active?.autonomous && run?.id===active?.id && run" :key="run.id" :run="run" :section="locationHash.split('/')[2]" @knowledge="showUnit" @copy="go('copy/'+run!.id)"/>
        <div v-else class="busy"><Spin/></div>
      </main>
    </div>
  </div>
  <Preferences v-if="showSettings && settings" :settings="settings" @close="showSettings=false" @saved="showSettings=false;refresh(true)"/>
  <Modal v-model:open="renameOpen" :title="t('修改研究名称','Rename','Renommer')" :confirm-loading="working" :ok-text="t('保存','Save','Enregistrer')" centered :ok-button-props="{disabled:!nameDraft.trim()}" @ok="rename">
    <AInput v-model:value="nameDraft" show-count :maxlength="100" :aria-label="t('研究名称','Study title','Titre de l’étude')" @press-enter="rename"/>
  </Modal>
</ConfigProvider>
</template>
