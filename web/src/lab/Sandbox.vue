<script setup lang="ts">
import {computed,ref,shallowRef,watch} from 'vue'
import {Button,Input,Modal,Segmented,Spin,Tooltip,Drawer,message} from 'ant-design-vue'
import {CloudServerOutlined,DesktopOutlined,FolderOpenOutlined,FolderFilled,FileOutlined,FileTextOutlined,
 CodeOutlined,CopyOutlined,ReloadOutlined,DownloadOutlined,FolderAddOutlined,SearchOutlined,
 RightOutlined,CloudOutlined,DatabaseOutlined,CheckCircleOutlined} from '@ant-design/icons-vue'
import type {Run} from '../api'
import {request} from '../api'
import {t} from '../i18n'
import {timestamp} from '../format'
import TrainingCard from './TrainingCard.vue'
import StudyBrief from './StudyBrief.vue'
import type {Trial,LabCard} from './model'
import {nameOf,parentOf,sourceUrl,listing,directory,folderName,bytes,type Workspace,type Entry} from './sandbox'
import CodePane from './CodePane.vue'
import Article from '../components/Article.vue'

const props=defineProps<{run:Run,trial?:Trial}>()
const endpoint=computed(()=>'runs/'+encodeURIComponent(props.run.id)+'/sandbox')
const data=shallowRef<Workspace>()
const busy=ref(false),issue=ref(''),saving=ref(false)
const tab=ref<'code'|'files'|'env'>(props.trial?'code':'files')
const folder=ref(''),search=ref(''),newFolder=ref(''),creating=ref(false)
const opened=ref<Entry>(),preview=ref(''),loading=ref(false),failed=ref('')
const card=computed(()=>props.run.card as LabCard|null)
const limits=computed(()=>data.value?.resources)
const training=computed(()=>data.value?.training?.[props.trial?.id||''])
const options=computed(()=>[
 {label:t('程序与版本','Programs','Programmes'),value:'code',disabled:!props.trial},
 {label:t('项目目录','Files','Dossiers'),value:'files'},
 {label:t('运行环境','Runtime','Environnement'),value:'env'}
])
const items=computed(()=>data.value&&listing(data.value,folder.value,search.value))
const base=computed(()=>directory(folder.value))
const parts=computed(()=>folder.value?folder.value.split('/'):[])
const environment=computed(()=>data.value?.files.filter(f=>f.path.startsWith('environment/'))||[])
const canRead=(f:Entry)=>f.size<=1024*1024&&/\.(md|py|txt|sh|ps1|csv|json|ya?ml|toml)$/i.test(f.path)
let revision=0
async function refresh(){
 const requestId=++revision
 busy.value=true
 try{
   const ws=await request<Workspace>(endpoint.value)
   if(requestId===revision){
     data.value=ws
     if(!ws.folders.includes(folder.value))folder.value=''
     issue.value=''
   }
 }catch(error){if(requestId===revision)issue.value=(error as Error).message}
 finally{if(requestId===revision)busy.value=false}
}
watch(()=>props.run.id,()=>{
 data.value=undefined
 search.value=folder.value=''
 opened.value=undefined
},{immediate:true})
watch(()=>[props.run.id,props.run.stage,props.run.round,props.run.status].join(':'),refresh,{immediate:true})
watch(opened,async(file,_,cleanup)=>{
 preview.value='';failed.value='';loading.value=false
 if(!file||!canRead(file))return
 const controller=new AbortController()
 cleanup(()=>controller.abort())
 loading.value=true
 try{
   const resp=await fetch(sourceUrl(props.run.id,file.path),{signal:controller.signal})
   if(!resp.ok||Number(resp.headers.get('content-length'))>1024*1024)throw Error()
   const body=await resp.text()
   if(!controller.signal.aborted)preview.value=body
 }catch{if(!controller.signal.aborted)failed.value=t('无法预览此文件。','Preview unavailable.','Aperçu indisponible.')}
 finally{if(!controller.signal.aborted)loading.value=false}
})
function visit(path=''){
 tab.value='files'
 folder.value=path
 search.value=''
}
async function copy(){
 if(!data.value)return
 try{
   await navigator.clipboard.writeText(data.value.root)
   message.success(t('已复制本机目录','Local path copied','Chemin local copié'))
 }catch{message.warning(t('可选中路径复制。','Select the path to copy.','Sélectionnez le chemin.'))}
}
async function create(){
 if(saving.value||!folderName(newFolder.value.trim()))return
 const path=base.value+'/'+newFolder.value.trim()
 saving.value=true
 try{
   const ws=await request<Workspace>(endpoint.value+'/folders','POST',{path})
   revision++;busy.value=false
   data.value=ws
   creating.value=false
   newFolder.value=''
   visit(path)
 }catch(error){message.error((error as Error).message)}
 finally{saving.value=false}
}
const formatMemory=(mb?:number)=>mb?(mb>=1024?Number((mb/1024).toFixed(2))+' GiB':mb+' MiB'):'—'
</script>
<template>
 <div class="sb-panel">
  <section class="panel sb-bar">
   <div class="row sb-head">
    <Segmented v-model:value="tab" :options="options"/>
    <div class="grow"/>
    <div class="sb-limits" v-if="limits">
     <CloudServerOutlined v-if="limits.location==='ssh'"/><DesktopOutlined v-else/>
     <b>{{limits.location==='ssh'?limits.host:t('本机','Local','Local')}}</b>
     <i/>{{limits.cpus}} CPU<i/>{{formatMemory(limits.memory_mb)}}<template v-if="limits.gpu"><i/>GPU · {{formatMemory(limits.gpu_memory_mb)}}</template>
    </div>
    <Button size="small" type="text" :loading="busy" @click="refresh" :aria-label="t('刷新目录','Refresh files','Actualiser')"><ReloadOutlined/></Button>
   </div>
   <div class="sb-root" v-if="data">
    <FolderOpenOutlined/>
    <span :title="data.root">{{data.root}}</span>
    <Tooltip :title="t('复制本机目录','Copy local path','Copier le chemin local')"><Button size="small" type="text" :aria-label="t('复制本机目录','Copy local path','Copier le chemin local')" @click="copy"><CopyOutlined/></Button></Tooltip>
    <div class="grow"/>
    <button v-if="trial&&data.folders.includes('projects/'+(trial.from||trial.id))" class="text-link" @click="visit('projects/'+(trial.from||trial.id))">{{trial.from||trial.id}} · {{t('打开源码目录','Source folder','Dossier source')}} <RightOutlined/></button>
   </div>
   <div class="sb-root" role="alert" v-if="issue">{{issue}}</div>
  </section>
  <TrainingCard v-if="training&&trial&&tab==='code'" :key="trial.id" :training="training" :id="trial.id"/>
  <CodePane v-if="tab==='code'&&trial" :key="trial.id" :run-id="run.id" :trial="trial"/>
  <Spin v-else-if="!data&&busy"/>
  <section v-else-if="tab==='files'&&data&&items" class="panel sb-list">
   <header class="row">
    <nav>
     <button @click="visit()"><FolderOpenOutlined/> {{t('根目录','Root','Racine')}}</button>
     <template v-for="(name,i) in parts" :key="i">
      <RightOutlined/><button @click="visit(parts.slice(0,i+1).join('/'))">{{name}}</button>
     </template>
    </nav>
    <div class="grow"/>
    <Input v-model:value="search" :placeholder="t('搜索整个项目','Search all files','Rechercher dans le projet')" allow-clear><template #prefix><SearchOutlined/></template></Input>
    <Button @click="creating=true"><FolderAddOutlined/>{{t('新建目录','New folder','Nouveau dossier')}}</Button>
   </header>
   <div class="sb-table">
    <div class="sb-row sb-label"><span>{{t('名称','Name','Nom')}}</span><span>{{t('修改时间','Modified','Modification')}}</span><span>{{t('大小','Size','Taille')}}</span><span/></div>
    <div v-for="path in items.folders" :key="path" class="sb-row">
     <button @click="visit(path)"><FolderFilled class="sb-folder"/>{{search.trim()?path:nameOf(path)}}</button>
     <span/><span/><span><RightOutlined/></span>
    </div>
    <div v-for="f in items.files" :key="f.path" class="sb-row">
     <button @click="opened=f" :title="f.path">
      <CodeOutlined v-if="/\.(py|ps1|sh)$/.test(f.path)"/><DatabaseOutlined v-else-if="f.path.endsWith('.npz')"/><FileOutlined v-else/>
      {{search.trim()?f.path:nameOf(f.path)}}
     </button>
     <span>{{timestamp(f.modified,true)}}</span><span>{{bytes(f.size)}}</span>
     <a download :href="sourceUrl(run.id,f.path)" :aria-label="t('下载','Download','Télécharger')+' '+nameOf(f.path)"><DownloadOutlined/></a>
    </div>
    <p v-if="!items.files.length&&!items.folders.length" class="sb-empty">{{search?t('没有匹配项','No matches','Aucun résultat'):t('目录为空','Empty folder','Dossier vide')}}</p>
   </div>
   <footer class="row"><button v-if="folder" class="text-link" @click="visit(parentOf(folder))">{{t('上一级','Parent folder','Dossier parent')}}</button>
    <div class="grow"/>{{items.folders.length}} {{t('个目录','folders','dossiers')}} · {{items.files.length}} {{t('个文件','files','fichiers')}}</footer>
  </section>
  <div v-else-if="data&&limits" class="ol-layout">
   <section class="panel ol-body">
    <h3><DesktopOutlined/>{{t('执行资源','Allocated resources','Ressources allouées')}}</h3>
    <dl>
     <dt>{{t('目标主机','Host','Hôte')}}</dt><dd>{{limits.location==='ssh'?'SSH · '+limits.host:t('本机','Local','Local')}}</dd>
     <dt>{{t('运行时','Runtime','Environnement')}}</dt><dd>{{data.detail}}</dd>
     <template v-if="card?.representation">
      <dt>{{t('研究对象','Representation','Représentation')}}</dt>
      <dd>{{card.trainable?t('可训练网络','Trainable network','Réseau entraînable'):card.representation==='first_layer'?t('只读首层激活','Read-only first layer','Première couche en lecture seule'):t('输入数据','Input','Entrée')}}</dd>
     </template>
     <dt>{{t('框架','Libraries','Bibliothèques')}}</dt><dd>{{limits.torch?'PyTorch · ':''}}NumPy · SciPy · scikit-learn</dd>
     <dt>CPU</dt><dd>{{limits.cpus}}</dd>
     <dt>{{t('内存','RAM','Mémoire')}}</dt><dd>{{formatMemory(limits.memory_mb)}}</dd>
     <dt>GPU</dt><dd>{{limits.gpu?formatMemory(limits.gpu_memory_mb):t('未启用','Off','Désactivé')}}</dd>
     <dt>{{t('单次执行上限','Timeout per job','Durée par tâche')}}</dt><dd>{{limits.timeout}} s</dd>
     <template v-if="limits.torch&&limits.epochs"><dt>{{t('训练轮次上限','Max epochs','Époques maximum')}}</dt><dd>{{limits.epochs}}</dd></template>
    </dl>
   </section>
   <section class="panel ol-body sb-env">
    <h3><CloudOutlined/>{{t('连接与环境文件','Connection files','Fichiers de connexion')}}</h3>
    <p>{{t('选择文件可预览内容。脚本仅供检查或下载，预览不会执行。','Open a file to inspect it. Scripts never run in preview.','Aperçu et téléchargement sans exécution des scripts.')}}</p>
    <button v-for="f of environment" :key="f.path" @click="opened=f"><FileTextOutlined/>{{nameOf(f.path)}}<RightOutlined/></button>
    <small v-if="!environment.length">{{t('本次研究没有保存环境文件。','No runtime files were saved for this study.','Aucun fichier d’environnement conservé.')}}</small>
    <p><CheckCircleOutlined/> {{t('仅列出项目可见文件。私有数据分组不在清单内。','Private splits are excluded from this listing.','Les partitions privées sont exclues.')}}</p>
   </section>
   <section v-if="run.brief" class="panel ol-body sb-brief">
    <h3><FileTextOutlined/>{{run.brief.title}}</h3>
    <StudyBrief :run="run"/>
   </section>
  </div>
 </div>
 <Modal v-model:open="creating" :title="t('新建目录','New folder','Nouveau dossier')" :confirm-loading="saving"
   :ok-button-props="{disabled:!folderName(newFolder.trim())}" @ok="create" @cancel="newFolder=''">
  <p>{{base}} /</p><Input v-model:value="newFolder" :maxlength="56" :placeholder="t('目录名称','Folder name','Nom du dossier')" @press-enter="create"/>
  <p>{{t('个人目录统一放在 projects 下，实验编号保留给系统。','Use projects for personal folders. Trial IDs are reserved.','Dossiers personnels dans projects. Identifiants réservés.')}}</p>
 </Modal>
 <Drawer :open="!!opened" :width="740" :title="opened?.path" @close="opened=undefined">
  <template v-if="opened">
   <div class="row sb-preview">
    <span>{{bytes(opened.size)}} · {{timestamp(opened.modified,true)}}</span>
    <div class="grow"/>
    <Button :href="sourceUrl(run.id,opened.path)" download><DownloadOutlined/>{{t('下载原文件','Download','Télécharger')}}</Button>
   </div>
   <Spin v-if="loading"/>
   <p v-else-if="failed">{{failed}}</p>
   <p v-else-if="!canRead(opened)">{{t('二进制文件或大于 1 MiB，请下载查看。','Binary or over 1 MiB. Download to view.','Binaire ou plus de 1 Mio. Téléchargez le fichier.')}}</p>
   <Article v-else-if="opened.path.toLowerCase().endsWith('.md')" :content="preview"/>
   <pre v-else class="sb-raw">{{preview}}</pre>
  </template>
 </Drawer>
</template>
<style scoped>
.sb-panel{min-width:0;display:grid;gap:16px;grid-template-columns:minmax(0,1fr)}
.sb-panel .panel{margin:0}
.sb-bar{padding:14px 20px}
.sb-head,.sb-list header{flex-wrap:wrap;gap:14px}
.sb-root,.sb-limits,.sb-list nav{display:flex;align-items:center;gap:10px;min-width:0}
.sb-limits{font-size:13px;line-height:1.6;color:var(--text);flex-wrap:wrap;font-variant-numeric:tabular-nums}
.sb-limits .anticon,.sb-root>.anticon{color:var(--accent);font-size:16px}
.sb-limits i{width:1px;height:13px;background:var(--line)}
.sb-root{font-size:13px;color:var(--muted);margin-top:12px}
.sb-root span{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.sb-root button{flex-shrink:0}
.sb-list{overflow:hidden}
.sb-brief{grid-column:1/-1}
.sb-brief .ol-brief{max-width:88ch}
.sb-list header,.sb-list footer{padding:14px 22px}
.sb-list nav{flex-wrap:wrap;overflow-wrap:anywhere;color:var(--text);font-size:14px;font-weight:500}
.sb-list nav button{color:var(--accent)}
.sb-list nav>.anticon{font-size:10px;color:var(--muted)}
.sb-list .ant-input-affix-wrapper{width:min(100%,220px)}
.sb-table{max-height:60vh;overflow:auto}
.sb-row{display:grid;grid-template-columns:minmax(0,1fr) 185px 100px 42px;align-items:center;padding:11px 22px;gap:16px;border-bottom:1px solid var(--line)}
.sb-row:hover,.sb-label{background:var(--canvas)}
.sb-label{position:sticky;top:0;z-index:2}
.sb-row>span,.sb-empty,.sb-env p,.sb-list footer,.sb-preview{font-size:13px;color:var(--muted);line-height:1.7}
.sb-row button,.sb-env button{display:flex;gap:11px;align-items:center;overflow-wrap:anywhere;font-size:14px;color:var(--ink);text-align:left}
.sb-row button:hover,.sb-env button:hover,.sb-row a{color:var(--accent)}
.sb-row .anticon,.sb-env button .anticon{font-size:17px;color:var(--muted)}
.sb-row .sb-folder,.sb-row a .anticon{color:var(--accent)}
.sb-row>:last-child{text-align:center}
.sb-env button{border-bottom:1px solid var(--line);padding:13px 0;width:100%}
.sb-env button .anticon:last-child{margin-left:auto;font-size:12px}
.sb-env p{margin:16px 0}
.sb-env p .anticon{color:#148374}
.sb-empty{text-align:center;padding:36px 18px}
.sb-preview{margin-bottom:15px}
.sb-raw{padding:18px;max-height:none;overflow:auto;white-space:pre;font-size:13px;line-height:1.75}
</style>
