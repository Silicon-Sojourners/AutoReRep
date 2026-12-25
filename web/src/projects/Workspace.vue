<script setup lang="ts">
import {computed,ref,watch} from 'vue'
import {Alert,Button,Empty,Input,Segmented,Spin,Tree} from 'ant-design-vue'
import {CodeOutlined,CopyOutlined,FileTextOutlined,FolderOutlined,ReloadOutlined,SearchOutlined} from '@ant-design/icons-vue'
import {errorText} from '../api'
import {t} from '../i18n'
import {projects,type Study} from './model'
import {fileTree,splitDiff,visibleFile} from './files'
import {message} from 'ant-design-vue'

const props=defineProps<{study:Study}>()
const mode=ref('diff'),filter=ref(''),file=ref(''),selected=ref(''),raw=ref(''),source=ref('')
const loading=ref(false),reading=ref(false),issue=ref(''),fileIssue=ref(''),revision=ref(0)
const opened=ref<(string|number)[]>([])
const changes=computed(()=>splitDiff(raw.value))
const lines=computed(()=>{
  const rows=source.value.split('\n',2501)
  return rows.length<=2500?rows:undefined
})
const matches=(name:string)=>name.toLowerCase().includes(filter.value.trim().toLowerCase())
const list=computed(()=>changes.value.filter(item=>matches(item.path)))
const patch=computed(()=>list.value.find(item=>item.path===selected.value)??list.value[0])
const files=computed(()=>props.study.files.filter(matches))
const tree=computed(()=>fileTree(files.value))
const options=computed(()=>[
  {label:t('变更','Changes','Modifications')+' '+changes.value.length,value:'diff'},
  {label:t('全部文件','All files','Fichiers')+' '+props.study.files.length,value:'all'}
])
const counts=computed(()=>changes.value.reduce((acc,c)=>({plus:acc.plus+c.add,minus:acc.minus+c.remove}),{plus:0,minus:0}))
watch([()=>props.study.events.length,()=>props.study.status,revision],async(_,__,invalidate)=>{
  const controller=new AbortController()
  const {signal}=controller
  invalidate(()=>controller.abort())
  issue.value=''
  loading.value=true
  try{
    const diff=await projects.diff(props.study.id,signal)
    if(signal.aborted)return
    raw.value=diff.text
    if(!raw.value&&!file.value)mode.value='all'
  }catch(e){
    if(!signal.aborted)issue.value=errorText(e)
  }finally{if(!signal.aborted)loading.value=false}
},{immediate:true})
watch([mode,files],()=>{
  if(mode.value==='all')file.value=visibleFile(files.value,file.value)
},{immediate:true})
watch([file,revision,()=>props.study.updated_at,mode],async(_,__,invalidate)=>{
  fileIssue.value=''
  if(mode.value!=='all'||!file.value){
    reading.value=false
    source.value=''
    return
  }
  const controller=new AbortController()
  const {signal}=controller
  invalidate(()=>controller.abort())
  reading.value=true
  source.value=''
  try{
    const result=await projects.read(props.study.id,file.value,signal)
    if(!signal.aborted)source.value=result.text
  }catch(e){
    if(!signal.aborted)fileIssue.value=errorText(e)
  }finally{if(!signal.aborted)reading.value=false}
},{immediate:true})
function showFile(path:string){
  const parts=path.split('/')
  opened.value=parts.slice(0,-1).map((_,i)=>parts.slice(0,i+1).join('/')+'/')
  file.value=path
  mode.value='all'
}
async function copy(){
  try{
    await navigator.clipboard.writeText(mode.value==='diff'?patch.value!.lines.join('\n'):source.value)
    message.success(t('已复制','Copied','Copié'))
  }catch{message.warning(t('请选中文本复制。','Select text to copy it.','Sélectionnez le texte à copier.'))}
}
</script>
<template>
 <div class="panel code-lab">
  <header class="row box-head">
    <h3><CodeOutlined/>{{t('工程副本','Working copy','Copie de travail')}}</h3>
    <span v-if="!issue" class="change-count"><b>+{{counts.plus}}</b> <i>−{{counts.minus}}</i></span>
    <div class="grow"/>
    <span class="note">{{t('文本差异以导入时的源码为准。','Text changes relative to the imported source.','Modifications par rapport au code importé.')}}</span>
    <Button size="small" type="text" :aria-label="t('刷新文件','Refresh files','Actualiser les fichiers')" :loading="loading" @click="revision++"><ReloadOutlined/></Button>
  </header>
  <Alert v-if="issue" type="error" show-icon :message="issue"/>
  <div class="code-split">
   <aside>
    <Segmented block v-model:value="mode" :options="options"/>
    <Input v-model:value="filter" allow-clear :placeholder="t('筛选文件名','Filter files','Filtrer les fichiers')" :aria-label="t('筛选文件名','Filter files','Filtrer les fichiers')"><template #prefix><SearchOutlined/></template></Input>
    <div class="sidenav">
      <template v-if="mode==='diff'">
        <button v-for="item in list" :key="item.path" :class="{selected:patch?.path===item.path}" :title="item.path" @click="selected=item.path">
          <span class="tree-label"><FileTextOutlined/><span class="clip">{{item.path.split('/').at(-1)}}</span></span>
          <span class="change-count"><b v-if="item.add">+{{item.add}}</b> <i v-if="item.remove">−{{item.remove}}</i></span>
          <small v-if="item.path.includes('/')" class="clip">{{item.path.slice(0,item.path.lastIndexOf('/'))}}</small>
        </button>
      </template>
      <Tree v-else-if="files.length" block-node :tree-data="tree.roots" :expanded-keys="filter?tree.folders:opened" :selected-keys="[file]" @expand="keys=>opened=keys" @select="keys=>{const key=String(keys[0]||'');if(key&&!key.endsWith('/'))file=key}">
        <template #title="{title,isLeaf,key}"><div class="tree-label" :title="key"><FileTextOutlined v-if="isLeaf"/><FolderOutlined v-else/><span class="clip">{{title}}</span></div></template>
      </Tree>
      <p v-else class="note">{{t('无匹配文件','No matching files','Aucun fichier trouvé')}}</p>
    </div>
   </aside>
   <section class="reader">
     <template v-if="mode==='diff'&&patch">
      <div class="row file-head">
        <b>{{patch.path}}</b>
        <span class="note">{{patch.kind==='add'?t('新增','Added','Ajout'):patch.kind==='delete'?t('已删除','Deleted','Supprimé'):t('修改','Modified','Modifié')}}</span>
        <div class="grow"/>
        <Button v-if="patch.kind!=='delete'" size="small" @click="showFile(patch.path)">{{t('完整文件','View file','Fichier complet')}}</Button>
        <Button size="small" type="text" :aria-label="t('复制变更','Copy diff','Copier les modifications')" @click="copy"><CopyOutlined/></Button>
      </div>
      <pre v-if="patch.lines.length>2500" :key="patch.path">{{patch.lines.join('\n')}}</pre>
      <pre v-else :key="'diff'+patch.path"><code v-for="(line,i) in patch.lines" :key="i" :class="{add:line.startsWith('+'),del:line.startsWith('-'),hunk:line.startsWith('@@')}">{{line||' '}}</code></pre>
     </template>
     <template v-else-if="mode==='all'&&file">
      <div class="row file-head">
       <b>{{file}}</b><div class="grow"/>
       <Button v-if="list.some(item=>item.path===file)" size="small" @click="selected=file;mode='diff'">{{t('查看变更','View changes','Modifications')}}</Button>
       <Button size="small" type="text" :disabled="!source" :aria-label="t('复制文件','Copy file','Copier le fichier')" @click="copy"><CopyOutlined/></Button>
      </div>
      <Spin v-if="reading"/>
      <Alert v-else-if="fileIssue" type="warning" show-icon :message="fileIssue"/>
      <pre v-else-if="lines" class="numbered" :key="file"><code v-for="(line,i) in lines" :key="i" :data-line="i+1">{{line||' '}}</code></pre>
      <pre v-else :key="file">{{source}}</pre>
     </template>
     <Spin v-else-if="loading"/>
     <Empty v-else :description="filter?t('无匹配文件','No matching files','Aucun fichier trouvé'):t('暂无可显示的源码变更','No source changes to show','Aucune modification du code')"/>
   </section>
  </div>
 </div>
</template>
<style scoped>
.code-lab{display:flex;flex:1;min-height:368px;flex-direction:column}
.code-split{display:grid;flex:1;min-height:0;grid-template-columns:var(--rail,310px) minmax(0,1fr);grid-template-rows:minmax(0,1fr)}
aside,.reader{display:flex;flex-direction:column;min-width:0;min-height:0}
aside{border-right:1px solid var(--line);gap:12px;padding:16px}
.code-lab .box-head .note{font-size:12px}
.code-lab .box-head{flex:none}
.code-lab .box-head .change-count{display:flex;gap:8px;background:var(--canvas);padding:2px 8px;border-radius:5px}
.sidenav button:focus-visible{outline-offset:-2px}
.sidenav{flex:1;min-height:0;overflow:auto}
.sidenav button{padding:9px 11px;display:grid;grid-template-columns:minmax(0,1fr) auto;width:100%;gap:2px 8px;font-size:13px;color:var(--text);border-radius:6px}
.sidenav button:hover{background:var(--canvas)}
.sidenav button.selected{background:var(--soft);color:var(--tint);box-shadow:inset 3px 0 var(--accent)}
.sidenav button.selected .anticon{color:var(--tint)}
.sidenav small{font-size:12px;color:var(--muted);grid-column:1/-1;padding-left:20px}
.sidenav :deep(.ant-tree-node-content-wrapper){min-width:0}
.sidenav :deep(.ant-tree-indent-unit){width:15px}
.tree-label{display:flex;gap:7px;align-items:center;font-size:13px}
.tree-label>.anticon{color:var(--muted);flex:none}
.change-count{white-space:nowrap;font-size:12px}
.change-count b{color:#12785b}
.change-count i{font-style:normal;color:#605096}
.file-head{flex:none;min-height:52px;padding:9px 18px;border-bottom:1px solid var(--line);background:var(--canvas)}
.file-head b{font:500 13px/1.55 Consolas,monospace;overflow-wrap:anywhere}
.reader pre{flex:1;overflow:auto;min-height:0;padding:12px 18px;margin:0;border-radius:0;white-space:pre;word-break:normal;max-height:none;color:#243c5e;background:#fcfdff;font-size:13px;tab-size:4;line-height:1.72}
.reader pre:has(code){padding-inline:0;display:flex;flex-direction:column;align-items:flex-start}
.reader code{display:block;min-width:100%;font:inherit;padding-inline:18px}
.reader .add{background:#f5fbfa;box-shadow:inset 3px 0 #75c6b5}
.reader .del{color:#605096;background:#f5f2fd;box-shadow:inset 3px 0 #ab9cdd}
.reader .hunk{color:#425f9f;background:#eff4fe;box-shadow:inset 3px 0 #adc6f7}
.reader .numbered code{padding-left:0}
.reader .numbered code:before{content:attr(data-line);display:inline-block;box-sizing:border-box;padding:0 11px;width:58px;text-align:right;color:#63738d;border-right:1px solid var(--line);margin-right:15px;user-select:none}
.reader code:hover{background:var(--soft)}
.reader .ant-spin{padding:35px}
</style>
