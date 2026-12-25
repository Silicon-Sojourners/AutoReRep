<script setup lang="ts">
import Article from '../components/Article.vue'
import {computed,ref,watch} from 'vue'
import {Button,Segmented,Select,Spin,message} from 'ant-design-vue'
import {CodeOutlined,CopyOutlined,FileTextOutlined,DownloadOutlined,SafetyOutlined,ExpandOutlined,CompressOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {api} from '../api'
import {scoreName,type Trial} from './model'
import {independentFile} from './python'
import PythonSource from './PythonSource.vue'
const props=defineProps<{trial:Trial,runId:string}>()
const version=ref<number>()
const attempts=computed(()=>props.trial.attempts.map((a,i)=>({...a,version:a.version??i+1})))
const current=computed(()=>attempts.value.find(a=>a.version===version.value)??attempts.value.at(-1))
const file=computed(()=>independentFile(props.trial,current.value?.version))
const view=ref<'primary'|'independent'>('primary')
const source=ref(''),waiting=ref(false),unavailable=ref(false)
const text=computed(()=>view.value==='independent'?source.value:current.value?.code||'')
const editor=ref<InstanceType<typeof PythonSource>>()
const anchors=computed(()=>{
 if(!props.trial.plan.site&&!props.trial.task_study)return []
 const lines=text.value.split(/\r?\n/)
 return [
  ['intervene',t('干预组件','Intervention','Intervention')],
  ['witness',t('机制读数','Witness','Mesure interne')],
  ['build_model',t('工程入口','Project','Projet')],
  ['make_component',t('干预组件','Component','Composant')],
  ['prerequisite',t('数学前提','Prerequisite','Prérequis')],
  ['experiment',t('训练过程','Training','Entraînement')]
 ].map(([name,label])=>{
   const symbol=new RegExp('^\\s*def\\s+'+name+'\\s*\\(')
   return {name,label,index:lines.findIndex(s=>symbol.test(s))}
 }).filter(item=>item.index>=0)
})
const formulae=computed(()=>[
 ['candidate',scoreName('candidate')],['baseline',scoreName('baseline')],['control',scoreName('control')],
 ['scaling',t('缩放与归一化','Scaling','Normalisation')],['probe',t('前提测量','Probe','Mesure préalable')]
] as const)
const wide=ref(false)
watch(file,()=>{view.value='primary'})
watch([view,file],async([mode,name],_,cleanup)=>{
 source.value='';unavailable.value=false;waiting.value=false
 if(mode!=='independent'||!name)return
 const controller=new AbortController()
 cleanup(()=>controller.abort())
 waiting.value=true
 try{
  const code=await api.source(props.runId,name,controller.signal)
  if(!controller.signal.aborted)source.value=code
 }catch{if(!controller.signal.aborted)unavailable.value=true}
 finally{if(!controller.signal.aborted)waiting.value=false}
})
async function copyCode(){
 if(!text.value)return
 try{await navigator.clipboard.writeText(text.value);message.success(t('已复制实验源码','Copied','Code copié'))}
 catch{message.warning(t('请选中代码后复制。','Select the code and copy it.','Sélectionnez et copiez le code.'))}
}
</script>
<template>
 <div class="ol-code" :class="{wide}">
  <section class="panel">
   <div class="row">
    <h3><CodeOutlined/>{{trial.id}} · Python</h3>
    <Select v-if="attempts.length>1" size="small" :value="current?.version" :options="attempts.map(a=>({value:a.version,label:'v'+a.version}))" :aria-label="t('代码版本','Version','Version')" @change="v=>version=Number(v)"/>
    <Segmented v-if="file" v-model:value="view" size="small" class="ol-implementation" :options="[
      {value:'primary',label:t('主程序','Primary','Principal')},
      {value:'independent',label:t('独立实现','Independent','Indépendant')}
    ]"/>
    <div class="grow"/>
    <Button size="small" type="text" :disabled="!text" @click="copyCode"><CopyOutlined/>{{t('复制','Copy','Copier')}}</Button>
    <Button size="small" type="text" @click="wide=!wide"><CompressOutlined v-if="wide"/><ExpandOutlined v-else/>{{wide?t('还原','Restore','Restaurer'):t('展开','Expand','Agrandir')}}</Button>
   </div>
   <p class="ol-implementation-note" v-if="view==='independent'">{{file}} · {{t('按同一公式另写，用于先导核对。','A separate implementation of the same formula for pilot checks.','Seconde implémentation de la même formule pour le contrôle pilote.')}}</p>
   <nav v-if="anchors.length" class="ol-symbols">
    <button type="button" class="text-link" v-for="item in anchors" :key="item.name" :title="item.name" @click="editor?.focusRow(item.index)">{{item.label}} <small>L{{item.index+1}}</small></button>
   </nav>
   <p v-if="waiting"><Spin size="small"/></p>
   <p v-else-if="unavailable" class="ol-help">{{t('无法读取独立实现，请核查实验文件。','Source unavailable. Check the experiment files.','Code inaccessible. Vérifiez les fichiers.')}}</p>
   <PythonSource ref="editor" v-else-if="text" :key="view+current?.version" :text="text"/>
   <p v-else-if="trial.audit" class="ol-help">{{t('本轮在编程前结束。','The trial ended before coding.','L’essai s’est arrêté avant la programmation.')}} {{trial.audit.summary}}</p>
   <p v-else class="ol-help">{{t('生成后在此查看 Python 源码和版本记录。','Python code appears here after generation.','Le code Python sera affiché ici.')}}</p>
  </section>
  <div class="ol-stack">
    <section class="panel ol-body">
     <h3><SafetyOutlined/>{{t('代码审阅与修复','Review & repairs','Relecture et corrections')}}</h3>
     <details v-if="current?.from_code" :key="current.version" class="ol-rebuild">
      <summary>v{{current.version}} · {{t('从主程序独立反推公式','Formulae inferred from the primary code','Formules déduites du code principal')}}</summary>
      <template v-for="[key,label] of formulae" :key="key">
       <div v-if="current.from_code[key]"><b>{{label}}</b><Article :content="current.from_code[key]" formula/></div>
      </template>
     </details>
     <p class="ol-help" v-if="!trial.attempts.length">{{trial.state}}</p>
     <div v-for="a in attempts" :key="a.version" class="ol-repair" :class="{current:a.version===current?.version}">
      <button @click="version=a.version"><strong>v{{a.version}}</strong><span>{{a.status}}</span></button>
      <details v-if="a.review&&a.review.length>140"><summary>{{t('查看审阅意见','Read review','Lire l’avis')}}</summary><Article :content="a.review"/></details>
      <Article v-else-if="a.review" :content="a.review"/>
      <Article v-if="a.explanation" :content="a.explanation"/>
      <samp v-if="a.issue&&!a.error">{{a.issue}}</samp>
      <samp v-if="a.error&&a.error!==a.review">{{a.error}}</samp>
     </div>
     <Article v-if="trial.pilot" class="ol-help" :content="trial.pilot"/>
    </section>
    <section class="panel ol-body" v-if="trial.files?.length">
      <h3><FileTextOutlined/>{{t('实验文件','Experiment files','Fichiers')}}</h3>
      <a v-for="name in trial.files" :key="name" :href="'/api/runs/'+runId+'/files/'+encodeURIComponent(name)" download><span>{{name}}</span><DownloadOutlined/></a>
    </section>
  </div>
 </div>
</template>
<style scoped>
.ol-code{display:grid;align-items:start;grid-template-columns:minmax(0,1.9fr) minmax(304px,1fr);gap:18px}
.ol-code.wide{grid-template-columns:minmax(0,1fr)}
.ol-symbols{display:flex;gap:6px 18px;flex-wrap:wrap;padding:0 18px 12px}
.ol-symbols small{color:var(--muted)}
.ol-code .row{padding:13px 18px;flex-wrap:wrap}
.ol-code h3{font-size:15px}
.ol-code .ant-select{min-width:68px}
.ol-repair{margin-top:14px;border-left:3px solid #e2e9f4;padding-left:12px}
.ol-repair.current{border-color:var(--accent)}
.ol-repair button{display:flex;gap:12px;align-items:center;color:var(--accent);width:100%;font-size:13px}
.ol-repair .kb-article,.ol-repair samp{display:block;font-size:13px;color:var(--text);margin:6px 0}
.ol-repair details{border:none;margin:6px 0;padding:0;overflow-wrap:anywhere}
.ol-repair samp{font:12px/1.6 Consolas,monospace;color:#a0442d;overflow-wrap:anywhere}
.ol-code a{display:flex;align-items:center;justify-content:space-between;gap:10px;font-size:13px;color:var(--accent);line-height:1.6;text-decoration:none;overflow-wrap:anywhere;padding:8px 0}
.ol-code a:hover{text-decoration:underline}
.ol-code .panel>p{padding:14px 20px}
.ol-code .panel>.ol-implementation-note{padding:0 18px 12px;color:var(--muted);font-size:12px;overflow-wrap:anywhere}
.ol-rebuild{background:var(--canvas);padding:10px 13px;border-radius:7px;border:none;overflow-wrap:anywhere}
.ol-rebuild summary{font-size:13px;color:var(--accent)}
.ol-rebuild>div{font-size:13px;line-height:1.65;margin:10px 0 2px}
.ol-rebuild b{display:block;color:var(--ink)}
</style>
