<script setup lang="ts">
import { computed,defineAsyncComponent,onBeforeUnmount,onMounted,ref,shallowRef,watch } from 'vue'
import { Input,Select,Pagination,Spin,Empty,Alert,Button,Segmented,Tooltip,Tag,message } from 'ant-design-vue'
import { SearchOutlined,ArrowLeftOutlined,ArrowRightOutlined,ReadOutlined,NodeIndexOutlined,SyncOutlined,
  DatabaseOutlined,InfoCircleOutlined,CloseOutlined,BookOutlined,FunctionOutlined,FileTextOutlined,DeploymentUnitOutlined,TableOutlined,BranchesOutlined } from '@ant-design/icons-vue'
import { api,errorText,type Entry,type Network,type Kind,type Settings } from '../api'
import { t,ui,locale } from '../i18n'
import { project,descend,type Group,type Scope } from '../network'
import { names,color,kinds,types,entryTitle,matchReason,companionTag } from '../atlas/titles'
import Graph from './Map.vue'
import MathLabel from './MathLabel.vue'
import '../atlas/atlas.css'
const Detail=defineAsyncComponent(()=>import('../atlas/Detail.vue'))
const props=defineProps<{path:string,settings?:Settings}>()
const edition=computed(()=>{
 const config=props.settings
 if(data.value?.stats.source!=='local')return t('内置示例','Examples','Exemples')
 if(config?.kb_path&&config.libraries?.paper===config.kb_path)return t('论文版','Paper edition','Édition de référence')
 if(config?.kb_path&&config.libraries?.extended===config.kb_path)return t('论文版 + Frontiers 2026','Paper + Frontiers 2026','Référence + Frontiers 2026')
 return t('本地知识库','Local catalog','Catalogue local')
})
const emit=defineEmits<{visit:[path:string]}>()
const data=shallowRef<Network>()
const query=ref('')
const kind=ref<Kind>('unit')
const page=ref(1)
const issue=ref(''),searchIssue=ref('')
const searching=ref(false),syncing=ref(false)
const matches=shallowRef<Entry[]>()
const scope=ref<Scope>({})
const view=ref<'flow'|'matrix'>('flow')
const list=ref<HTMLElement>()
const route=computed(()=>{
 const [path,query]=props.path.split('?')
 const referrer=new URLSearchParams(query).get('from')||''
 const from=/^(?:run\/[a-z0-9]{32}(?:\/[a-z]+(?:\/[A-Za-z]+\d+)?)?|projects\/[\w-]+(?:\/[a-z]+(?:\/[\w-]+)?)?)$/.test(referrer)?referrer:''
 try{return {id:decodeURIComponent(path.split('/')[1]||''),from}}catch{return {id:'',from}}
})
const label=computed(()=>names(data.value!))
const selected=computed(()=>data.value&&project(data.value,scope.value,matches.value))
const byKind=computed(()=>{
 const result:Record<Kind,Entry[]>={unit:[],method:[],paper:[]}
 for(const n of selected.value?.items??[])result[n.kind].push(n)
 return result
})
const sources=computed(()=>{
 const units=data.value?.nodes.filter(n=>n.kind==='unit')||[]
 const recent=units.filter(n=>n.collection==='frontiers26')
 if(!recent.length)return []
 return [{value:'all',label:t('全部来源','All sources','Tout')+' · '+units.length},
  {value:'base',label:t('原始语料','Original','Initial')+' · '+units.filter(n=>!n.collection).length},
  {value:'frontiers26',label:t('2026 新增','2026 additions','Ajouts 2026')+' · '+recent.length},
  ...['ICLR','ICML','NeurIPS'].map(v=>({value:v,label:v+' 2026 · '+recent.filter(n=>n.venue===v).length}))]
})
function useSource(value:unknown){
 scope.value=value==='all'?{}:{collection:String(value)}
 kind.value='unit'
}
const current=computed(()=>byKind.value[kind.value])
const actual=computed(()=>current.value.slice((page.value-1)*10,page.value*10))
// The directory ranks all hits. During a search the chart follows just this page and its direct links.
const projection=computed(()=>matches.value&&data.value?project(data.value,scope.value,actual.value):selected.value)
const categoryIcons={unit:BookOutlined,method:FunctionOutlined,paper:FileTextOutlined}
const facets=computed(()=>Object.entries(types()).map(([k,name])=>({value:k as Kind,name,icon:categoryIcons[k as Kind]})))
const capability=computed(()=>{
 const entries=data.value?.nodes.filter(n=>n.kind==='method')||[]
 return [
  {label:t('所有方法','All methods','Toutes les méthodes'),value:'all'},
  {label:t('压缩预设','Compression','Compression')+' · '+entries.filter(m=>m.executable).length,value:'primary'},
  {label:t('补充诊断','Diagnostics','Diagnostics')+' · '+entries.filter(m=>m.companion).length,value:'companion'}
 ]
})
const filters=computed(()=>[
 {label:t('全部关系','All links','Tous les liens'),value:'all'},
 ...Array.from(new Set(data.value?.edges.map(e=>e.type))).filter(k=>k!=='provenance').sort().map(k=>({value:k,label:kinds()[k]||k}))
])
const groups=computed(()=>data.value?[
 {key:'domain',id:scope.value.domain},{key:'role',id:scope.value.role},{key:'family',id:scope.value.family}
].filter(s=>s.id!==undefined):[])
function pick(g:Group,other?:Group){
 const end=[g,other].find(a=>a?.level==='unit'||a?.level==='method')
 if(end){open(end.id);return}
 const next=descend(scope.value,g)
 scope.value=other?descend(next,other):next
 kind.value='unit'
}
function useMode(value:unknown){
 scope.value.mode=value==='all'?undefined:value as Scope['mode']
 if(scope.value.mode)kind.value='method'
}
function clear(key:string){
 if(key==='domain')scope.value.role=undefined
 delete scope.value[key as keyof Scope]
}
function reset(){
 scope.value={};query.value='';kind.value='unit'
}
function open(key:string){
 const from=route.value.from
 emit('visit','knowledge/'+encodeURIComponent(key)+(from?'?from='+encodeURIComponent(from):''))
}
let ticket=0,timer:ReturnType<typeof setTimeout>
function search(){
 clearTimeout(timer)
 const request=++ticket
 const term=query.value.trim()
 searchIssue.value=''
 searching.value=!!term
 if(!term){matches.value=undefined;return}
 timer=setTimeout(async()=>{
  try{
   const res=await api.search(term)
   if(request!==ticket)return
   matches.value=res
   const exact=res.find(h=>h.id.toLowerCase()===term.toLowerCase())
   kind.value=exact?.kind??(byKind.value.unit.length?'unit':res[0]?.kind||'unit')
  }catch(err){
   if(request===ticket){matches.value=[];searchIssue.value=errorText(err)}
  }finally{if(request===ticket)searching.value=false}
 },260)
}
watch(query,search)
watch(selected,()=>{
 if(!current.value.length)kind.value=selected.value?.items[0]?.kind||'unit'
})
watch(current,()=>page.value=1)
watch([page,current],()=>{list.value?.scrollTo(0,0)},{flush:'post'})
onBeforeUnmount(()=>{clearTimeout(timer);ticket++})
async function load(refresh=false){
 syncing.value=true
 issue.value=''
 try{
  const fresh=refresh?await api.reindex():await api.graph()
  const before=data.value?.stats
  data.value=fresh
  if(refresh){
   const delta=fresh.stats.units-(before?.units||0)
   const adjustment=delta?' · '+(delta>0?'+':'')+delta+' '+types().unit:''
   message.success(t('已重读本地目录','Catalog reloaded','Catalogue actualisé')+adjustment)
   scope.value={};search()
  }
 }catch(err){issue.value=errorText(err)}
 finally{syncing.value=false}
}
onMounted(()=>load())
</script>
<template>
 <div class="page library">
  <header class="at-head">
   <div class="at-title">
    <h1><DeploymentUnitOutlined/> {{t('研究单元图谱','Research atlas','Atlas de recherche')}}</h1>
    <span v-if="data" :class="{'local-source':data.stats.source==='local'}"><DatabaseOutlined/> {{edition}}</span>
   </div>
   <div class="at-tools">
    <Select v-if="sources.length" class="at-collection" :aria-label="t('来源范围','Sources','Sources')" :value="scope.collection||'all'" :options="sources" :dropdown-match-select-width="false" @change="useSource"/>
    <Input v-model:value="query" :aria-label="t('搜索知识库','Search catalog','Rechercher dans le catalogue')" :placeholder="t('搜索问题、方法或编号','Question, method or ID','Question, méthode ou ID')" allow-clear>
     <template #prefix><SearchOutlined/></template><template #suffix><Spin v-if="searching" size="small"/></template>
    </Input>
    <Tooltip :title="t('重新读取配置目录中的论文、单元和关系','Reload papers, units and links from the configured directory','Relire les articles, unités et liens du dossier configuré')">
     <Button :loading="syncing" @click="load(true)"><SyncOutlined/>{{t('更新索引','Reindex','Réindexer')}}</Button>
    </Tooltip>
   </div>
  </header>
  <Alert v-if="issue||searchIssue" show-icon type="error" :message="issue||searchIssue">
   <template #action><Button @click="searchIssue?search():load(!!data)">{{t('重试','Retry','Réessayer')}}</Button></template>
  </Alert>
  <template v-if="data&&selected&&projection">
   <div class="at-info">
    <span v-for="item in facets" :key="item.value">
     <component :is="item.icon"/>{{item.name}} <b>{{data.stats[item.value==='unit'?'units':item.value==='paper'?'papers':'methods']}}</b>
    </span>
    <span><BranchesOutlined/>{{t('单元与方法的关系','Unit–method links','Liens unités–méthodes')}} <b>{{data.stats.relations.toLocaleString(locale())}}</b></span>
    <div class="grow"/>
    <button v-if="route.from" class="text-link" @click="emit('visit',route.from)"><ArrowLeftOutlined/> {{t('返回研究','Back to study','Retour à l’étude')}}</button>
   </div>
   <main class="at-panels">
    <section class="panel at-map-panel">
     <div class="at-map-tools">
      <Segmented v-model:value="view" :options="[{value:'flow'},{value:'matrix'}]">
       <template #label="{value}"><BranchesOutlined v-if="value==='flow'"/><TableOutlined v-else/> {{value==='flow'?t('关联流向','Flow','Flux'):t('覆盖矩阵','Matrix','Matrice')}}</template>
      </Segmented>
      <div class="at-selects">
       <Select :value="scope.relation||'all'" :aria-label="t('关系类型','Relation type','Type de lien')" :options="filters" :dropdown-match-select-width="false" @change="v=>scope.relation=v==='all'?undefined:String(v)"/>
       <Select :value="scope.mode||'all'" :aria-label="t('方法用途','Method role','Rôle de la méthode')" :options="capability" :dropdown-match-select-width="false" @change="useMode"/>
      </div>
     </div>
     <div v-if="groups.length||scope.collection||scope.mode||scope.relation||query" class="at-filters">
      <button v-for="s in groups" :key="s.key" :title="label(s.id!,true)" @click="clear(s.key)">
       <span class="clip">{{label(s.id!)}}</span> <CloseOutlined/>
      </button>
      <span class="at-tally"><template v-if="matches">{{t('本页关联','On this page','Cette page')}} · </template>{{projection.units.length}} {{types().unit}} · {{projection.methods.length}} {{types().method}} · {{projection.flow.total}} {{t('关系','links','liens')}}</span>
      <button class="text-link" @click="reset">{{t('清除筛选','Clear all','Réinitialiser')}}</button>
     </div>
     <Graph :flow="projection.flow" :names="label" :matrix="view==='matrix'" @pick="pick"/>
     <footer class="at-foot">
      <span><NodeIndexOutlined/>
       {{view==='flow'?t('悬停查看数量，选择领域、方法族或连线查看条目。','Hover for counts. Choose a domain, family or link to see its entries.','Survolez pour compter. Choisissez un domaine, une famille ou un lien.'):t('颜色越深，关系越多。选择单元格查看对应条目。','Darker cells have more links. Select a cell to explore.','Plus la couleur est foncée, plus les liens sont nombreux. Sélectionnez une case.')}}
      </span>
      <Tooltip :title="t('关系包含应用、定义、诊断与对比。对比只说明边界。关联频次不能代表证据强度。','Links cover applications, definitions, diagnoses and contrasts. Contrasts only mark limits. Frequency does not measure evidence quality.','Les liens comprennent applications, définitions, diagnostics et contrastes. Les contrastes indiquent les limites. La fréquence ne mesure pas la qualité des preuves.')">
       <InfoCircleOutlined/>
      </Tooltip>
     </footer>
    </section>
    <section class="panel directory">
     <div class="at-list-head">
      <h3><ReadOutlined/><span>{{query.trim()?t('检索结果','Search results','Résultats'):t('条目目录','Catalog','Catalogue')}}</span></h3>
      <span>{{selected.items.length.toLocaleString(locale())}} {{t('项','items','éléments')}}</span>
     </div>
     <div class="at-kinds">
      <button v-for="f in facets" :key="f.value" :aria-pressed="kind===f.value" @click="kind=f.value">{{f.name}} <span>{{byKind[f.value].length}}</span></button>
     </div>
     <div ref="list" class="kb-scroll">
      <div v-if="searching" class="busy"><Spin size="small"/></div>
      <template v-else>
       <button v-for="n in actual" :key="n.id" class="entry-row" :style="{'--tone':n.kind==='method'?'var(--accent)':color(n.group)}" @click="open(n.id)">
        <div><i/>{{n.id}}<span class="clip" :title="label(n.group,true)">{{ui.primary==='zh'&&n.subtopic||label(n.group)}}</span><ArrowRightOutlined/></div>
        <b :title="entryTitle(n)"><small class="venue" v-if="n.venue">{{n.venue}} ’26</small><MathLabel :text="entryTitle(n)"/></b>
        <p v-if="n.match?.reason"><MathLabel :text="matchReason(n.match)"/></p>
        <Tag v-if="n.executable||n.companion" color="blue">{{companionTag(n)}}</Tag>
       </button>
       <Empty v-if="!actual.length" :description="t('当前范围没有匹配条目','No matches in this scope','Aucun résultat pour cette sélection')"/>
      </template>
     </div>
     <Pagination v-if="current.length>10" v-model:current="page" :total="current.length" size="small" simple/>
    </section>
   </main>
   <Detail v-if="route.id" :id="route.id" :catalog="data" :from="route.from" :match="matches?.find(h=>h.id===route.id)?.match"
     @close="emit('visit','knowledge'+(route.from?'?from='+encodeURIComponent(route.from):''))" @back="emit('visit',route.from)" @open="open"/>
  </template>
  <div v-if="!issue&&!data" class="busy"><Spin/></div>
 </div>
</template>
<style scoped>
.at-collection{min-width:166px}
.at-tools{flex-wrap:wrap}
.venue{font-size:11px;color:var(--accent);margin-right:7px;vertical-align:1px;font-weight:600}
</style>
