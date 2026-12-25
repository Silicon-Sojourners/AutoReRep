<script setup lang="ts">
import Article from '../components/Article.vue'
import MathLabel from '../components/MathLabel.vue'
import {computed,reactive,ref,watch} from 'vue'
import {Button,Select,Tooltip} from 'ant-design-vue'
import {
 AimOutlined, ApartmentOutlined, ArrowLeftOutlined, CheckCircleFilled, ClusterOutlined,
 CloseCircleFilled, ExperimentOutlined, FullscreenExitOutlined, FullscreenOutlined,
 InfoCircleOutlined, MinusOutlined, PlusOutlined, SafetyCertificateFilled,
 LeftOutlined, RightOutlined, ReadOutlined, CloseOutlined, ArrowUpOutlined, DatabaseOutlined,
 PartitionOutlined, BarChartOutlined, VerticalAlignTopOutlined, VerticalAlignBottomOutlined, CheckOutlined
} from '@ant-design/icons-vue'
import {buildGraph,colors,methodName,roles,type GraphNode} from './graph'
import {focusAt,scaleFor} from './canvas'
import {useGraphNavigation,useHubFrame} from './viewport'
import type {Run,Experiment} from '../api'
import {t} from '../i18n'
import {localized} from '../projects/catalog'
import GraphDetail from './GraphDetail.vue'
import RoundComparison from './RoundComparison.vue'
import FlowLinks from '../components/FlowLinks.vue'

const props=defineProps<{run:Run}>()
const emit=defineEmits<{inspect:[exp:Experiment],hypothesis:[id:string],knowledge:[id:string]}>()
const viewport=ref<HTMLElement>()
const canvas=reactive({width:0,height:0})
const view=reactive({x:0,y:0,k:1})
const full=ref(false)
const selected=ref('')
const branch=ref('')
const hovered=ref('')
const tour=ref(-1)
const overview=ref(false)
const many=computed(()=>props.run.hypotheses.length>2)
const bounds=computed(()=>({top:-view.y/view.k,bottom:(canvas.height-view.y)/view.k}))
const graph=computed(()=>buildGraph(props.run,many.value?bounds.value:undefined))
const nodesById=computed(()=>new Map(graph.value.nodes.map(n=>[n.id,n])))
const detail=computed(()=>nodesById.value.get(selected.value))
const story=computed(()=>{
 const order=new Map(props.run.hypotheses.map((h,i)=>[h.id,i+1]))
 const tail=['hub','direction','trial','review','result']
 const step=(n:GraphNode)=>n.kind==='task'?0:n.kind==='pilot'?1:tail.includes(n.kind)?10*(order.size+1)+tail.indexOf(n.kind):
   (order.get(n.h?.id||'')||0)*10+['revision','hypothesis','route','experiment','audit'].indexOf(n.kind)
 return [...graph.value.nodes].sort((a,b)=>step(a)-step(b))
})
const now=computed(()=>story.value[tour.value])
const active=computed(()=>now.value?.h?.id||branch.value||hovered.value)
const choice=computed(()=>props.run.directions[0])
const foot=computed(()=>props.run.error || (props.run.hypotheses.length ? props.run.conclusion || props.run.summary : props.run.question))
const links=computed(()=>graph.value.edges.map(edge=>{
 const from=nodesById.value.get(edge.from), to=nodesById.value.get(edge.to)
 const path=to?.h?.id||from?.h?.id
 const focused=!!path&&path===active.value
 // Multiple audits share a neutral collector. Focusing restores the color
 // of one audit along its complete path to the shared decision.
 const shared=many.value&&edge.to==='hub'
 return {id:edge.from+'-'+edge.to,path:edge.path,
  color:colors[shared&&!focused?'gray':edge.tone],active:focused,dim:!!active.value&&!!path&&!focused}
}))
const name=computed(()=>t('证据图谱','Evidence Hub','Graphe de preuves').split(' ('))
const rounds=computed(()=>{
 const audits=new Map(graph.value.nodes.filter(n=>n.kind==='audit').map(n=>[n.h?.id,n]))
 return props.run.hypotheses.map(h=>{
   const node=nodesById.value.get(h.id)!, end=audits.get(h.id)
   const r=nodesById.value.get('route-'+h.id)?.route
   const title=r?.specialist?methodName(r,r.specialist):node.title
   const center=node.y+node.height/2
   return {id:h.id,label:h.id+' · '+title,tone:end?.tone||'gray',verdict:end?.title,
    visible:center>=bounds.value.top&&center<=bounds.value.bottom}
 })
})
const options=computed(()=>[{value:'',label:t('全部路径','All paths','Tous les parcours')},
 ...rounds.value.map(row=>({value:row.id,label:row.label}))])

function dim(n:GraphNode){return active.value&&n.h&&n.h.id!==active.value}
function describe(n:GraphNode){
 if(n.kind==='task')return props.run.question
 if(n.kind==='revision')return n.h?.reason
 if(n.kind==='hypothesis')return n.h?.claim
 if(n.kind==='route')return n.h?.transfers?.find(r=>r.method_id===n.route?.specialist)?.adaptation||n.route?.units[0]?.title
 if(n.kind==='experiment'||n.kind==='trial')return n.exp?.audit?.summary||n.caption
 if(n.kind==='audit'||n.kind==='review')return n.exp?.audit?.checks.find(c=>!c.passed)?.detail||n.exp?.audit?.summary
 if(n.kind==='result')return props.run.conclusion
 if(n.direction)return n.direction.operation
 return n.title+' · '+n.caption
}
function pctOf(n:GraphNode,kind:string){return n.exp?.audit?.validity==='X'?undefined:n.exp?.audit?.metrics.find(m=>m.name===kind+'准确率')?.value}
function difference(n:GraphNode){
 const a=pctOf(n,'主方法'), b=pctOf(n,'基线')
 if(a==null||b==null)return ''
 const delta=a-b
 return (delta>0?'+':'')+delta.toFixed(2)+' pp'
}
const labelColor=(n:GraphNode)=>({'--tone':colors[n.tone]})

let follow=true
const {dragging,zoom,gestures}=useGraphNavigation({
 host:viewport,canvas,view,graph,many,blocked:overview,
 minZoom:()=>Math.min(.48,scaleFor(canvas,graph.value,false)),maxZoom:2.5,speed:.0016,
 onMove(){follow=false;overview.value=false},
 onScroll(){if(tour.value<0)branch.value=''}
})
function place(k:number,center:{x?:number,y?:number}={}){
 if(canvas.width&&canvas.height)Object.assign(view,focusAt(canvas,graph.value,k,center))
}
function fit(){
 if(!canvas.width||!canvas.height)return
 const focus=nodesById.value.get(branch.value)
 const k=scaleFor(canvas,graph.value,many.value,!!focus)
 place(k,{y:focus?focus.y+focus.height/2:graph.value.height})
 follow=true
}
function reset(){
 overview.value=false
 branch.value=''
 hovered.value=''
 fit()
}
function focusRound(id:string,force=false){
 branch.value=!force&&!overview.value&&branch.value===id?'':id
 overview.value=false
 hovered.value=''
 if(branch.value)fit()
}
function guide(index:number){
 branch.value=''
 hovered.value=''
 overview.value=false
 tour.value=index
 if(index<0){fit();return}
 const n=now.value
 if(!n)return
 const k=Math.max(view.k,.96)
 follow=false
 const first=n.kind==='task'||n.kind==='pilot'
 place(k,{x:n.x+n.width/2,y:first?0:n.kind==='hub'?graph.value.height:n.y+n.height/2})
}
function key(e:KeyboardEvent){
 if(selected.value)return
 if(tour.value>=0){
  if(e.key==='ArrowLeft')guide(Math.max(0,tour.value-1))
  if(e.key==='ArrowRight')guide(Math.min(story.value.length-1,tour.value+1))
  if(e.key==='Escape')guide(-1)
 }else if(e.key==='Escape'){
  if(overview.value)reset()
  else full.value=false
 }
}
function reveal(n:GraphNode,e:FocusEvent){
 const btn=e.currentTarget as HTMLElement
 if(!btn.matches(':focus-visible')||!viewport.value)return
 viewport.value.scrollTo(0,0)
 if(n.y<bounds.value.top||n.y+n.height>bounds.value.bottom||n.x*view.k+view.x<0||(n.x+n.width)*view.k+view.x>canvas.width){
  follow=false
  place(view.k,{x:n.x+n.width/2,y:n.y+n.height/2})
 }
}
function leave(){
 selected.value=''
 full.value=false
}
watch(()=>props.run.id,()=>{leave();tour.value=-1;reset()})
watch(()=>graph.value.height,()=>{if(follow)fit()})
useHubFrame(viewport,size=>{
 Object.assign(canvas,{width:size.width,height:size.height})
 if(tour.value>=0)guide(tour.value)
 else fit()
},key)
</script>

<template>
 <section class="ev-board" :class="{'ev-full':full,'ev-long':many&&!overview}">
  <header class="ev-tools">
   <div class="ev-heading">
    <h3><ApartmentOutlined/><span>{{ name[0] }}<small v-if="name[1]">({{name[1]}}</small></span></h3>
    <MathLabel :title="run.question" :text="run.question"/>
   </div>
   <Button v-if="run.hypotheses.length>1&&tour<0" class="ev-compare" :aria-pressed="overview" @click="overview?reset():(overview=true)">
    <ApartmentOutlined v-if="overview"/><BarChartOutlined v-else/>
    {{overview?t('返回图谱','Graph','Graphe'):t('轮次对比','Compare','Comparer')}}
   </Button>
   <Button v-if="story.length>1&&tour<0" class="tour-start" @click="guide(0)"><ReadOutlined/>{{t('逐步读图','Walkthrough','Parcours')}}</Button>
   <template v-if="!overview">
   <Select v-if="tour<0&&!many&&options.length>2" :aria-label="t('突出显示假设路径','Focus hypothesis','Isoler une hypothèse')" :value="branch" @change="value=>{branch=String(value);fit()}" :options="options" :dropdown-match-select-width="false" style="width:144px" class="ev-branch-picker"/>
   <div class="ev-scale">
    <Button type="text" :aria-label="t('缩小','Zoom out','Réduire')" @click="zoom(.82)"><MinusOutlined/></Button>
    <Tooltip :title="t('适应画布','Fit','Ajuster')"><button @click="reset()" class="ev-value" :aria-label="t('适应画布','Fit','Ajuster')">{{ Math.round(view.k*100) }}%</button></Tooltip>
    <Button type="text" :aria-label="t('放大','Zoom in','Agrandir')" @click="zoom(1/.82)"><PlusOutlined/></Button>
   </div>
   <Tooltip :title="t('重新居中','Recenter','Recentrer')"><Button type="text" :aria-label="t('重新居中','Recenter','Recentrer')" @click="reset()"><AimOutlined/></Button></Tooltip>
   </template>
   <Tooltip :title="full?t('退出全屏','Exit full screen','Quitter le plein écran'):t('全屏查看','Full screen','Plein écran')"><Button type="text" :aria-label="full?t('退出全屏','Exit full screen','Quitter le plein écran'):t('全屏查看','Full screen','Plein écran')" @click="full=!full">
    <FullscreenExitOutlined v-if="full"/><FullscreenOutlined v-else/>
   </Button></Tooltip>
  </header>
  <nav v-if="many&&tour<0&&!overview" class="ev-index" :aria-label="t('研究轮次','Rounds','Tours')">
   <button class="ev-fit" @click="focusRound(rounds[0].id,true)"><VerticalAlignTopOutlined/> {{t('首轮','First','Début')}}</button>
   <div class="ev-rounds" :class="{packed:rounds.length>14,wrap:rounds.length>24}" :style="{'--cols':Math.ceil(rounds.length/2)}">
    <button v-for="(r,i) in rounds" :key="r.id" :style="{'--tone':colors[r.tone]}"
      :title="[r.label,r.verdict].filter(Boolean).join(' · ')" :aria-label="[r.label,r.verdict].filter(Boolean).join(' · ')"
      :aria-pressed="branch===r.id" :class="{visible:r.visible,chosen:choice?.hypothesis_id===r.id}"
      @click="focusRound(r.id)">
      {{rounds.length>14?i+1:r.id}}
    </button>
   </div>
   <button class="ev-end" @click="reset()">
    <VerticalAlignBottomOutlined/>{{choice?t('干预','Holdout','Réserve'):t('最新','Latest','Récent')}}
   </button>
  </nav>
  <div ref="viewport" class="ev-map" :class="{'ev-overview':overview,'ev-drag':dragging,'ev-compact':graph.height<260,'ev-dense':view.k<.91}" v-on="gestures" @dblclick.self="reset()">
   <RoundComparison v-if="overview" :run="run" @focus="focusRound"/>
   <div v-else class="ev-world" @dblclick.self="reset()" :style="{width:graph.width+'px',height:graph.height+'px',transform:'translate('+view.x+'px,'+view.y+'px) scale('+view.k+')'}">
    <FlowLinks :links="links" :width="graph.width" :height="graph.height"/>
    <button v-for="n in graph.nodes" :key="n.id" :data-id="n.id" class="ev-node" :class="['ev-'+n.kind,'t-'+n.tone,{dim:dim(n),spot:now?.id===n.id}]"
      :style="{...labelColor(n),top:n.y+'px',left:n.x+'px',width:n.width+'px',height:n.height+'px'}"
      :title="n.kind==='experiment'&&pctOf(n,'主方法')!=null?t('主方法 ','Candidate ','Candidat ')+pctOf(n,'主方法')?.toFixed(2)+'% · '+t('基线','Baseline','Référence')+' '+pctOf(n,'基线')?.toFixed(2)+'%':n.kind==='audit'?n.exp?.audit?.summary:n.kind==='route'?t('点击查看研究单元的迁移依据与方法角色','View transfer assumptions and method roles','Voir hypothèses de transfert et rôles'):undefined"
      :aria-label="[n.label,n.title,n.caption].join(t('，',', ',', '))" @focus="reveal(n,$event)" @mouseenter="hovered=n.h?.id||''" @mouseleave="hovered=''" @click="selected=n.id">
     <template v-if="n.kind==='revision'">
      <ArrowLeftOutlined/>{{ n.label }} · {{ n.title }}
     </template>
     <template v-else-if="n.kind==='pilot'">
      <span class="pilot-icon"><PartitionOutlined/></span>
      <span>{{ n.label }} · {{ n.title }}<small>{{ n.caption }}</small></span>
     </template>
     <template v-else-if="n.kind==='route'&&n.route">
      <span class="ev-kicker"><ClusterOutlined/>{{ n.label }}<small>{{ n.unitCount }} {{t('单元','units','unités')}}</small></span>
      <span class="ev-role" v-for="(title,key) in roles" :key="key">
        <span>{{ title }}</span><b>{{methodName(n.route,n.route[key])}}</b>
      </span>
     </template>
     <template v-else-if="n.kind==='hub'">
      <span class="hub-mark" aria-hidden="true"><svg viewBox="0 0 66 36" fill="none">
       <path d="M6 5H16C26 5 22 18 34 18M6 31H16C26 31 22 18 34 18M6 18H45" stroke="#c3d7ff" stroke-width="3" stroke-linecap="round"/>
       <g fill="white"><rect x="1" y="1" width="8" height="8" rx="2.5"/><rect x="1" y="14" width="8" height="8" rx="2.5"/><rect x="1" y="27" width="8" height="8" rx="2.5"/></g>
       <path d="M45 18L55 8L65 18L55 28Z" stroke="white" stroke-linejoin="round" stroke-width="2.5" fill="#ffffff40"/>
      </svg></span>
      <strong>{{ n.label }}</strong>
      <b>{{ n.title }}</b><small>{{ n.caption }}</small>
     </template>
     <template v-else>
      <span class="ev-kicker">
       <DatabaseOutlined v-if="n.kind==='task'"/>
       <ExperimentOutlined v-else-if="n.kind==='experiment'||n.kind==='trial'"/>
       <SafetyCertificateFilled v-else-if="n.kind==='result'&&n.tone==='green'"/>
       <template v-else-if="n.kind==='audit'||n.kind==='review'">
        <CheckCircleFilled v-if="n.tone==='green'"/><CloseCircleFilled v-else-if="n.tone==='red'"/><InfoCircleOutlined v-else/>
       </template>
       {{ n.label }}
      </span>
      <span v-if="n.kind==='hypothesis'" class="hyp-mark" aria-hidden="true">
        <svg v-if="n.h?.strategy==='subspace'" viewBox="0 0 32 32"><path d="M2 20 19 10 30 16 13 26Z" fill="#8caff6"/><path d="M2 14 19 4 30 10 13 20Z" fill="#4772df"/></svg>
        <svg v-else viewBox="0 0 32 32"><g v-for="x in 5" :key="x"><rect :x="x*6-5" y="5" width="4" height="22" rx="1.5" :fill="x%2?'#167f85':'#b3dcda'"/></g></svg>
      </span>
      <span v-if="n.kind==='direction'||n.kind==='trial'||n.kind==='review'||n.kind==='result'" class="ev-seal">
        <PartitionOutlined v-if="n.kind==='direction'"/><ExperimentOutlined v-else-if="n.kind==='trial'"/>
        <SafetyCertificateFilled v-else-if="n.tone==='green'"/><CloseCircleFilled v-else-if="n.tone==='red'"/><InfoCircleOutlined v-else/>
      </span>
      <strong><MathLabel :text="n.title"/></strong>
      <span class="ev-rule" v-if="n.kind==='experiment'&&pctOf(n,'主方法')!=null"><i :style="{width:pctOf(n,'主方法')+'%'}"/><em v-if="pctOf(n,'基线')!=null" :style="{left:pctOf(n,'基线')+'%'}"/></span>
      <small v-if="n.kind==='experiment'&&difference(n)" class="ev-delta">{{t('较基线','vs baseline','vs référence')}} <b>{{difference(n)}}</b></small>
      <small v-else><MathLabel :text="n.caption"/></small>
      <span v-if="n.kind==='audit'&&choice?.source===n.id&&choice?.hypothesis_id===n.h?.id" class="ev-chosen"><CheckOutlined/> {{t('选中','Selected','Retenu')}}</span>
      <span class="ev-checks" v-if="n.kind==='audit'&&n.exp?.audit?.checks.length"><i v-for="c in n.exp.audit!.checks" :key="c.name" :class="{pass:c.passed}" :title="c.name+' · '+c.detail"/></span>
     </template>
    </button>
    <button v-if="choice" class="ev-bridge" :style="{top:graph.band-8+'px'}" @click="focusRound(choice.hypothesis_id,true)"
     :title="t('定位来源','Show source','Voir la source')+' · '+choice.hypothesis_id"><ArrowUpOutlined/> {{t('依据 '+choice.source+' 进入独立验证','Holdout test based on '+choice.source,'Test indépendant selon '+choice.source)}}</button>
    <div v-if="!run.hypotheses.length" class="ev-wait">
     <ClusterOutlined class="ev-prep" aria-hidden="true"/><div><b>{{run.status==='completed'?t('本次研究没有形成可检验假设','No testable hypothesis emerged','Aucune hypothèse vérifiable'):t('尚未生成假设','No hypothesis yet','Aucune hypothèse')}}</b><Article :content="localized(run)"/></div>
    </div>
   </div>
  </div>
  <footer v-if="now" class="story">
   <div class="row">
    <Button :disabled="!tour" :aria-label="t('上一步','Back','Retour')" @click="guide(tour-1)"><LeftOutlined/></Button>
    <span>{{tour+1}} / {{story.length}}</span>
    <Button :disabled="tour===story.length-1" :aria-label="t('下一步','Next','Suivant')" @click="guide(tour+1)"><RightOutlined/></Button>
   </div>
   <button class="read-note" @click="selected=now.id"><b>{{now.label}} <ArrowUpOutlined :rotate="45"/></b><Article :content="describe(now)" excerpt/></button>
   <Button type="text" :aria-label="t('结束读图','Finish','Quitter')" @click="guide(-1)"><CloseOutlined/></Button>
  </footer>
  <footer v-else-if="overview" class="ev-key">
   <span>{{t('点击任一轮次定位证据图中的完整路径。','Select a round to locate its path.','Sélectionnez un tour pour retrouver son parcours.')}}</span>
   <span class="ev-tips">{{t('仅列出诊断实验，留出结果单独验证。','Diagnostics only. Holdout evaluated separately.','Diagnostics uniquement. Évaluation séparée sur la réserve.')}}</span>
  </footer>
  <footer v-else class="ev-key">
   <span v-for="(name,k) in {blue:t('研究','Study','Étude'),violet:t('修订与比较','Revision','Révision'),green:t('支持','Support','Appui'),red:t('反向或无效','Against / invalid','Infirmé ou invalide'),amber:t('未决','Open','Indécis')}" :key="k"><i :style="{background:colors[k]}"/>{{ name }}</span>
   <span class="ev-tips" v-if="many">{{t('滚轮浏览轮次 · Ctrl + 滚轮缩放','Scroll rounds · Ctrl + scroll to zoom','Défilement par tour · Ctrl + molette pour zoomer')}}</span>
   <span class="ev-tips" v-else>{{t('柱条为准确率，竖线为基线 · 短格为逐项审计','Bar = accuracy · Tick = baseline · Segments = checks','Barre = exactitude · Trait = référence · Segments = contrôles')}}</span>
  </footer>
  <div v-if="foot&&!now" class="ev-brief">
   <b>{{ run.conclusion?t('研究结论','Conclusion','Conclusion'):t('当前进度','Progress','Progression') }}</b><Article :content="foot"/>
  </div>
  <GraphDetail v-if="detail" :n="detail" :run="run" @close="selected=''"
   @inspect="leave();emit('inspect',$event)" @hypothesis="leave();emit('hypothesis',$event)" @knowledge="leave();emit('knowledge',$event)"/>
 </section>
</template>

<style scoped src="./hub.css"></style>
