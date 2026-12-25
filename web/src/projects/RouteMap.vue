<script setup lang="ts">
import {computed,onMounted,onBeforeUnmount,ref,watch,nextTick} from 'vue'
import {ApartmentOutlined,ArrowRightOutlined,HistoryOutlined} from '@ant-design/icons-vue'
import {Button,Empty} from 'ant-design-vue'
import {t} from '../i18n'
import FlowLinks from '../components/FlowLinks.vue'
import Article from '../components/Article.vue'
import {stage,routeLabel,assessmentLabel,type Study} from './model'
import {roadmap} from './roadmap'

const props=defineProps<{study:Study,selection?:string}>()
const emit=defineEmits<{pick:[id:string],activity:[id:string],result:[id:string]}>()
const pane=ref<HTMLElement>()
const width=ref(0)
const selected=computed(()=>props.study.route.find(item=>item.id===props.selection)??props.study.route.find(item=>item.id===props.study.events.at(-1)?.node)??props.study.route.findLast(item=>item.status==='active')??props.study.route.at(-1))
const view=computed(()=>roadmap(props.study.route,selected.value?.id||'',width.value))
const parents=computed(()=>props.study.route.filter(n=>selected.value?.parents.includes(n.id)))
const children=computed(()=>props.study.route.filter(n=>n.parents.includes(selected.value?.id||'')))
const evaluations=computed(()=>props.study.retired?[]:props.study.evaluations.filter(e=>e.node===selected.value?.id))
const events=computed(()=>props.study.events.filter(event=>event.node===selected.value?.id))
let resize:ResizeObserver|undefined
function focus(){
 const el=pane.value,box=view.value.boxes.find(b=>b.node.id===selected.value?.id)
 if(!el||!box)return
 el.scrollTop=box.y-(el.clientHeight-box.h)/2
 el.scrollLeft=box.x-(el.clientWidth-box.w)/2
}
onMounted(()=>{
 resize=new ResizeObserver(([rect])=>{width.value=rect.contentRect.width;nextTick(focus)})
 if(pane.value)resize.observe(pane.value)
})
watch(()=>selected.value?.id,()=>nextTick(focus))
onBeforeUnmount(()=>resize?.disconnect())
</script>

<template>
 <section class="panel route-map">
  <header class="row box-head">
   <h3><ApartmentOutlined/>{{t('研究路线','Research roadmap','Plan de recherche')}}</h3>
   <span class="note">{{study.route.length}} {{t('个节点','nodes','nœuds')}}</span>
   <slot/>
   <div class="grow"/>
   <span class="note">{{t('标签记录 Agent 的计划进度。科研判定见 Evidence Hub。','Labels track the agent’s plan. See Evidence Hub for scientific findings.','Les étiquettes suivent le plan de l’agent. Les conclusions figurent dans Evidence Hub.')}}</span>
  </header>
  <div class="split" v-show="selected">
    <div class="graph" ref="pane" tabindex="0" :aria-label="t('研究路线图','Research graph','Graphe de recherche')">
      <div class="stage" :style="{width:view.width+'px',height:view.height+'px'}">
       <FlowLinks :links="view.links" :width="view.width" :height="view.height"/>
       <button v-for="{node,x,y,w,h} in view.boxes" :key="node.id" :aria-pressed="node.id===selected?.id" :class="{near:view.related.has(node.id)}" :title="node.title" :style="{left:x+'px',top:y+'px',width:w+'px',height:h+'px'}" @click="emit('pick',node.id)">
        <span class="row">
         <span class="code-id clip">{{node.id}}</span>
         <span class="grow"/>
         <span class="tag-state clip" :class="node.status">{{routeLabel(node.status)}}</span>
        </span>
        <b class="clip-two">{{node.title}}</b>
       </button>
      </div>
    </div>
    <aside v-if="selected" :key="selected.id">
      <div class="row">
       <code class="code-id">{{selected.id}}</code>
       <span class="tag-state" :class="selected.status">{{routeLabel(selected.status)}}</span>
      </div>
      <h2>{{selected.title}}</h2>
      <Article v-if="selected.note" :content="selected.note"/>
      <div v-if="parents.length||children.length" class="links">
        <template v-if="parents.length">
         <span class="note">{{t('前驱','Inputs','Origines')}}</span>
         <button v-for="node in parents" :key="node.id" @click="emit('pick',node.id)"><code>{{node.id}}</code> {{node.title}}</button>
        </template>
        <template v-if="children.length">
         <span class="note">{{t('后续研究','Follow-ups','Suites')}}</span>
         <button v-for="node in children" :key="node.id" @click="emit('pick',node.id)"><code>{{node.id}}</code> {{node.title}}</button>
        </template>
      </div>
      <div v-if="evaluations.length" class="links">
       <span class="note">{{t('评测证据','Evaluations','Évaluations')}}</span>
       <button v-for="item in evaluations" :key="item.id" @click="emit('result',item.id)">{{item.id}} · {{stage(item)}} · {{assessmentLabel(study,item)}} <ArrowRightOutlined/></button>
      </div>
      <Button v-if="events.length" @click="emit('activity',selected.id)"><HistoryOutlined/>{{t('相关操作','Related actions','Actions associées')}} · {{events.length}}</Button>
    </aside>
  </div>
  <Empty v-if="!selected" :description="t('Agent 尚未登记研究节点。','The agent has not registered a research node yet.','Aucun nœud de recherche enregistré.')"/>
 </section>
</template>
<style scoped>
.route-map{height:100%;min-height:392px;display:flex;flex-direction:column}
.route-map header{flex:none}
.split{display:grid;grid-template-columns:minmax(0,1fr) var(--rail,328px);grid-template-rows:minmax(0,1fr);flex:1;min-height:0}
.split>*{overflow:auto}
.graph{background-color:#f9fbff;background-image:radial-gradient(#dae1ec .9px,transparent 1px);background-size:18px 18px}
.stage{position:relative;margin:auto}
.stage button{position:absolute;border:1px solid #d3ddea;box-shadow:0 3px 8px #28436c0a;background:white;border-radius:10px;padding:12px 15px;display:flex;flex-direction:column;gap:7px}
.stage button.near{border-color:color-mix(in srgb,var(--accent) 42%,white)}
.stage button:hover,.stage button[aria-pressed=true]{box-shadow:0 0 0 3px var(--halo);border-color:var(--accent)}
.stage button[aria-pressed=true]{background:linear-gradient(115deg,var(--soft),white 90%)}
.stage button[aria-pressed=true] b{color:var(--tint)}
.stage button b{font-size:13px;line-height:1.55;text-align:left}
.stage .row{width:100%;flex-wrap:nowrap}
.stage .code-id{max-width:45%;color:var(--tint);background:var(--soft);border-radius:4px;padding:1px 6px}
.stage .tag-state{display:inline-block;font-size:11px}
aside{padding:var(--gutter);border-left:1px solid var(--line);color:var(--text)}
aside h2{font-size:19px;line-height:1.5;margin:12px 0 14px;overflow-wrap:anywhere}
.links{display:flex;flex-direction:column;margin-top:18px;padding-top:14px;border-top:1px solid var(--line);font-size:13px;gap:6px}
.links button{color:var(--accent);overflow-wrap:anywhere}
.links button:hover{text-decoration:underline;text-underline-offset:3px}
.links button+.note{margin-top:9px}
.links button code{margin-right:4px}
aside>.ant-btn{margin-top:22px}
</style>
