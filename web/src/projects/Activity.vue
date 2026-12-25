<script setup lang="ts">
import MathLabel from '../components/MathLabel.vue'
import {computed,ref,watch} from 'vue'
import {Button,Empty,Input,Pagination,Select} from 'ant-design-vue'
import {ArrowRightOutlined,HistoryOutlined,SearchOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {timestamp} from '../format'
import Article from '../components/Article.vue'
import {activity,activityKind,sections,toolMeta} from './actions'
import type {Study} from './model'

const props=defineProps<{study:Study,node?:string,limit?:number}>()
const emit=defineEmits<{pick:[id:string],all:[]}>()
const page=ref(1),query=ref(''),tool=ref<string>(),filter=ref(props.node)
const options=computed(()=>[...new Set(props.study.events.map(activityKind).filter(Boolean))].map(value=>({value,label:toolMeta(value)[1]})))
const nodes=computed(()=>{
 const ids=new Set([...props.study.route.map(r=>r.id),...props.study.events.map(e=>e.node).filter(Boolean)])
 return [...ids].map(value=>({value,label:[value,props.study.route.find(r=>r.id===value)?.title].filter(Boolean).join(' · ')}))
})
const list=computed(()=>activity(props.study.events,props.limit?props.node:filter.value,tool.value,query.value))
const count=computed(()=>props.limit||12)
const selected=computed(()=>list.value.slice((page.value-1)*count.value,page.value*count.value).map(e=>({...e,body:sections(e)})))
watch([filter,query,tool],()=>{page.value=1})
watch(()=>props.node,next=>{filter.value=next})
</script>
<template>
 <section class="panel log" :class="{short:limit}">
  <header class="row box-head">
   <h3><HistoryOutlined/>{{limit?t('最近操作','Recent activity','Activité récente'):t('运行轨迹','Activity','Activité')}}</h3>
   <span class="note">{{list.length}}</span>
   <div class="grow"/>
   <button v-if="limit" class="text-link" @click="emit('all')">{{t('全部记录','All activity','Tout voir')}} <ArrowRightOutlined/></button>
   <template v-else>
     <Select v-if="nodes.length" v-model:value="filter" :options="nodes" allow-clear :placeholder="t('全部节点','All nodes','Tous les nœuds')" :aria-label="t('筛选节点','Filter nodes','Filtrer les nœuds')"/>
     <Select v-model:value="tool" :options="options" allow-clear :placeholder="t('全部工具','All tools','Tous les outils')" :aria-label="t('筛选工具','Filter tools','Filtrer les outils')"/>
     <Input v-model:value="query" allow-clear :placeholder="t('搜索记录与输出','Search activity','Rechercher dans le journal')" :aria-label="t('搜索记录与输出','Search activity','Rechercher dans le journal')"><template #prefix><SearchOutlined/></template></Input>
   </template>
  </header>
  <div :key="page+'-'+(filter||'')+'-'+(tool||'')" class="trace-feed">
   <details v-for="event in selected" :key="event.index">
    <summary>
      <span class="trace-icon"><component :is="toolMeta(event.kind)[0]"/></span>
      <span>
       <span class="row trace-title">
        <b>{{toolMeta(event.kind)[1]}}</b>
        <span>{{event.role}}</span>
        <code v-if="event.node" class="code-id">{{event.node}}</code>
        <span class="grow"/>
        <time :datetime="event.at">{{timestamp(event.at)}}</time>
       </span>
       <span v-if="event.kind!==event.tool" class="rehearsal">{{t('仅使用拟合集，不计入正式批次。','Fit data only. No formal panel used.','Jeu d’ajustement uniquement. Aucun lot formel utilisé.')}}</span>
       <MathLabel v-else-if="event.summary" class="clip-two" :text="event.summary"/>
       <span v-else class="clip-two">{{event.tool}}</span>
      </span>
      <ArrowRightOutlined class="open-chevron"/>
    </summary>
    <div class="output">
     <Article v-if="event.summary&&event.kind===event.tool" :content="event.summary"/>
     <template v-if="event.body.input">
       <Article v-if="event.body.markdown" :content="event.body.input"/>
       <pre v-else class="input-text">{{event.body.input}}</pre>
     </template>
     <template v-if="event.body.output">
       <Article v-if="event.body.markdown" :content="event.body.output"/>
       <pre v-else>{{event.body.output}}</pre>
     </template>
     <details v-if="event.body.metadata" class="metadata">
       <summary>{{t('命令执行环境与遥测','Execution and telemetry','Exécution et télémétrie')}}</summary>
       <pre>{{event.body.metadata}}</pre>
     </details>
     <div class="row">
      <code class="code-id">{{event.tool}}</code>
      <div class="grow"/>
      <Button v-if="event.node&&study.route.some(n=>n.id===event.node)" size="small" type="link" @click="emit('pick',event.node)">{{t('查看关联节点','Open node','Voir le nœud')}} <ArrowRightOutlined/></Button>
     </div>
    </div>
   </details>
  </div>
  <Empty v-if="!selected.length" :description="query||tool||filter?t('没有匹配的操作','No matching actions','Aucune opération correspondante'):t('工具调用与命令输出会显示在这里。','Tool calls and output will appear here.','Les appels et sorties apparaîtront ici.')"/>
  <Pagination v-if="!limit&&list.length>count" v-model:current="page" :total="list.length" :page-size="count" size="small" :show-size-changer="false"/>
 </section>
</template>
<style scoped>
.log:not(.short){height:100%;display:flex;flex-direction:column;min-height:340px}
.log:not(.short) .trace-feed{overflow:auto;scrollbar-gutter:stable;min-height:0;flex:1}
.log:not(.short) .ant-pagination{border-top:1px solid var(--line);padding-block:11px;flex:none}
.log .box-head{flex:none}
.log:not(.short) .ant-empty{position:absolute;align-self:center;top:33%}
.log:not(.short){position:relative}
.trace-feed summary .clip-two{line-height:1.65}
.trace-feed details summary:focus-visible{outline-offset:-3px}
.trace-title>span:not(.grow){font-size:12px;border-radius:5px;background:var(--canvas);padding:1px 7px}
.trace-icon .anticon{color:var(--tint)}
.log .box-head .ant-select{min-width:0;width:175px}
.log .box-head .ant-input-affix-wrapper{max-width:225px}
.log .box-head .ant-select:first-of-type{width:222px}
.log .ant-pagination{display:flex;justify-content:flex-end;padding:15px var(--gutter)}
.trace-feed{padding:0 var(--gutter)}
.trace-feed details{padding:0;margin:0;border-color:#ebeff6}
.trace-feed details:first-child{border:0}
.trace-feed details summary{display:grid;grid-template-columns:34px minmax(0,1fr) 13px;align-items:start;gap:15px;padding:13px 0;list-style:none;color:var(--text);cursor:pointer}
.trace-feed>details{position:relative}
.trace-feed>details:not(:last-child):before{content:'';position:absolute;top:50px;bottom:-10px;left:16px;width:2px;background:var(--line);pointer-events:none}
.trace-title time{font-variant-numeric:tabular-nums;white-space:nowrap}
.trace-title .code-id{font-weight:600;color:var(--tint)}
.trace-feed>details[open]{background:linear-gradient(90deg,var(--canvas) 0,transparent 95%);border-radius:9px}
.trace-feed>details[open]>summary{padding-bottom:6px}
.trace-feed>details[open] .output{max-width:1080px}
.trace-feed summary:focus-visible{outline-offset:-2px}
.trace-feed>details>summary .clip-two{color:var(--muted);font-size:13px;line-height:1.65}
.trace-title{margin:1px 0 6px;font-size:12px;color:var(--muted);overflow-wrap:anywhere}
.trace-title b{font-size:14px}
.rehearsal{color:var(--tint);font-size:13px}
.trace-icon{display:grid;place-items:center;font-size:17px;background:var(--canvas);width:34px;height:34px;color:var(--tint);border-radius:9px;border:1px solid var(--line)}
.trace-feed details summary:hover b,.trace-feed details[open] summary b{color:var(--accent)}
.trace-feed details summary:hover .trace-icon,.trace-feed details[open] .trace-icon{color:var(--accent);background:var(--soft)}
.open-chevron{margin-top:4px;color:var(--muted)}
details[open] .open-chevron{transform:rotate(90deg)}
details[open] .clip-two{display:none}
.output{padding:0 16px 13px 49px;font-size:13px;color:var(--text)}
.output pre{max-height:390px;overflow:auto}
.output pre.input-text{background:#1e3150;color:#e6efff}
.output article+article{margin-top:12px}
.output .metadata summary{display:list-item;list-style:revert;color:var(--accent);padding:10px 0 0}
.output>.row{margin-top:10px}
.short .trace-feed summary{padding:13px 0;gap:10px}
.short .trace-feed .trace-title{margin-bottom:3px}
.short .trace-feed .clip-two{-webkit-line-clamp:1}
</style>
