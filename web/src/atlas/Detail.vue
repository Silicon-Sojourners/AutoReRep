<script setup lang="ts">
import { computed,ref,shallowRef,watch,defineAsyncComponent } from 'vue'
import {Drawer,Alert,Spin,Button,Tabs,TabPane,Tag,Empty,Tooltip} from 'ant-design-vue'
import {LinkOutlined,ArrowRightOutlined,ArrowLeftOutlined,FileTextOutlined,DownOutlined} from '@ant-design/icons-vue'
import { api,errorText,type Knowledge,type Entry,type Network } from '../api'
import { t,ui } from '../i18n'
import { transferable } from '../lab/model'
import { methodDisplay } from './inlineMath'
import MathLabel from '../components/MathLabel.vue'
import { names,kinds,types,facetNames,color,entryTitle,companionTag,matchReason } from './titles'
const Article=defineAsyncComponent(()=>import('../components/Article.vue'))
const props=defineProps<{id:string,catalog:Network,from:string,match?:Entry['match']}>()
const emit=defineEmits<{close:[],open:[id:string],back:[]}>()
const active=ref('article'),issue=ref('')
const showLinks=ref(false)
const record=shallowRef<Knowledge>()
const content=computed(()=>record.value?.kind==='method'?methodDisplay(record.value.content||''):record.value?.content)
const label=computed(()=>names(props.catalog))
const paperLinks=computed(()=>{
 const x=record.value?.metadata
 if(x?.collection!=='frontiers26')return []
 return [{label:'OpenReview',url:String(x.openreview||'')},{label:'arXiv',url:String(x.preprint||'')}]
    .filter(link=>/^https:\/\/(openreview\.net|arxiv\.org)\//.test(link.url))
})
const source=computed(()=>{
 const src=record.value?.metadata.source as {landing_url?:string,source_url?:string}|undefined
 const value=src?.landing_url || src?.source_url
 if(value&&/^https?:\/\//i.test(value)) return value
})
const origin=computed(()=>record.value?.relations.find(r=>r.type==='provenance'))
const links=computed(()=>record.value?.relations.filter(r=>r.kind==='method')??[])
const facets=computed(()=>Object.entries(facetNames()).filter(([key])=>record.value?.facets?.[key]))
function locationToLab(){location.hash='new/open'}
let request=0
async function load(){
 const stamp=++request
 active.value='article'
 issue.value=''
 record.value=undefined
 try{
   const data=await api.entry(props.id,Boolean(props.from))
   if(stamp===request){
    record.value={...props.catalog.nodes.find(n=>n.id===props.id),...data}
    showLinks.value=links.value.length<=3
   }
 }catch(err){if(stamp===request)issue.value=errorText(err)}
}
watch([()=>props.id,()=>props.catalog,()=>props.from],load,{immediate:true})
</script>
<template>
 <Drawer open :title="record?types()[record.kind]+' · '+record.id:id" width="min(880px,76vw)" @close="emit('close')">
  <template #extra>
   <Button v-if="from" type="link" @click="emit('back')"><ArrowLeftOutlined/> {{t('返回研究','Back to study','Retour à l’étude')}}</Button>
   <Button v-if="record&&!record.historical&&transferable(record)" class="use-unit" @click="locationToLab()">
    {{t('讨论新的研究目标','Discuss a new objective','Définir un nouvel objectif')}}<ArrowRightOutlined/>
   </Button>
  </template>
  <Alert v-if="issue" type="error" :message="issue"/>
  <div v-else-if="!record" class="busy"><Spin/></div>
  <article v-else class="kb-detail" :key="id">
   <Alert v-if="record.historical" type="info" show-icon :message="t('历史引用 · Frontiers 2026 扩展包未启用，仅供查阅。','Historical reference · Frontiers 2026 is inactive. Read only.','Référence historique · Frontiers 2026 désactivé. Lecture seule.')"/>
   <h2><MathLabel :text="entryTitle(record)"/></h2>
   <p v-if="ui.primary==='zh'&&record.title_en&&record.title_en!==record.title" class="original-title"><MathLabel :text="record.title_en"/></p>
   <div class="at-detail-meta">
    <Tag v-if="record.venue" color="blue">{{record.venue}} 2026</Tag>
    <span>{{record.group}} · {{label(record.group,true)}}</span>
    <span v-if="record.evidence_role">{{label(record.evidence_role)}}</span>
    <span v-if="ui.primary==='zh'&&record.subtopic">{{record.subtopic}}</span>
    <Tag v-if="record.executable||record.companion" color="blue">{{companionTag(record)}}</Tag>
    <a v-if="source" :href="source" target="_blank" rel="noopener noreferrer"><LinkOutlined/> {{t('原文来源','Original source','Source originale')}}</a>
    <a v-for="p in paperLinks" :key="p.url" :href="p.url" target="_blank" rel="noopener noreferrer"><LinkOutlined/> {{p.label}}</a>
   </div>
   <div v-if="record.venue" class="unit-disclosure">{{t('按会议摘要和公开稿整理 · 已由模型复审，待人工审阅。实验设计和预测为迁移建议。','Model-reviewed draft. Proposed tests and predictions are adaptations.','Fiche relue par IA. Tests et prédictions proposés à titre exploratoire.')}}</div>
   <div v-if="match?.reason" class="at-match">{{t('匹配依据','Matched on','Concordance')}}　{{matchReason(match)}}</div>
   <p v-if="record.kind==='unit'&&!transferable(record)" class="small-note">{{t('此单元缺少明确的方法出处，暂不能直接指定。','No method provenance. This unit cannot be pinned.','Méthode sans source. Cette unité ne peut pas être sélectionnée.')}}</p>
   <Tabs v-model:activeKey="active">
    <TabPane key="article" :tab="facets.length?types().unit:t('条目内容','Content','Contenu')">
     <template v-if="facets.length">
      <div class="at-origin">
       <button class="text-link" v-if="origin" @click="emit('open',origin.id)"><FileTextOutlined/> {{origin.id}}</button>
       <ArrowRightOutlined v-if="origin"/><b>{{record.id}}</b>
       <ArrowRightOutlined v-if="links.length"/>
       <button v-if="links.length" class="text-link at-links-toggle" :aria-expanded="showLinks" @click="showLinks=!showLinks">
        {{t('关联方法','Linked methods','Méthodes liées')}} · {{links.length}} <DownOutlined/>
       </button>
       <div v-show="links.length&&showLinks" class="at-linked">
        <Tooltip v-for="r in links" :key="r.id+r.type" :title="r.evidence||label(r.id)">
         <button @click="emit('open',r.id)" :class="{contrast:r.type==='contrasts'||r.type==='inspires'}"><small>{{kinds()[r.type]||r.type}}</small><MathLabel :text="label(r.id)"/></button>
        </Tooltip>
       </div>
      </div>
      <p class="at-excerpt">{{t('以下摘自研究单元，完整上下文见正文。','These excerpts come from the unit. See the text for context.','Extraits de l’unité. Consultez le texte pour le contexte complet.')}}</p>
      <section class="at-facets" v-for="[key,title] of facets" :key="key">
       <h3>{{title}}</h3><Article :content="record.facets![key]" excerpt/>
      </section>
     </template>
     <Article v-else :content="content"/>
    </TabPane>
    <TabPane key="links" :tab="t('关联条目','Related items','Liens')+' · '+record.relations.length">
      <button v-for="(r,i) in record.relations" :key="i" class="entry-row" :style="{'--tone':color(r.group)}" @click="emit('open',r.id)">
       <div><i/>{{ types()[r.kind] }} · {{ r.id }}<span>{{kinds()[r.type]||r.type}}</span><ArrowRightOutlined/></div>
       <b><MathLabel :text="label(r.id)"/></b><p v-if="r.evidence"><MathLabel :text="r.evidence"/></p>
      </button>
      <Empty v-if="!record.relations.length" :description="t('无关联条目','No related items','Aucun lien')"/>
    </TabPane>
    <TabPane v-if="facets.length" key="full" :tab="t('正文','Text','Texte')"><Article :content="record.content"/></TabPane>
    <TabPane key="metadata" :tab="t('元数据','Metadata','Métadonnées')"><pre>{{JSON.stringify(record.metadata,null,2)}}</pre></TabPane>
   </Tabs>
  </article>
 </Drawer>
</template>
<style scoped>
.use-unit{color:var(--accent)}
.original-title{color:var(--muted);font-size:14px;margin:7px 0;line-height:1.5}
.unit-disclosure{font-size:13px;color:var(--tint);line-height:1.6;background:var(--soft);border-radius:7px;padding:10px 14px;margin:12px 0}
</style>
