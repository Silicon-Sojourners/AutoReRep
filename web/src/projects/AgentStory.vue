<script setup lang="ts">
import {onBeforeUnmount,onMounted,ref} from 'vue'
import {Modal,Textarea,Spin} from 'ant-design-vue'
import {EditOutlined,ReadOutlined,RobotOutlined,SyncOutlined,FileSearchOutlined} from '@ant-design/icons-vue'
import MathLabel from '../components/MathLabel.vue'
import StoryText from './StoryText.vue'
import StoryReview from './StoryReview.vue'
import {modelName} from '../lab/research'
import {t,ui} from '../i18n'
import {publication,type Story} from './researchStory'

const props=defineProps<{id:string}>()
const emit=defineEmits<{visit:[section:string,key:string],report:[story?:Story]}>()
const story=ref<Story>(),busy=ref(false),failed=ref(false),editing=ref(false),focus=ref('')
const reviewing=ref(false)
const session=new AbortController()
let timer:number|undefined
onMounted(()=>void load())
onBeforeUnmount(()=>{session.abort();window.clearTimeout(timer)})
async function load(action?:'publish'|'rewrite'|'recheck'){
 busy.value=true
 editing.value=false
 failed.value=false
 try{
   const response=await publication(props.id,session.signal,action,action==='rewrite'?focus.value.trim():'')
   if(session.signal.aborted)return
   if(response.story)story.value=response.story
   if(response.status==='writing'){
     timer=window.setTimeout(()=>void load(),2500)
     return
   }
   failed.value=response.status==='unavailable'
   if(response.status==='ready')focus.value=''
 }catch{failed.value=true}
 busy.value=false
}
</script>
<template>
 <article class="story" :aria-busy="busy">
  <header>
   <div class="titles">
    <h2 v-if="story"><MathLabel :text="story.title[ui.primary]"/></h2>
    <h2 v-else>{{t('研究发现','Research findings','Résultats de recherche')}}</h2>
    <MathLabel v-if="story&&ui.secondary" class="secondary" :text="story.title[ui.secondary]"/>
   </div>
   <div class="actions" :class="{reviewed:story?.review}">
    <span v-if="story" class="byline" :title="modelName(story.model)+' · '+story.usage.tokens+' tokens · Evidence Hub'">
     <RobotOutlined/> {{modelName(story.model).replace(/^deepseek-flash$/,'DeepSeek Flash')}}<span>· Evidence Hub</span>
    </span>
    <button v-if="story?.review" class="text-link" type="button" @click="reviewing=true"><FileSearchOutlined/>{{t('核对记录','Fact check','Vérification')}}</button>
    <button :class="story?.review?'rewrite-button':'text-link'" type="button" @click="emit('report',story)"><ReadOutlined/>{{t('阅读报告','Read report','Lire le rapport')}}</button>
    <button v-if="story" class="rewrite-button" type="button" :disabled="busy" @click="editing=true" :title="modelName(story.model)+' · '+t('根据 Evidence Hub 重新撰写','Rewrite using Evidence Hub','Réécrire à partir d’Evidence Hub')">
     <SyncOutlined :spin="busy"/>{{busy?t('撰写中','Writing','Rédaction'):t('重新撰写','Rewrite','Réécrire')}}
    </button>
   </div>
  </header>
  <p v-if="story&&failed" role="status">{{t('未能更新，保留原稿','Update failed. Previous brief retained.','Mise à jour impossible. Texte précédent conservé.')}}</p>
  <StoryText v-if="story" :story="story" @cite="emit('visit','hub',$event)"/>
  <div v-else class="waiting">
   <Spin v-if="busy" size="small"/>
   <p v-if="busy">{{t('正在从 Evidence Hub 核对观测、假设和实验记录…','Checking observations, hypotheses and experiments in Evidence Hub…','Vérification des observations, hypothèses et expériences dans Evidence Hub…')}}</p>
   <template v-else>
    <p>{{failed?t('暂时无法生成带证据引用的摘要。请检查模型连接，也可以先阅读原始报告。','The cited brief is unavailable. Check the model connection or read the original report.','Synthèse indisponible. Vérifiez la connexion ou consultez le rapport initial.'):t('此项目还没有科研叙述。可让 Agent 从已有证据撰写，不会重跑实验。','Ask the agent to write from existing evidence. No experiment will be rerun.','L’agent peut rédiger la synthèse à partir des preuves existantes sans relancer les expériences.')}}</p>
    <button type="button" class="text-link" @click="load('publish')"><EditOutlined/>{{t('撰写执行摘要','Write summary','Rédiger la synthèse')}}</button>
   </template>
  </div>
 </article>
 <StoryReview v-if="story?.review&&reviewing" :report="story.review" :model="story.model" :busy="busy" :failed="failed" :at="story.at" @recheck="load('recheck')" @close="reviewing=false" @cite="ref=>{reviewing=false;emit('visit','hub',ref)}"/>
 <Modal v-model:open="editing" :title="t('重新撰写执行摘要','Rewrite the research brief','Réécrire la synthèse')" :ok-text="t('开始撰写','Write','Rédiger')" :cancel-text="t('取消','Cancel','Annuler')" @ok="load('rewrite')">
  <p class="rewrite">{{t('指定希望深入解释的现象或对照，也可以留空。将调用当前配置的模型核对已有证据并更新各语言版本，原始报告和实验记录保持不变。','Optionally name a finding or comparison. The configured model will check the existing evidence and rewrite all languages. Original reports and measurements stay intact.','Précisez éventuellement une observation ou une comparaison. Le modèle vérifiera les preuves et rédigera toutes les traductions sans modifier le rapport initial ni les mesures.')}}</p>
  <Textarea v-model:value="focus" :rows="3" :maxlength="800" :placeholder="t('例如，哪一条反例最能区分两个假设？','Which counterexample best separates the hypotheses?','Quel contre-exemple distingue le mieux les hypothèses ?')"/>
 </Modal>
</template>
<style scoped>
.story{padding:clamp(16px,2.2vh,24px) var(--gutter) 0;min-height:100%;display:flex;flex-direction:column;container-type:inline-size}
.story header,.story button,.actions,.byline{display:flex;align-items:center;gap:7px}
.story header{align-items:baseline;gap:17px;justify-content:space-between;margin-bottom:clamp(14px,2vh,24px)}
.actions{gap:16px;flex:none;flex-wrap:wrap;justify-content:flex-end;max-width:52%}
.byline{font-size:12px;color:var(--muted)}
.byline .anticon{font-size:15px}
@container (width<1040px){.byline span:not(.anticon){display:none}.story:has([lang=en], [lang=fr]) .byline{display:none}}
@container (width<650px){.byline{display:none}}
@container (width<935px){.reviewed .byline{display:none}.reviewed{gap:12px;max-width:58%}}
h2{display:block;font-size:clamp(17px,2.32cqi,22px);line-height:1.5;color:var(--ink);font-weight:650;text-wrap:pretty}
.titles{min-width:0;overflow-wrap:anywhere}
.secondary{display:block;margin-top:6px;font-size:14px;color:var(--muted)}
.story button{font-size:13px;line-height:1.55;flex:none}
.story .story-text{font-size:clamp(14px,1.83cqi,16px);padding-bottom:16px;flex:1;align-content:space-evenly}
.rewrite-button{color:var(--muted)}
.rewrite-button:hover{color:var(--accent)}
.rewrite-button:disabled{cursor:wait}
[role=status]{font-size:13px;margin-bottom:10px;color:var(--muted)}
.waiting{display:grid;gap:14px;justify-items:start;align-content:center;padding:18px 0 25px;font-size:14px;color:var(--muted)}
.rewrite{margin:10px 0 15px;line-height:1.8;color:var(--text)}
@media(max-height:820px){
 .story{padding-top:12px}
 .story header{margin-bottom:11px}
 .story .story-text{padding-bottom:13px}
}
</style>
