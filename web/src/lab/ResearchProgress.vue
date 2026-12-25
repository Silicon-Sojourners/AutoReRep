<script setup lang="ts">
import {computed,ref} from 'vue'
import {Alert,Button,Drawer,Textarea} from 'ant-design-vue'
import {ArrowLeftOutlined,ArrowRightOutlined,BranchesOutlined,ExperimentOutlined,ForkOutlined,RightOutlined} from '@ant-design/icons-vue'
import {api,errorText,type Run} from '../api'
import {t} from '../i18n'
import {inRange} from '../intake/client'
import ResearchModes from './ResearchModes.vue'
import RunBudget from './RunBudget.vue'
import EvidencePair from './EvidencePair.vue'
import type {ResearchMode} from './research'
import Article from '../components/Article.vue'
const props=defineProps<{run:Run}>()
const emit=defineEmits<{created:[run:Run],visit:[view:string,id:string]}>()
const research=computed(()=>props.run.research)
const children=computed(()=>research.value?.children||[])
const history=computed(()=>research.value?.history||[])
const canContinue=computed(()=>research.value?.can_continue&&['completed','paused','failed'].includes(props.run.status))
const gpu=ref(false),minutes=ref<number|null>(null)
const title=computed(()=>props.run.status==='paused'?t('从此处开分支','Branch here','Créer une branche'):t('继续研究','Continue study','Poursuivre'))
const mode=ref<ResearchMode>(props.run.research_mode||'autonomous'),rounds=ref(6)
const panel=ref<'branch'|'progress'>()
const issue=ref(''),question=ref(''),pending=ref(false)
function openBranch(){
 issue.value=''
 question.value=research.value?.next_question||''
 panel.value='branch'
}
async function start(){
 if(pending.value||!question.value.trim()||!inRange(rounds.value,1,32)||!canContinue.value)return
 pending.value=true
 issue.value=''
 try{
  const run=await api.branch(props.run.id,question.value,{rounds:rounds.value,research_mode:mode.value,gpu:gpu.value,max_minutes:minutes.value})
  panel.value=undefined
  emit('created',run)
 }catch(e){issue.value=errorText(e)}
 finally{pending.value=false}
}
function jump(trial:string){
 panel.value=undefined
 emit('visit','evidence',trial)
}
</script>
<template>
 <div v-if="research" class="research-actions">
  <Button v-if="history.length||research.parent_id||children.length" @click="panel='progress'">
   <BranchesOutlined/>{{t('研究脉络','Research tree','Filiation')}}<template v-if="children.length"> · {{children.length}}</template>
  </Button>
  <Button v-if="canContinue" type="primary" @click="openBranch"><ForkOutlined/>{{title}}</Button>
 </div>
 <Drawer :open="!!panel" :title="panel==='branch'?title:t('研究脉络','Research tree','Filiation')" :width="560"
  :closable="!pending" :mask-closable="!pending" :keyboard="!pending" @close="panel=undefined">
  <article v-if="research" class="lineage">
   <a v-if="research.parent_id" :href="'#run/'+encodeURIComponent(research.parent_id)+'/hub'">
    <ArrowLeftOutlined/> {{t('上游研究','Parent study','Étude parente')}} · {{research.parent_id.slice(0,8)}}
   </a>
   <h2>{{run.title}}</h2>
   <EvidencePair :effect="research.effect" :mechanism="research.mechanism"/>
   <template v-if="panel==='branch'">
    <div :inert="pending||undefined">
     <label class="next">{{t('下一步想弄清什么？','What would you like to investigate next?','Quelle question étudier ensuite ?')}}
      <Textarea v-model:value="question" :maxlength="2000" :auto-size="{minRows:4,maxRows:10}" :placeholder="t('写下新的研究目标或要验证的问题…','Enter a follow-up question…','Précisez la question suivante…')"/>
     </label>
     <Button type="link" size="small" v-if="research.next_question&&research.next_question!==question" @click="question=research.next_question">{{t('恢复 Agent 建议','Restore suggestion','Rétablir la suggestion')}}</Button>
     <ResearchModes v-model="mode"/>
     <RunBudget v-model:rounds="rounds" v-model:gpu="gpu" v-model:minutes="minutes" :allow-gpu="run.lab?.kind==='taskbench'||run.lab?.kind==='pretrained'"/>
    </div>
    <p>{{t('保留当前全部结果，新分支只做探索。已有留出结果仅作历史线索。','All previous results are preserved. This branch is exploratory only. Earlier holdout results are context.','Les résultats existants restent intacts. Cette branche reste exploratoire. Les résultats antérieurs servent de contexte.')}}</p>
    <Alert v-if="issue" type="error" show-icon :message="issue"/>
   </template>
   <template v-else>
    <section v-if="history.length">
     <h3><ExperimentOutlined/>{{t('判断如何变化','Evidence over time','Évolution des conclusions')}}</h3>
     <ol>
      <li v-for="(step,i) in history" :key="i">
       <button class="trial" @click="jump(step.trial)"><b>{{step.trial}}</b><EvidencePair :effect="step.effect" :mechanism="step.mechanism"/><RightOutlined/></button>
       <Article :content="step.reason"/>
       <details v-if="step.question"><summary>{{t('后续问题','Follow-up','Question suivante')}}</summary><Article :content="step.question"/></details>
      </li>
     </ol>
    </section>
    <section v-if="children.length">
     <h3><BranchesOutlined/>{{t('后续研究','Branches','Branches')}} · {{children.length}}</h3>
     <a class="branch" v-for="item in children" :key="item.id" :href="'#run/'+encodeURIComponent(item.id)+'/hub'">
      <ForkOutlined/>{{item.question}}<ArrowRightOutlined/>
     </a>
    </section>
   </template>
  </article>
  <template #footer>
   <div class="draw-actions">
    <Button @click="panel=undefined" :disabled="pending">{{t('关闭','Close','Fermer')}}</Button>
    <Button v-if="panel==='branch'" type="primary" :disabled="!canContinue||!question.trim()||!inRange(rounds,1,32)" :loading="pending" @click="start">
     {{t('创建并启动分支','Start new branch','Lancer la branche')}}<ArrowRightOutlined/>
    </Button>
    <Button v-else-if="canContinue" type="primary" @click="openBranch"><ForkOutlined/>{{title}}</Button>
   </div>
  </template>
 </Drawer>
</template>
<style scoped>
.research-actions,.draw-actions,.limit,.trial,.lineage a,h3{display:flex;align-items:center;gap:10px}
.research-actions:empty{display:none}
.research-actions,.draw-actions{flex-wrap:wrap}
.draw-actions{justify-content:flex-end;padding:5px 0}
.lineage{overflow-wrap:anywhere}
.lineage h2{font-size:19px;margin:8px 0 12px;line-height:1.55}
.lineage h3{font-size:15px;margin-bottom:18px}
.lineage a,.trial b,.lineage h3 .anticon,.lineage summary{color:var(--accent)}
.lineage p,.lineage .kb-article{font-size:13px;line-height:1.75;margin-top:10px;color:var(--text)}
.lineage p{margin:20px 0;color:var(--muted)}
.lineage>.pair{margin-bottom:26px}
.lineage section+section{border-top:1px solid var(--line);padding-top:20px}
.next{display:block;font-weight:600}
.next textarea{line-height:1.7;font-weight:400;margin-top:10px}
.lineage .modes{margin-top:22px}
.limit{justify-content:space-between}
ol{padding:0 0 0 8px;margin:0;list-style:none}
li{position:relative;padding:0 0 22px 20px}
li:not(:last-child){border-left:3px solid var(--halo)}
li:before{content:'';position:absolute;top:6px;left:-7px;width:11px;height:11px;background:white;border:3px solid var(--accent);border-radius:50%}
li:last-child{padding-left:23px}
li:last-child:before{left:-4px}
.trial,.branch{width:100%;text-align:left}
.trial>.anticon,.branch .anticon:last-child{margin-left:auto}
.trial:hover,.branch:hover{color:var(--accent)}
.branch{border-radius:9px;padding:12px 16px;margin-bottom:9px;background:var(--canvas)}
details{margin-top:10px;font-size:13px}
summary{cursor:pointer}
</style>
