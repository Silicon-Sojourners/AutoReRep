<script setup lang="ts">
import {computed,ref,watch} from 'vue'
import {Alert,Button,Drawer,Slider,Spin} from 'ant-design-vue'
import {ArrowRightOutlined,BranchesOutlined,LeftOutlined,RightOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {errorText} from '../api'
import MathLabel from '../components/MathLabel.vue'
import InquiryStep from './InquiryStep.vue'
import {openQuestion,researchStep,type ResearchStep} from './researchTrail'

const props=defineProps<{run:string,record:ResearchStep,compact?:boolean}>()
const title=computed(()=>t('科研决策','Research decisions','Décisions de recherche'))
const note=computed(()=>props.record.insights.at(-1)?.question||props.record.comparisons.at(-1)?.question||openQuestion(props.record))
const open=ref(false),step=ref<number|null>(null),error=ref('')
const snapshot=ref<ResearchStep>()
const cursor=computed(()=>step.value??props.record.steps)
const view=computed(()=>step.value===null?props.record:snapshot.value?.step===step.value?snapshot.value:undefined)
function seek(value:number){
 step.value=value===props.record.steps?null:value
}
watch(()=>props.run,()=>{open.value=false;step.value=null})
watch([open,step,()=>props.run],async([visible,n,id],_,invalidate)=>{
 snapshot.value=undefined
 error.value=''
 if(!visible||n===null)return
 const controller=new AbortController()
 invalidate(()=>controller.abort())
 try{
  const row=await researchStep(id,n,controller.signal)
  if(!controller.signal.aborted)snapshot.value=row
 }catch(e){
  if(!controller.signal.aborted)error.value=errorText(e)
 }
})
</script>
<template>
 <button type="button" class="trail" :class="{compact}" :aria-label="title" @click="step=null;open=true">
  <BranchesOutlined class="mark"/>
  <b>{{title}}</b>
  <MathLabel class="clip" :text="note" :title="note"/>
  <span v-if="!compact" class="count">{{record.comparisons.length}} {{t('项对照','comparisons','comparaisons')}}</span>
  <ArrowRightOutlined/>
 </button>
 <Drawer v-model:open="open" :width="'clamp(550px,43vw,700px)'" :title="title">
  <div class="steps" v-if="record.steps">
   <Button type="text" size="small" :aria-label="t('上一步','Previous step','Étape précédente')" :disabled="!cursor" @click="seek(cursor-1)"><LeftOutlined/></Button>
   <Slider :min="0" :max="record.steps" :value="cursor" @change="v=>seek(Number(v))"/>
   <Button type="text" size="small" :aria-label="t('下一步','Next step','Étape suivante')" :disabled="cursor>=record.steps" @click="seek(cursor+1)"><RightOutlined/></Button>
   <span>{{step===null?t('步骤','Step','Étape'):t('回看','Replay','Relecture')}} {{cursor}} / {{record.steps}}</span>
   <Button size="small" :disabled="step===null" @click="step=null">{{t('最新','Latest','Dernière')}}</Button>
  </div>
  <Alert v-if="error" type="info" show-icon :message="error"/>
  <InquiryStep v-else-if="view" :key="view.step" :view="view"/>
  <Spin v-else/>
 </Drawer>
</template>
<style scoped>
.trail{display:grid;grid-template-columns:20px auto minmax(0,1fr) auto 16px;align-items:center;gap:10px;min-width:0;text-align:left;flex:none;padding:9px var(--gutter,16px);color:var(--text);font-size:13px;border-bottom:1px solid var(--line);line-height:1.6;outline-offset:-2px}
.trail:hover,.steps{background:var(--canvas)}
.trail b{font-size:14px;color:var(--ink)}
.trail .mark,.trail:hover b,.trail:hover .anticon{color:var(--tint)}
.trail .mark{font-size:17px}
.trail .clip{display:block;min-width:0;max-width:100%;max-height:1.65em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.trail .clip :deep(.katex){white-space:nowrap}
.trail .count,.trail.compact .clip,.trail>.anticon:last-child,.steps{color:var(--muted);font-size:12px}
.trail.compact{grid-template-columns:35px minmax(0,1fr) 14px;gap:1px 13px;padding-block:11px}
.compact .mark{grid-row:1/3;width:35px;height:35px;background:var(--soft);border-radius:9px;display:grid;place-items:center}
.compact .clip{grid-row:2;grid-column:2}
.compact>.anticon:last-child{grid-row:1/3;grid-column:3}
.steps{display:grid;align-items:center;grid-template-columns:auto minmax(0,1fr) auto auto auto;font-variant-numeric:tabular-nums;gap:10px;position:sticky;top:0;z-index:2;padding:6px 10px;margin-bottom:18px;border-radius:9px}
</style>
