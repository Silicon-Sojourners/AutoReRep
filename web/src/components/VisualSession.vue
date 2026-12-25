<script setup lang="ts">
import { ref,shallowRef,watch } from 'vue'
import {Alert,Spin, Button} from 'ant-design-vue'
import {t} from '../i18n'
import {api,errorText,type Run} from '../api'
import {experiments,type VisualData,type VisualBrief} from '../visual/model'
import VisualLab from '../visual/VisualLab.vue'

const props = defineProps<{id:string, initial?:VisualData,run?:Run, online:boolean}>()
const trials=experiments(props.run)
const selected=ref((trials.find(e=>e.id===props.run?.selection?.evidence)??trials.at(-1))?.id||'')
const data=shallowRef(props.initial)
const brief=ref<VisualBrief|null>()
const busy=ref(false),guiding=ref(false),error=ref(''),guideError=ref('')
let revision=0
async function load(id:string){
 const stamp=++revision
 busy.value=true
 error.value=guideError.value=''
 try{
   const res=await api.visual(props.id,id)
   if(stamp===revision){
     selected.value=id
     data.value=res.data
     brief.value=res.brief
   }
 }catch(e){if(stamp===revision)error.value=errorText(e)}
 finally{if(stamp===revision)busy.value=false}
}
async function guide(question:string){
 if(busy.value||guiding.value)return
 const stamp=revision
 guiding.value=true
 guideError.value=''
 try{
  const res=await api.guide(props.id,selected.value,question)
  if(stamp===revision)brief.value=res
 }catch(e){guideError.value=errorText(e)}
 finally{guiding.value=false}
}
watch(()=>props.run?.card,card=>{if(card&&!data.value&&!busy.value)load(selected.value)})
watch(()=>props.id,()=>{if(!props.initial&&props.run?.card)load(selected.value)},{immediate:true})
</script>
<template>
 <Alert v-if="!initial&&!run?.card" type="info" :message="t('初始化完成后即可查看各层表征与预测分布。','Layer representations and prediction distributions appear after initialization.','Les représentations et les prédictions apparaissent après l’initialisation.')" show-icon/>
 <Alert v-if="error" type="warning" :message="error" show-icon><template #action><Button size="small" @click="load(selected)">{{t('重新加载','Reload','Recharger')}}</Button></template></Alert>
 <VisualLab v-if="data" :data="data" :busy="busy" :brief="brief" :run="run" :selected="selected" :guiding="guiding"
  :guide-error="guideError" :allow-guide="online" @select="load" @guide="guide"/>
 <div class="busy" v-else-if="busy"><Spin :tip="t('读取诊断样本与模型表征…','Loading diagnostic samples and representations…','Chargement des exemples et représentations…')"><div style="width:320px;height:100px"/></Spin></div>
</template>
