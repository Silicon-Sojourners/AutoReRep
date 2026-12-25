<script setup lang="ts">
import {InputNumber,Switch} from 'ant-design-vue'
import {t} from '../i18n'
defineProps<{allowGpu:boolean}>()
const rounds=defineModel<number>('rounds',{required:true})
const minutes=defineModel<number|null>('minutes',{required:true})
const gpu=defineModel<boolean>('gpu',{required:true})
</script>
<template>
 <div class="budget">
  <label>{{t('探索轮数上限','Round limit','Tours maximum')}}
   <InputNumber :min="1" :max="32" :precision="0" v-model:value="rounds"/>
  </label>
  <label>{{t('探索时限','Exploration time','Durée maximale')}}
   <InputNumber :value="minutes??undefined" @change="v=>minutes=typeof v==='number'?v:null" :min="1" :max="1440" :precision="0" addon-after="min" :placeholder="t('不限','No limit','Illimitée')"/>
  </label>
  <label v-if="allowGpu">GPU
   <Switch v-model:checked="gpu" aria-label="GPU"/>
  </label>
 </div>
</template>
<style scoped>
.budget{display:grid;grid-template-columns:1fr 1.25fr auto;gap:20px;align-items:start;margin-bottom:16px}
.budget label{display:grid;gap:6px;min-width:0;font-size:13px;color:var(--text)}
.budget :deep(.ant-input-number){width:100%}
.budget .ant-switch{margin-top:7px}
</style>
