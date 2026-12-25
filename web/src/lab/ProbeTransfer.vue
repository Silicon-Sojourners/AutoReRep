<script setup lang="ts">
import {computed} from 'vue'
import {BranchesOutlined,NodeIndexOutlined} from '@ant-design/icons-vue'
import {transferOf,type InquiryStep} from './inquiry'
import type {Plan} from './model'
const props=defineProps<{inquiry:InquiryStep,plan:Plan}>()
const note=computed(()=>transferOf(props.inquiry,props.plan))
</script>
<template>
 <div class="transfer" :class="{carried:plan.from_probe,custom:inquiry.no_probe}">
  <BranchesOutlined/>
  <div>{{note.statement}}
   <small v-if="note.sites"><NodeIndexOutlined/> {{note.sites}}</small>
  </div>
 </div>
</template>
<style scoped>
.transfer{display:flex;gap:8px;background:#fff8eb;color:#855710;border-radius:7px;padding:9px 12px;font-size:13px;line-height:1.65;overflow-wrap:anywhere;margin:12px 0}
.custom{background:var(--canvas);color:var(--text)}
.carried{background:var(--soft);color:var(--tint)}
.transfer>.anticon{margin-top:3px;font-size:16px}
.transfer small{display:block;font-size:12px}
</style>
