<script setup lang="ts">
import {FundOutlined,ExperimentOutlined} from '@ant-design/icons-vue'
import {type Finding,evidenceLabel} from './research'
import {t} from '../i18n'
defineProps<{effect?:Finding,mechanism?:Finding}>()
</script>
<template>
 <div class="pair" v-if="effect||mechanism">
  <span><FundOutlined/> {{t('性能效果','Performance','Performance')}} <b :class="effect">{{evidenceLabel(effect)}}</b></span>
  <span><ExperimentOutlined/> {{t('机制假设','Mechanism','Mécanisme')}} <b :class="mechanism">{{evidenceLabel(mechanism)}}</b></span>
 </div>
</template>
<style scoped>
.pair,.pair>span{display:flex;align-items:center;gap:8px}
.pair{gap:10px 20px;flex-wrap:wrap;font-size:13px;color:var(--text)}
.pair .anticon{color:var(--muted);font-size:15px}
.pair b{border-radius:5px;padding:2px 8px;font-size:12px;line-height:1.65;font-weight:550;background:#edf1f6;color:#52677e}
.pair .supported{background:#e2f6ef;color:#046752}
.pair .exploratory{background:var(--soft);color:var(--tint)}
.pair .contradicted{background:#fcecea;color:#ae3e35}
.pair .limited,.pair .unresolved{background:#fff2dc;color:#8c570b}
</style>
