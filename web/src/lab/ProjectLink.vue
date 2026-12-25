<script setup lang="ts">
import {ArrowRightOutlined,DeploymentUnitOutlined,NodeIndexOutlined} from '@ant-design/icons-vue'
import {t,locale} from '../i18n'
import {intervention,type Plan,type TorchProject,type Takeover} from './model'
defineProps<{project:TorchProject,model?:Takeover,plan?:Plan}>()
const emit=defineEmits<{open:[]}>()
</script>
<template>
 <button type="button" class="panel takeover-link" @click="emit('open')">
  <DeploymentUnitOutlined/>
  <span class="tk-name">
   <small>{{model?.native?t('原生训练','Native training','Entraînement natif'):t('工程接管','Project takeover','Prise en charge')}} · PyTorch</small>
   <strong>{{model?.model||project.files+' '+t('个 Python 文件','Python files','fichiers Python')}}</strong>
  </span>
  <span v-if="model" class="tk-params">
   <small>{{model.parameters.toLocaleString(locale())}} {{t('参数','parameters','paramètres')}}</small>
   <b>{{model.optimizer}} · lr {{model.lr}}</b>
  </span>
  <span class="tk-point" v-if="plan?.site||plan?.mode">
   <small><NodeIndexOutlined/> {{intervention(plan.mode)}}</small>
   <b>{{plan.site||'—'}}</b>
  </span>
  <span class="text-link">{{model?t('查看网络','Explore model','Voir le réseau'):t('查看结构摘要','Inspect structure','Voir la structure')}} <ArrowRightOutlined/></span>
 </button>
</template>
<style scoped>
.takeover-link{display:flex;align-items:center;gap:14px 22px;flex-wrap:wrap;text-align:left;margin:0 0 16px;width:100%;padding:12px var(--pad);background:white}
.takeover-link:hover{border-color:var(--accent)}
.takeover-link>.anticon{width:38px;height:38px;display:grid;place-items:center;background:var(--soft);border-radius:10px;color:var(--accent);font-size:21px;flex:none}
.takeover-link>span:not(.anticon){min-width:0;overflow-wrap:anywhere}
.takeover-link small{display:block;font-size:12px;color:var(--muted)}
.takeover-link b{font-weight:500}
.tk-name{flex:1.3 1 12em}
.tk-params,.tk-point{flex:1 1 9em}
.tk-point b,.tk-point small{color:var(--tint)}
.takeover-link .text-link{display:flex;align-items:center;gap:8px}
.lh-detail .takeover-link{margin:16px 0;padding:13px 15px;gap:10px 14px}
.lh-detail .tk-params{display:none}
</style>
