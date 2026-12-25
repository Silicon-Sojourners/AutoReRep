<script setup lang="ts">
import {computed,ref,watch} from 'vue'
import {Button,Empty,Image as AImage,Pagination,Spin} from 'ant-design-vue'
import {ArrowRightOutlined,InfoCircleOutlined,LockOutlined,PictureOutlined,ReloadOutlined,ZoomInOutlined} from '@ant-design/icons-vue'
import {t,locale} from '../i18n'
import {projects,type Study} from './model'
import {resultNode,testLabel,type StudyResults} from './studyResults'
const props=defineProps<{study:Study,results:StudyResults}>()
defineEmits<{visit:[tab:string,id?:string]}>()
const index=ref(0),attempt=ref(0),failed=ref(false)
const total=computed(()=>props.results.final?props.results.sample_count??0:0)
const locked=computed(()=>props.study.hub?.status==='closed'&&!props.results.final)
const source=computed(()=>projects.researchSample(props.study.id,index.value))
watch([source,attempt],()=>{failed.value=false})
const label=computed(()=>props.study.project.dataset+' · '+t('测试样本','Test sample','Exemple de test')+' '+(index.value+1))
</script>
<template>
 <section class="panel research-samples">
  <header class="row box-head">
   <h3><PictureOutlined/>{{t('样本展厅','Sample gallery','Galerie')}}</h3>
   <span class="note">{{study.project.dataset}} · {{results.model}}</span>
   <div class="grow"/>
   <button v-if="total" class="text-link" @click="$emit('visit','evidence',resultNode(study))">{{t('研究结果','Results','Résultats')}} <ArrowRightOutlined/></button>
  </header>
  <Empty v-if="!total" :description="locked?t('研究已收束，未开启目标集。','Study closed without opening the target.','Étude close sans ouvrir le jeu cible.'):t('暂无测试样本','No test samples yet','Aucun exemple de test disponible')">
   <template #image><LockOutlined v-if="locked"/><PictureOutlined v-else/></template>
   <Button @click="$emit('visit','evidence',resultNode(study))">{{t('查看研究结果','View results','Voir les résultats')}} <ArrowRightOutlined/></Button>
  </Empty>
  <template v-else>
   <div class="row controls">
    <b><code v-if="results.selected">{{results.selected}}</code>{{testLabel()}}</b>
    <span>{{total.toLocaleString(locale())}} {{t('个样本','samples','exemples')}}</span>
    <div class="grow"/>
    <Pagination :current="index+1" :total="total" :page-size="1" simple :show-size-changer="false" @change="v=>index=v-1"/>
   </div>
   <figure :key="source+attempt">
    <div v-if="failed" role="alert">
     {{t('无法载入该样本','Could not load this sample','Échec du chargement')}}
     <Button type="link" @click="attempt++"><ReloadOutlined/>{{t('重试','Retry','Réessayer')}}</Button>
    </div>
    <AImage v-else root-class-name="research-sample-image" :src="source" :alt="label" @error="failed=true">
     <template #placeholder><Spin/></template>
     <template #previewMask><ZoomInOutlined/> {{t('放大查看','Enlarge','Agrandir')}}</template>
    </AImage>
   </figure>
   <footer class="note"><InfoCircleOutlined/>{{t('单个样本用于观察模型行为，整体效果见全部测试数据的配对结果。','Each sample illustrates behavior. The paired comparison covers the test set.','Chaque exemple illustre le comportement. Le bilan apparié porte sur le jeu de test.')}}</footer>
  </template>
 </section>
</template>
<style scoped>
.research-samples{height:100%;display:flex;flex-direction:column;min-height:350px;flex:1}
.research-samples>*:not(figure){flex:none}
.research-samples>.ant-empty{margin:auto;color:var(--text)}
.research-samples :deep(.ant-empty-image){display:grid;place-items:center;height:60px;width:60px;margin:0 auto 18px;color:var(--accent);background:var(--soft);font-size:25px;border-radius:18px}
.controls{padding:14px var(--gutter);font-size:13px;color:var(--muted)}
.controls b{display:flex;align-items:center;gap:9px}
.controls code{color:var(--tint);font-size:12px;background:var(--soft);padding:2px 6px;border-radius:5px}
.controls :deep(input){width:78px}
figure{flex:1;min-height:0;display:flex;align-items:center;justify-content:center;margin:0 var(--gutter);padding:14px;background:var(--canvas);border-radius:9px;position:relative}
figure :deep(.ant-image-placeholder){display:grid;place-items:center}
figure :deep(.ant-image){width:100%;height:100%}
figure :deep(.ant-image-img){width:100%;height:100%;object-fit:contain}
figure :deep(.ant-image-mask-info){display:flex;align-items:center;gap:8px}
:global(.research-sample-image .ant-image-preview-mask){background:rgba(16,30,54,.87)}
:global(.research-sample-image .ant-image-preview-img){width:86vw;max-height:82vh;object-fit:contain}
:global(.research-sample-image .ant-image-preview-operations){background:#132642;color:white}
:global(.research-sample-image .ant-image-preview-operations-operation){color:white}
:global(.research-sample-image .ant-image-preview-operations-operation-disabled){color:#a4b7cc}
footer{display:flex;align-items:center;gap:8px;padding:14px var(--gutter)}
</style>
