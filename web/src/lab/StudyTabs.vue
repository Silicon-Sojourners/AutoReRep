<script setup lang="ts">
import {computed} from 'vue'
import {TabPane,Tabs,Segmented} from 'ant-design-vue'
import {HomeOutlined,BranchesOutlined,ApartmentOutlined,DotChartOutlined,BarChartOutlined,CodeOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
const props=defineProps<{tab:string,takeover?:boolean}>()
defineEmits<{visit:[view:string]}>()
const tabs=computed(()=>[
 {key:'overview',label:t('研究首页','Overview','Aperçu'),icon:HomeOutlined},
 {key:'design',label:t('研究过程','Research process','Démarche'),icon:BranchesOutlined},
 {key:'hub',label:'Evidence Hub',icon:ApartmentOutlined},
 {key:'visual',label:t('可视化实验室','Visual lab','Visualisation'),icon:DotChartOutlined},
 {key:'evidence',label:t('研究结果','Results','Résultats'),icon:BarChartOutlined},
 {key:'code',label:t('实验沙箱','Sandbox','Bac à sable'),icon:CodeOutlined}
])
const section=computed(()=>({gallery:'evidence',project:'code',trace:'design'} as Record<string,string>)[props.tab]||props.tab)
const secondary=computed(()=>{
 switch(section.value){
 case 'design':return [{label:t('研究路线','Research plan','Plan de recherche'),value:'design'},{label:t('运行轨迹','Activity','Activité'),value:'trace'}]
 case 'evidence':return [{label:t('结果分析','Analysis','Analyse'),value:'evidence'},{label:t('样本展厅','Sample gallery','Galerie'),value:'gallery'}]
 case 'code':if(props.takeover)return [{label:t('工程文件','Files','Fichiers'),value:'code'},{label:t('工程接管','Takeover','Prise en charge'),value:'project'}]
 }
 return []
})
</script>
<template>
 <nav class="study-nav" :aria-label="t('研究导航','Study navigation','Navigation de l’étude')">
 <Tabs class="study-tabs ol-steps study-navigation" :active-key="section" :tab-bar-gutter="23" @change="key=>$emit('visit',String(key))">
  <TabPane v-for="item in tabs" :key="item.key">
   <template #tab>
    <component :is="item.icon"/><span>{{item.label.split(' (')[0]}}<small v-if="item.label.includes(' (')">({{item.label.split(' (')[1]}}</small></span>
   </template>
  </TabPane>
 </Tabs>
 <Segmented v-if="secondary.length" class="subviews" :options="secondary" :value="tab" @change="key=>$emit('visit',String(key))"/>
 </nav>
</template>
<style scoped>
.study-nav{display:flex;align-items:center;gap:18px;border-bottom:1px solid var(--line);margin:2px 0 var(--gap,16px);flex:none}
.study-navigation{flex:1;min-width:0}
.study-navigation :deep(.ant-tabs-nav){margin-bottom:-1px}
.study-navigation :deep(.ant-tabs-nav:before){border:0}
.study-navigation :deep(.ant-tabs-content-holder){display:none}
.study-navigation :deep(.ant-tabs-tab-btn){display:flex;align-items:center;font-size:15px;line-height:1.5}
.study-navigation :deep(.ant-tabs-tab .anticon){margin-right:8px}
.subviews{background:#e7edf6;max-width:38%;font-size:13px}
.subviews :deep(.ant-segmented-item-label){padding:1px 12px;min-height:28px}
@media(max-width:1270px){
.study-navigation :deep(.ant-tabs-tab-btn){font-size:14px}
.study-navigation :deep(.ant-tabs-tab+.ant-tabs-tab){margin-left:16px!important}
.study-navigation :deep(.ant-tabs-tab .anticon){margin-right:5px}
.study-nav{gap:8px}
.subviews :deep(.ant-segmented-item-label){padding:1px 8px}
}
@media(max-height:805px){.study-navigation :deep(.ant-tabs-tab){padding-block:9px}}
</style>
