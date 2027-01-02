<script setup lang="ts">
import { Drawer, Input, InputPassword, Alert, AutoComplete, Button, Segmented, Select, Switch, Tabs, TabPane, message } from 'ant-design-vue'
import { ref,computed } from 'vue'
import {ui,t,tongues,defaults,palettes,changeLanguage} from '../i18n'
import { ApiOutlined, BgColorsOutlined, CheckOutlined, CloseOutlined, DatabaseOutlined, ExperimentOutlined, PlusOutlined, ReloadOutlined, TranslationOutlined, UndoOutlined } from '@ant-design/icons-vue'
import { api,errorText,type Protocol,type Provider,type Settings } from '../api'
import { useModelSettings } from './modelSettings'
const props=defineProps<{settings:Settings}>()
const emit=defineEmits<{close:[],saved:[]}>()
const {
 providerId,protocol,baseUrl,noAuth,model,apiKey,checking,fetchingModels,
 fetchedModels,savedModels,savedDirty,checkResult,issue,modelOptions,
 modelPlaceholder,family,urlPlaceholder,knownKey,currentKey,entryKey,
 addSavedModel,applySavedModel,removeSavedModel,savedTag,
 onProviderChange,onProtocolChange,loadModels,checkConnection
}=useModelSettings(props.settings)
const kb=ref(props.settings.kb_path)
const catalogs=props.settings.libraries
const standard=computed(()=>!!catalogs?.paper&&(kb.value===catalogs.paper||kb.value===catalogs.extended))
const extended=computed({
 get:()=>!!catalogs?.extended&&kb.value===catalogs.extended,
 set:(value:boolean)=>{const path=value?catalogs?.extended:catalogs?.paper;if(path)kb.value=path}
})
const mode=ref(props.settings.mode)
const tab=ref('appearance')
const langs=computed(()=>Object.entries(tongues).map(([value,label])=>({value,label:value==='zh'?t('简体中文','Simplified Chinese','Chinois simplifié'):label})))
const tones=computed(()=>({blue:t('钴蓝','Cobalt','Cobalt'),teal:t('青瓷','Teal','Sarcelle'),violet:t('鸢尾','Iris','Iris'),ink:t('墨色','Ink','Encre')}))
const saving=ref(false)
const providerOptions=computed(()=>[
 {label:'DeepSeek (DS)',value:'deepseek'},
 {label:'OpenAI (GPT)',value:'openai'},
 {label:t('自定义','Custom','Personnalisé'),value:'custom'}
])
const protocolOptions=computed(()=>[
 {label:'OpenAI Chat Completions (/chat/completions)',value:'openai_chat'},
 {label:'OpenAI Responses API (/responses)',value:'openai_responses'},
 {label:'Anthropic Messages API (/v1/messages)',value:'anthropic_messages'},
 {label:'Google Gemini API (generateContent)',value:'google_gemini'}
])
const checkText=computed(()=>{
 const result=checkResult.value
 if(!result)return ''
 if(ui.primary==='zh'||!/[\u3400-\u9fff]/.test(result.message))return result.message
 if(result.ok&&result.message.includes('已获取'))return t(result.message,`Fetched ${fetchedModels.value.length} models.`,`${fetchedModels.value.length} modèles récupérés.`)
 if(result.ok)return t('连接正常','Connection verified. The model is listed.','Connexion validée. Modèle disponible.')
 if(result.message.includes('列表中没有'))return t('模型不可用','The provider did not list this model.','Le modèle ne figure pas dans la liste.')
 if(result.message.includes('鉴权失败'))return t('鉴权失败','Authentication failed. Check the API key.','Authentification refusée. Vérifiez la clé API.')
 const status=/HTTP (\d{3})/.exec(result.message)
 if(result.message.includes('未提供模型列表接口'))return t(result.message,`Endpoint does not expose a model list (${status?.[0]||'HTTP 404'}). Check the URL and protocol.`,`Le point de terminaison n’expose pas de liste de modèles (${status?.[0]||'HTTP 404'}). Vérifiez l’URL et le protocole.`)
 return status?status[0]:t('连接错误','Check your connection and API key.','Vérifiez la connexion et la clé API.')
})
async function save(){
 saving.value=true
 try {
   await api.updateSettings({
      provider:providerId.value,
      protocol:protocol.value,
      base_url:baseUrl.value.trim(),
      no_auth:providerId.value==='custom'&&noAuth.value,
      model:model.value.trim(),
      saved_models:savedModels.value,
      kb_path:kb.value.trim(),
      mode:mode.value,
      ...(!(providerId.value==='custom'&&noAuth.value)&&apiKey.value.trim()?{api_key:apiKey.value.trim()}:{})})
   savedDirty.value=false
   message.success(t('已保存本地设置','Settings saved','Paramètres enregistrés')); emit('saved')
 } catch(e) {issue.value=errorText(e)}
 finally {saving.value=false}
}
</script>
<template>
<Drawer open :title="t('本地设置','Settings','Paramètres')" :body-style="{padding:'6px 24px 18px'}" :width="ui.secondary?640:520" @close="emit('close')">
 <div class="prefs" :class="{bilingual:ui.secondary}">
 <Tabs v-model:activeKey="tab">
 <TabPane key="appearance">
  <template #tab><BgColorsOutlined/>{{t('外观与语言','Appearance','Apparence')}}</template>
  <h3><TranslationOutlined/>{{t('界面与执行摘要','Interface and summaries','Interface et synthèses')}}</h3>
  <div class="lang-grid">
   <label>{{t('主语言','Primary','Principale')}}<Select :aria-label="t('主语言','Primary language','Langue principale')" :value="ui.primary" :options="langs" @change="changeLanguage($event as keyof typeof tongues)"/></label>
   <label>{{t('括号内副语言','Secondary','Secondaire')}}<Select :aria-label="t('括号内副语言','Secondary language','Langue secondaire')" v-model:value="ui.secondary" :options="[{value:'',label:t('关闭','Off','Aucune')},...langs.filter(x=>x.value!==ui.primary)]"/></label>
  </div>
  <p>{{t('执行摘要跟随主语言。切换语言无需重新调用模型。原始资料、代码和研究记录按原文保留。','Executive summaries follow the primary language without additional model calls. Source materials, code and research records stay in their original language.','La synthèse suit la langue principale sans nouvel appel au modèle. Sources, code et recherches gardent leur langue d’origine.')}}</p>
  <section class="skin-preview" aria-hidden="true">
   <aside><img src="/logo.png" alt=""><i/><i/><i/></aside>
   <div><b>{{t('研究工作台','Workspace','Espace de travail')}}</b><i/><i/><div><em v-for="n in [31,54,43,67,40,72,95,75,89]" :key="n" :style="{height:n+'%'}"/></div></div>
  </section>
  <h3><BgColorsOutlined/>{{t('强调色','Accent','Couleur principale')}}</h3>
  <div class="tone-grid">
   <button v-for="(v,k) in palettes" :key="k" :class="{active:ui.palette===k}" :aria-pressed="ui.palette===k" @click="ui.palette=k">
    <i :style="{backgroundColor:v}"><CheckOutlined v-if="ui.palette===k"/></i>{{tones[k]}}
   </button>
  </div>
  <label>{{t('界面密度','Display density','Densité')}}</label>
  <Segmented block v-model:value="ui.density" :options="[{value:'compact',label:t('紧凑','Compact','Compact')},{value:'normal',label:t('标准','Default','Normal')},{value:'large',label:t('舒展','Roomy','Aéré')}]"/>
  <div class="pref-line">{{t('界面动效','Motion','Animations')}}<Switch v-model:checked="ui.motion" :aria-label="t('界面动效','Motion','Animations')"/></div>
 </TabPane>
 <TabPane key="system">
  <template #tab><ApiOutlined/>{{t('模型与数据','Model & data','Modèle et données')}}</template>
  <h3><ExperimentOutlined/>{{t('研究规划','Planning','Planification')}}</h3>
  <Select class="mode-pick" v-model:value="mode" :options="[{label:t('仅在线模型','Online only','En ligne'),value:'model'},{label:t('自动','Automatic','Automatique'),value:'auto'},{label:t('离线','Offline','Hors ligne'),value:'offline'}]"/>
  <p class="muted">{{t('自主科研需要在线模型。离线设置仅用于兼容的传统实验。','Autonomous research requires an online model. Offline mode applies to compatible legacy studies.','La recherche autonome exige un modèle en ligne. Le mode hors ligne concerne les anciennes études compatibles.')}}</p>
  <label>{{t('提供商预设','Provider preset','Fournisseur')}}
   <Segmented block v-model:value="providerId" :options="providerOptions" @change="onProviderChange($event as Provider)"/>
  </label>
  <template v-if="providerId==='custom'">
   <label>{{t('API 协议','API protocol','Protocole API')}}
    <Select :value="protocol" :aria-label="t('API 协议','API protocol','Protocole API')" :options="protocolOptions" @change="onProtocolChange($event as Protocol)"/>
   </label>
   <label>{{t('接口端点 (Base URL)','Endpoint (Base URL)','Point de terminaison (Base URL)')}}
    <Input v-model:value="baseUrl" :placeholder="urlPlaceholder" allow-clear/>
   </label>
   <div class="auth-toggle">
    <span>{{t('无需鉴权（本地或内网免密钥服务）','No auth required (local / LAN endpoint)','Sans clé (service local / LAN)')}}</span>
    <Switch v-model:checked="noAuth" :aria-label="t('无需鉴权','No auth required','Sans authentification')"/>
   </div>
  </template>
  <label>{{t('模型 ID','Model ID','Identifiant du modèle')}}
   <div class="model-row">
    <AutoComplete v-model:value="model" :aria-label="t('模型','Model','Modèle')" :placeholder="modelPlaceholder"
      :options="modelOptions" :filter-option="(input:string,option:any)=>option.value.toLowerCase().includes(input.toLowerCase())"/>
    <Button @click="loadModels" :loading="fetchingModels" :title="t('从当前端点自动拉取可用模型列表','Fetch available models from endpoint','Récupérer la liste des modèles')"><ReloadOutlined/>{{t('获取列表','Fetch','Lister')}}</Button>
   </div>
  </label>
  <label v-if="!(providerId==='custom'&&noAuth)">{{family}} API Key <span class="small-note" :class="{configured:knownKey}">{{ knownKey?t('已配置','Configured','Configurée'):t('可读取本地配置','From local settings','Configuration locale') }}</span>
   <InputPassword v-model:value="apiKey" autocomplete="new-password" :placeholder="providerId==='custom'?t('留空仅读取 AUTOREREP_API_KEY','Blank reads AUTOREREP_API_KEY only','Vide : lit uniquement AUTOREREP_API_KEY'):t('留空使用本地配置','Blank uses local settings','Vide pour utiliser la configuration locale')"/>
  </label>
  <p v-if="!(providerId==='custom'&&noAuth)" class="muted">{{t('输入的密钥仅本次进程有效，重启后使用环境配置。','The key is kept only until restart.','La clé est conservée jusqu’au redémarrage.')}}</p>
  <div class="action-row">
   <Button @click="checkConnection" :disabled="!model.trim()" :loading="checking"><ApiOutlined/>{{t('测试连接','Test connection','Tester la connexion')}}</Button>
   <Button @click="addSavedModel" :disabled="!model.trim()"><PlusOutlined/>{{t('添加到常用模型','Save to list','Ajouter à la liste')}}</Button>
  </div>
  <section v-if="savedModels.length||savedDirty" class="saved-models">
   <div class="saved-head">{{t('已保存的模型（点击切换）','Saved models (click to switch)','Modèles enregistrés')}}</div>
   <div v-if="savedModels.length" class="saved-chips">
    <span v-for="(item,idx) in savedModels" :key="entryKey(item)" class="saved-chip" :class="{active:entryKey(item)===currentKey}">
     <button type="button" class="chip-main" @click="applySavedModel(item)"><em>{{savedTag(item)}}</em>{{item.model}}</button>
     <button type="button" class="chip-del" :aria-label="t('移除','Remove','Supprimer')" @click="removeSavedModel(idx)"><CloseOutlined/></button>
    </span>
   </div>
   <div v-if="savedDirty" class="saved-hint">{{t('列表已修改，点击下方「保存设置」生效。','Click Save below to persist list changes.','Cliquez sur Enregistrer pour conserver la liste.')}}</div>
  </section>
  <Alert v-if="checkResult" show-icon :type="checkResult.ok?'success':'warning'" :message="checkText"/>
  <h3><DatabaseOutlined/>{{t('研究资料库','Reference library','Bibliothèque de recherche')}}</h3>
  <section v-if="catalogs?.paper" class="catalog-options">
   <div class="catalog-row">
    <div><b>{{t('论文版','Paper edition','Édition de référence')}}</b>
     <p>{{t('252 个研究单元 · 7 个领域 · 150 种方法','252 units · 7 domains · 150 methods','252 unités · 7 domaines · 150 méthodes')}}</p>
    </div>
    <span v-if="standard" class="configured"><CheckOutlined/> {{t('基础库','Base','Base')}}</span>
    <Button v-else size="small" @click="kb=catalogs.paper!">{{t('使用论文版','Use paper edition','Activer la référence')}}</Button>
   </div>
   <div v-if="catalogs.extended&&standard" class="catalog-row">
    <div><b>Frontiers 2026</b> <small>+500</small>
     <p>{{t('可选扩展包 · 已经模型复审，待人工审阅','Optional · Model-reviewed, pending human review','Option · Revue par modèle, validation humaine en attente')}}</p>
    </div>
    <Switch v-model:checked="extended" aria-label="Frontiers 2026"/>
   </div>
   <div v-if="standard" class="catalog-count">{{t('新研究检索范围','New studies will search','Périmètre des nouvelles études')}} · {{extended?752:252}} {{t('个单元','units','unités')}}</div>
  </section>
  <details :open="!standard" class="catalog-path">
   <summary>{{t('本地路径与自定义目录','Local and custom folders','Dossiers locaux et personnalisés')}}</summary>
   <label>{{t('本地知识库路径','Knowledge base path','Dossier de la base')}}<Input v-model:value="kb" :title="kb" :placeholder="t('使用内置知识库','Built-in library','Bibliothèque intégrée')" allow-clear/></label>
  </details>
  <label>{{t('运行数据目录','Workspace folder','Dossier de travail')}}<Input :value="settings.data_dir" :title="settings.data_dir" readonly/></label>
  <Alert v-if="issue" :message="issue" type="error" show-icon/>
 </TabPane>
 </Tabs>
 </div>
 <template #footer><div class="row end">
  <template v-if="tab==='appearance'"><Button type="text" @click="Object.assign(ui,defaults())"><UndoOutlined/>{{t('恢复默认','Reset','Réinitialiser')}}</Button><div class="grow"/><Button type="primary" @click="emit('close')">{{t('完成','Done','Terminé')}}</Button></template>
  <template v-else><Button @click="emit('close')">{{t('取消','Cancel','Annuler')}}</Button><Button type="primary" :loading="saving" :disabled="!model.trim()" @click="save">{{t('保存设置','Save','Enregistrer')}}</Button></template>
 </div></template>
</Drawer>
</template>
<style scoped>
.prefs h3,.prefs h3:not(:first-child){margin:18px 0 11px;padding:0;border:0;font-size:15px}
.prefs h3:first-child{margin-top:4px}
.prefs h3 .anticon{color:var(--accent)}
.prefs label{display:block;margin:16px 0 8px;font-size:14px;color:var(--text)}
.prefs p{font-size:13px;line-height:1.65;color:var(--muted)}
.prefs .ant-select{width:100%}
.prefs .mode-pick{margin:0}
.model-row{display:flex;gap:8px;align-items:center}
.model-row :deep(.ant-select){flex:1;min-width:0}
.auth-toggle{display:flex;align-items:center;justify-content:space-between;gap:12px;margin:12px 0 4px;font-size:13px;color:var(--text)}
.action-row{display:flex;gap:8px;flex-wrap:wrap}
.saved-models{margin-top:12px;padding:10px 12px;border:1px solid var(--line);border-radius:10px;background:var(--canvas)}
.saved-head{font-size:12px;color:var(--muted);margin-bottom:8px}
.saved-hint{font-size:12px;color:var(--tint);margin-top:8px}
.saved-chips{display:flex;flex-wrap:wrap;gap:6px}
.saved-chip{display:inline-flex;align-items:center;border:1px solid var(--line);border-radius:7px;background:white;font-size:12px;overflow:hidden}
.saved-chip.active{border-color:var(--accent);background:var(--soft);color:var(--tint)}
.saved-chip .chip-main{display:inline-flex;align-items:center;gap:5px;border:0;background:transparent;padding:4px 8px;cursor:pointer;color:inherit;font-size:12px}
.saved-chip em{font-style:normal;font-size:11px;padding:1px 5px;border-radius:4px;background:var(--soft);color:var(--tint)}
.saved-chip .chip-del{border:0;background:transparent;padding:4px 6px;cursor:pointer;color:var(--muted);display:inline-flex;align-items:center}
.saved-chip .chip-del:hover{color:var(--text)}
.catalog-options{border:1px solid var(--line);border-radius:10px;overflow:hidden}
.catalog-row{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 14px}
.catalog-row+.catalog-row{border-top:1px solid var(--line)}
.catalog-row>div{min-width:0}
.catalog-row>:last-child{flex:none;font-size:12px}
.catalog-row p{font-size:12px;margin:3px 0 0}
.catalog-row small,.catalog-count{color:var(--tint);font-size:12px}
.catalog-count{padding:7px 14px;background:var(--soft)}
.catalog-path summary{cursor:pointer;font-size:13px;color:var(--muted);margin:12px 0 0}
.prefs :deep(.ant-alert){margin-top:8px}
.prefs .configured{color:var(--tint);padding:3px 7px;background:var(--soft);border-radius:5px}
.prefs :deep(input[readonly]){color:var(--muted);background:var(--canvas)}
.lang-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.lang-grid label{margin:0}
.tone-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
.tone-grid button{display:flex;align-items:center;justify-content:center;gap:8px;border:1px solid var(--line);padding:12px 4px;border-radius:8px;font-size:13px;text-align:center}
.bilingual .tone-grid button{flex-direction:column;gap:4px}
.tone-grid button.active,.tone-grid button:hover{border-color:var(--accent);color:var(--tint)}
.tone-grid button.active{background:var(--soft)}
.tone-grid i{width:22px;height:22px;flex:none;border-radius:50%;color:white;display:grid;place-items:center}
.skin-preview{margin-top:18px;background:var(--soft);border:1px solid var(--line);border-radius:10px;overflow:hidden;display:flex;font-size:12px}
.skin-preview aside,.skin-preview>div{padding:15px 18px;flex:auto}
.skin-preview aside{background:white;flex:none;width:122px;border-right:1px solid var(--line)}
.skin-preview img{display:block;width:84px}
.skin-preview i{display:block;background:#d8e0ef;height:5px;width:76%;margin-top:10px;border-radius:3px}
.skin-preview aside i:first-of-type{width:100%;height:15px;background:var(--accent)}
.skin-preview aside i:last-child{width:53%}
.skin-preview>div i{height:4px;margin-top:7px;background:color-mix(in srgb,var(--accent) 21%,white)}
.skin-preview>div i+i{width:52%}
.skin-preview>div div{display:flex;align-items:flex-end;justify-content:space-between;margin-top:10px;height:36px}
.skin-preview em{width:7%;background:var(--accent);border-radius:3px 3px 0 0}
.pref-line{display:flex;align-items:center;justify-content:space-between;border-top:1px solid var(--line);margin-top:20px;padding-top:16px}
@media(max-height:820px){
 .prefs label:not(.lang-grid label){margin-top:12px}
 .skin-preview aside,.skin-preview>div{padding-block:12px}
 .pref-line{margin-top:14px;padding-top:14px}
}
</style>
