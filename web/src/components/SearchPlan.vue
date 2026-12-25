<script setup lang="ts">
import {computed} from 'vue'
import {Button, InputNumber, Slider, Switch} from 'ant-design-vue'
import {BranchesOutlined, ClockCircleOutlined, AimOutlined, CompressOutlined, CheckCircleFilled} from '@ant-design/icons-vue'
import {t} from '../i18n'
import type {Objective} from '../api'
import {objectiveTitle} from '../format'

const objective=defineModel<Objective>('objective')
const rounds=defineModel<number>('rounds',{required:true})
const minutes=defineModel<number|null>('minutes')
defineProps<{fixed:boolean}>()
const plans=computed(()=>[
 {key:'explore',icon:BranchesOutlined,hint:t('比较不同方法与维数，优先选择相对基线优势下界最高的合格方案。','Compare methods and ranks by their lower confidence bound.','Comparer méthodes et dimensions par la borne inférieure.')},
 {key:'compress',icon:CompressOutlined,hint:t('在通过全部对照的方案中，寻找保留维数最少的方案。','Prefer the smallest rank that passes all checks.','Privilégier la dimension minimale qui passe tous les contrôles.')},
 {key:'focused',icon:AimOutlined,hint:t('找到合格方案或完成指定的同维比较后，提前结束探索。','Stop at the first eligible result or requested comparison.','Arrêter au premier résultat admissible ou après la comparaison demandée.')}
] as const)
const active=computed(()=>plans.value.find(o=>o.key===objective.value))
</script>
<template>
 <section class="brief-plan">
   <h3>{{t('探索目标','Search objective','Objectif de recherche')}}</h3>
   <div class="plan-choices" role="group" :aria-label="t('探索目标','Search objective','Objectif de recherche')">
    <Button v-for="p in plans" :key="p.key" :data-objective="p.key" :aria-pressed="objective===p.key" @click="objective=p.key">
      <component :is="p.icon"/><span>{{objectiveTitle(p.key)}}</span><CheckCircleFilled v-if="objective===p.key"/>
    </Button>
   </div>
   <p>{{active?.hint}}</p>
   <p v-if="fixed" class="constraint">{{t('已指定保留比例。仅比较这一维数下可用的方法。','Fixed ratio. Only methods at this rank will be compared.','Taux fixe. Seules les méthodes à ce rang seront comparées.')}}</p>
   <div class="limits">
    <div>
     <div class="limit-title"><b>{{t('诊断轮次上限','Round limit','Nombre maximal de tours')}}</b>
       <InputNumber size="small" :aria-label="t('诊断轮次上限','Round limit','Nombre maximal de tours')" :value="rounds"
        :precision="0" :min="1" :max="32" @update:value="v=>rounds=Number(v)||1"/>
     </div>
     <Slider v-model:value="rounds" :min="1" :max="32" :marks="{1:'1',6:'6',12:'12',20:'20',32:'32'}" />
    </div>
    <div class="limit-time">
     <div class="limit-title"><b><ClockCircleOutlined/> {{t('计时预算','Time budget','Durée limite')}}</b>
       <Switch size="small" :aria-label="t('计时预算','Time budget','Durée limite')" :checked="minutes!=null" @change="v=>minutes=v?30:null"/>
     </div>
     <InputNumber v-if="minutes!=null" :value="minutes" :aria-label="t('分钟','Minutes','Minutes')" size="small" :min="1" :max="1440" :precision="0"
       @update:value="v=>minutes=Number(v)||1" :addon-after="t('分钟','min','min')"/>
     <p v-else>{{t('按轮次和可用方案收束。','Limited by rounds and available trials.','Selon les tours et les essais possibles.')}}</p>
    </div>
   </div>
   <p v-if="minutes!=null">{{t('暂停与独立留出不计时。到时完成当前轮和审计，不再启动新诊断。','Excludes pauses and holdout. Finish the current round and review before stopping.','Pauses et validation exclues. Terminer le tour et la vérification en cours.')}}</p>
 </section>
</template>

<style scoped>
.brief-plan{border-top:1px solid var(--line);padding-top:20px;margin-top:22px}
.brief-plan p{font-size:13px;color:var(--muted);line-height:1.6;margin:9px 0 0}
.brief-plan .constraint{color:var(--tint)}
.plan-choices{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:13px}
.plan-choices button{display:flex;align-items:center;justify-content:center;min-height:48px;height:auto;line-height:1.4;font-weight:500;white-space:normal;padding:8px 10px;gap:8px}
.plan-choices button[aria-pressed=true]{background:var(--soft);border-color:var(--accent);color:var(--accent)}
.plan-choices .anticon{font-size:17px;color:inherit}
.plan-choices .anticon-check-circle{font-size:13px}
.plan-choices button>span{margin:0}
.limits{margin-top:22px;display:grid;grid-template-columns:1.5fr 1fr;gap:24px}
.limit-title{display:flex;align-items:center;justify-content:space-between;gap:8px;min-height:25px}
.limit-title b{font-size:14px;font-weight:550}
.limit-title .ant-input-number{width:64px;flex:none}
.limit-time{padding-left:22px;border-left:1px solid var(--line)}
.limit-time :deep(.ant-input-number-group-wrapper){max-width:160px;margin-top:10px}
.limits .ant-slider{margin:14px 10px 22px}
:global([data-dual=true]) .plan-choices button{font-size:13px}
:global([data-dual=true]) .limits{grid-template-columns:1.2fr 1fr}
@media(max-height:835px){
 .brief-plan{margin-top:15px;padding-top:14px}
 .plan-choices,.limits{margin-top:12px}
 .plan-choices button{min-height:40px}
}
</style>
