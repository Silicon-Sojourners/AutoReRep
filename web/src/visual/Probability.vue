<script setup lang="ts">
import {computed,ref,watch} from 'vue'
import {Select,Segmented,Button,Tooltip,Empty} from 'ant-design-vue'
import {LeftOutlined,RightOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {barsFor,classify,number,orderSamples,percent,type VisualData} from './model'
const props=defineProps<{data:VisualData,sampleId?:number}>()
const emit=defineEmits<{choose:[id:number],trace:[id:number]}>()
const filter=ref<'all'|'error'|'changed'>('all')
const scores=computed(()=>props.data.probabilities)
const samples=computed(()=>orderSamples(scores.value.samples,filter.value))
const sample=computed(()=>samples.value.find(x=>x.id===props.sampleId)??samples.value[0])
const index=computed(()=>samples.value.findIndex(s=>s.id===sample.value?.id))
const bars=computed(()=>sample.value?barsFor(sample.value):[])
const filters=computed(()=>[
  {value:'all',label:t('全部','All','Tous')},
  {value:'error',label:t('原模型错分','Misclassified','Erreurs initiales')},
  ...(props.data.method?[{value:'changed',label:t('预测改变','Changed','Modifiés')}]:[])
])
const peak=computed(()=>Math.max(...scores.value.bins.map(b=>b.count),1))
function label(i:number){return props.data.labels[i]??String(i)}
function changeFilter(v:typeof filter.value){
 filter.value=v
 if(sample.value)emit('choose',sample.value.id)
}
function prob(v:number){return v>0&&v<.0001?'< 0.01%':v<1&&v>.9999?'> 99.99%':percent(v,2)}
watch(()=>props.data,()=>{filter.value='all'})
</script>
<template>
 <section class="vl-stage">
  <div class="vl-display">
   <div class="vl-head">
    <div><h3>{{t('模型把概率分配给了哪些类？','Class probabilities','Probabilités de classe')}}</h3><p>{{t('选择一个样本，对比各类别的预测概率。','Select an example to compare predictions.','Sélectionnez un exemple pour comparer les prédictions.')}}</p></div>
    <Segmented :value="filter" :options="filters" @change="v=>changeFilter(v as typeof filter)"/>
   </div>
   <template v-if="sample">
    <div class="choose">
     <Select :aria-label="t('诊断样本','Diagnostic sample','Exemple de diagnostic')" show-search option-filter-prop="label" :value="sample.id" :options="samples.map(s=>({label:t('样本','Sample','Exemple')+' #'+s.id,value:s.id}))"
      :dropdown-match-select-width="false" @change="v=>emit('choose',Number(v))"/>
     <Button size="small" type="text" :disabled="index<=0" :aria-label="t('上一个样本','Previous','Précédent')" @click="emit('choose',samples[index-1].id)"><LeftOutlined/></Button>
     <span>{{index+1}} / {{samples.length}}</span>
     <Button size="small" type="text" :disabled="index===samples.length-1" :aria-label="t('下一个样本','Next','Suivant')" @click="emit('choose',samples[index+1].id)"><RightOutlined/></Button>
     <button v-if="data.layers.every(l=>l.neighborhood)" class="vl-link" @click="emit('trace',sample.id)">{{t('追踪各层 →','Trace →','Suivre →')}}</button>
     <span class="truth">{{t('真实类别','True class','Classe réelle')}} <b>{{label(sample.actual)}}</b></span>
    </div>
    <div class="prob-legend">
     <span>{{t('原模型预测','Original','Initial')}} <b :class="{wrong:sample.predicted!==sample.actual}">{{label(sample.predicted)}}</b></span>
     <span v-if="sample.after">{{t('变换后预测','Transformed','Après')}} <b :class="{wrong:classify(sample.after)!==sample.actual}">{{label(classify(sample.after))}}</b></span>
    </div>
    <div class="bars" tabindex="0" :aria-label="t('类别概率','Class probabilities','Probabilités par classe')" :class="{paired:!!sample.after}">
     <div v-for="row in bars" :key="row.index" class="prob-row">
      <span :class="{truthLabel:sample.actual===row.index}" :title="label(row.index)">{{label(row.index)}}</span>
      <div class="strips">
       <div><i :style="{width:percent(row.value,4)}"/></div>
       <div v-if="row.after!=null"><i :style="{width:percent(row.after,4)}"/></div>
      </div>
      <b>{{prob(row.value)}}</b>
      <b v-if="row.after!=null">{{prob(row.after)}}</b>
     </div>
    </div>
   </template>
   <Empty v-else :image="Empty.PRESENTED_IMAGE_SIMPLE" :description="t('可视化样本中没有符合条件的记录','No displayed sample matches these filters','Aucun exemple affiché ne correspond aux filtres')">
    <Button @click="changeFilter('all')">{{t('查看全部样本','View all','Tout afficher')}}</Button>
   </Empty>
   <p class="vl-note" v-if="scores.samples.length<data.card.splits.diagnostic">{{t('仅展示前','Showing the first','Affichage limité aux')}} {{scores.samples.length}} {{t('例诊断样本。总体统计采用完整诊断集。','diagnostic samples. Aggregates use the full diagnostic split.','exemples. Les statistiques portent sur tout le jeu de diagnostic.')}}</p>
  </div>
  <aside class="vl-aside">
   <div class="vl-caption">{{t('原模型 · 全部诊断样本','Original model · full diagnostic set','Modèle initial · jeu diagnostique complet')}}</div>
   <h3>{{t('预测置信度分布','Confidence distribution','Distribution de confiance')}}</h3>
   <div class="vl-metrics">
    <div><small>{{t('平均置信度','Mean confidence','Confiance moyenne')}}</small><b class="accent">{{percent(scores.confidence)}}</b></div>
    <div><small>{{t('实际准确率','Accuracy','Précision')}}</small><b>{{percent(scores.accuracy)}}</b></div>
   </div>
   <div class="histogram">
    <Tooltip v-for="bin in scores.bins" :key="bin.low" :title="percent(bin.low,0)+' – '+percent(bin.high,0)+' · '+bin.count+t(' 例',' samples',' exemples')+(bin.accuracy!=null?t(' · 准确率 ',' · Accuracy ',' · Exactitude ')+percent(bin.accuracy):'')">
     <div tabindex="0" :aria-label="percent(bin.low,0)+t('至','–','–')+percent(bin.high,0)+t('置信度区间共',' confidence · ',' confiance · ')+bin.count+t('例',' samples',' exemples')">
      <i :style="{height:percent(bin.count/peak),minHeight:bin.count?'2px':'0'}"><small v-if="bin.count">{{bin.count}}</small></i>
     </div>
    </Tooltip>
   </div>
   <div class="ticks"><span>0%</span><span>50%</span><span>100%</span></div>
   <p>{{t('柱高为该组样本数，悬停查看准确率。','Bars show counts. Hover for accuracy.','Les barres indiquent les effectifs. Survolez pour voir la précision.')}}</p>
   <div class="vl-part">
    <dl class="vl-meta"><dt>{{t('平均预测熵','Mean entropy','Entropie moyenne')}}</dt><dd>{{number(scores.entropy)}} nat</dd></dl>
    <p>{{t('熵越低，概率越集中。高置信度预测也可能出错。','Confident predictions can still be wrong.','Une prédiction confiante peut être fausse.')}}</p>
   </div>
  </aside>
 </section>
</template>
<style scoped>
.vl-head :deep(.ant-segmented){max-width:100%;overflow:auto}
.vl-head :deep(.ant-segmented-group){width:max-content}
.choose,.prob-legend{display:flex;align-items:center;gap:7px;flex-wrap:wrap;font-size:13px;color:var(--vl-muted)}
.choose .ant-select{width:145px}
.truth{margin-left:auto;overflow-wrap:anywhere}
.truth b{margin-left:6px}
.prob-legend{gap:18px;line-height:1.75;padding:18px 0 8px}
.prob-legend span{display:flex;align-items:center;gap:5px;overflow-wrap:anywhere}
.prob-legend span:before{content:'';width:9px;height:9px;border-radius:2px;margin-right:2px;background:#355de3}
.prob-legend span+span:before{background:#0b9483}
.prob-legend .wrong{color:#b55921}
.bars{max-height:340px;overflow:auto}
.prob-row{display:grid;align-items:center;gap:10px;grid-template-columns:minmax(30px,13%) 1fr 78px;min-height:31px;padding:4px 0;font-size:13px}
.paired .prob-row{grid-template-columns:minmax(30px,13%) 1fr 74px 74px}
.prob-row span{color:var(--vl-muted);text-overflow:ellipsis;white-space:nowrap;overflow:hidden}
.prob-row span.truthLabel{color:var(--vl-ink);font-weight:600}
.prob-row b{text-align:right;font-weight:500;font-size:12px;color:#2f53cf}
.prob-row b+b{color:#078270}
.strips{display:grid;gap:3px}.strips div{border-radius:3px;background:#eff3f9;height:11px}
.paired .strips div{height:7px}
.strips i{height:100%;display:block;border-radius:inherit;background:#355de3;transition:width .23s ease}
.strips div+div i{background:#0b9483}
.histogram{height:124px;margin-top:28px;display:flex;align-items:end;gap:4px;border-bottom:1px solid #cbd6e6;background:repeating-linear-gradient(to top,transparent,transparent 33px,#e4ebf5 34px)}
.histogram div{flex:1;height:100%;display:flex;align-items:end}
.histogram div:hover{background:#e3ebff80}
.histogram div:focus-visible{outline:1px solid #5371d9}
.histogram i{display:block;width:100%;background:#6b87ea;border-radius:4px 4px 0 0;position:relative}
.histogram small{position:absolute;bottom:100%;margin-bottom:4px;left:50%;transform:translateX(-50%);font-size:11px;font-weight:500;color:#4c6381;font-style:normal}
.histogram div:hover i{background:#355de3}
.ticks{display:flex;justify-content:space-between;color:#687b94;font-size:11px;padding:5px 0}
</style>
