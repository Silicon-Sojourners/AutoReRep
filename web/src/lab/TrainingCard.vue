<script setup lang="ts">
import {computed,ref} from 'vue'
import {Segmented} from 'ant-design-vue'
import {LineChartOutlined} from '@ant-design/icons-vue'
import {locale,t} from '../i18n'
import {decimal,scoreName} from './model'
import {alignedCurves,lossPath,type Training} from './sandbox'
import Article from '../components/Article.vue'
import EntryTrace from './EntryTrace.vue'

const props=defineProps<{training:Training,id:string}>()
const mode=ref<"raw"|"delta">("raw")
const arm=ref<'candidate'|'baseline'|'control'>('candidate')
const epochs=computed(()=>props.training.curves?Math.max(...Object.values(props.training.curves).map(c=>c.length-1)):props.training.epochs)
const series=computed(()=>{
 const data=props.training
 const rows=data.curves?alignedCurves(data.curves,mode.value==='delta'):[{key:'candidate',values:data.losses??[]}]
 return rows.map((s,i)=>({...s,color:['var(--accent)','#68849f','#ac5e18'][i],label:scoreName(s.key)}))
  .filter(s=>s.values.length>=2&&s.values.every(Number.isFinite))
})
const scale=computed(()=>{
 const values=series.value.flatMap(s=>s.values)
 return {hi:Math.max(...values),lo:Math.min(...values)}
})
const paths=computed(()=>series.value.map(s=>({...s,d:lossPath(s.values,scale.value)})))
const epoch=ref(epochs.value)
const selected=ref('')
const cursor=computed(()=>epoch.value/epochs.value*100+'%')
const readout=computed(()=>series.value.map(s=>s.label+' '+decimal(s.values[epoch.value])).join(', '))
const ticks=computed(()=>Array.from(new Set(Array.from({length:Math.min(6,epochs.value+1)},(_,i)=>Math.round(i*epochs.value/Math.min(5,epochs.value))))))
function set(n:number){epoch.value=Math.max(0,Math.min(n,epochs.value))}
function inspect(e:PointerEvent){
 const {left,width}=(e.currentTarget as HTMLElement).getBoundingClientRect()
 set(Math.round((e.clientX-left)/width*epochs.value))
}
</script>
<template>
 <section class="panel sb-training">
  <div class="train-info">
   <h3><LineChartOutlined/> {{id}} · {{t('训练记录','Training','Entraînement')}}</h3>
   <b>{{training.device.toUpperCase()}} · {{training.parameters.toLocaleString(locale())}} {{t('参数','parameters','paramètres')}}</b>
   <small v-if="training.schedule">{{training.schedule.optimizer}} · lr {{decimal(training.schedule.lr)}} · {{training.epochs}} {{t('轮','epochs','époques')}}</small>
   <small v-if="training.gpu_peak_mb!=null">{{t('峰值显存','GPU peak','Pic GPU')}} · {{decimal(training.gpu_peak_mb)}} MiB</small>
   <small v-if="training.component_parameters!=null">{{t('组件参数','Component parameters','Paramètres du composant')}} · {{training.component_parameters.toLocaleString(locale())}}</small>
   <small v-if="training.update_norm!=null">{{t('原网络权重变化','Base weight change','Variation des poids de base')}} · ‖Δθ‖₂ {{decimal(training.update_norm)}}</small>
   <Article v-if="training.objective" class="train-objective" :content="training.objective"/>
   <template v-if="training.gradient_error!=null">
    <small>{{t('梯度检查','Gradient check','Test du gradient')}}</small>
    <span>{{t('最大误差','Max error','Erreur max.')}} {{decimal(training.gradient_error)}}　{{t('最小范数','Min norm','Norme min.')}} {{decimal(training.min_gradient)}}</span>
   </template>
  </div>
  <div v-if="paths.length" class="train-plot">
   <header>
    <Segmented v-if="training.curves" size="small" v-model:value="mode" :options="[
     {label:t('训练损失','Training loss','Perte de base'),value:'raw'},
     {label:t('与基线之差','Loss − baseline','Perte − référence'),value:'delta'}]"/>

    <span>{{t('轮次','Epoch','Époque')}} {{epoch}} / {{epochs}}</span></header>
   <div class="train-scale">
    <div><small>{{decimal(scale.hi)}}</small><small>{{decimal(scale.lo)}}</small></div>
    <div class="train-curve" role="slider" tabindex="0" :aria-label="t('训练损失','Training loss','Perte d’entraînement')"
      :aria-valuemin="0" :aria-valuemax="epochs" :aria-valuenow="epoch" :aria-valuetext="readout"
      @keydown.left.prevent="set(epoch-1)" @keydown.right.prevent="set(epoch+1)" @keydown.home.prevent="set(0)" @keydown.end.prevent="set(epochs)"
      @pointerdown="inspect" @pointermove="inspect">
     <svg viewBox="0 0 300 48" preserveAspectRatio="none" aria-hidden="true">
      <path v-for="line in [...paths].reverse()" :key="line.key" :d="line.d" :transform="'scale('+(line.values.length-1)/epochs+',1)'" :stroke="line.color" :opacity="!selected||selected===line.key?1:.15"
       stroke-width="2.6" vector-effect="non-scaling-stroke" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
     </svg>
     <i :style="{left:cursor}"/>
     <span class="mark" v-for="n in ticks" :key="n" :style="{left:n/epochs*100+'%'}">{{n}}</span>
    </div>
   </div>
   <div class="train-read">
    <button v-for="line in series" :key="line.key" :aria-pressed="selected===line.key" :style="{'--tone':line.color}"
     @click="selected=selected===line.key?'':line.key"><i/>{{line.label}} <b>{{decimal(line.values[epoch])}}</b></button>
   </div>
   <p class="ol-help" v-if="training.native">{{t('第 0 点为探查损失。曲线按原程序的实际训练轮次截止，差值仅在重叠轮次显示。','Point 0 is the probe loss. Lines end with each arm. Deltas use overlapping epochs only.','Le point 0 correspond à la perte initiale. Les écarts ne couvrent que les époques communes.')}}</p>
  </div>
  <div v-else>{{t('训练损失','Training loss','Perte d’entraînement')}}　{{decimal(training.loss_start)}} → {{decimal(training.loss_end)}}</div>
 </section>
 <div v-if="training.native" class="native-train">
  <Segmented v-model:value="arm" :options="['candidate','baseline','control'].map(value=>({value,label:scoreName(value)}))"/>
  <EntryTrace :trace="training.native[arm]"/>
 </div>
</template>
<style scoped>
.sb-training{display:grid;grid-template-columns:minmax(260px,35%) minmax(0,1fr);align-items:center;gap:26px;padding:20px 24px;color:var(--text);font-size:14px;line-height:1.65;font-variant-numeric:tabular-nums}
.train-info{display:grid;justify-items:start}
.train-info h3{font-size:16px;display:flex;gap:8px;margin:0 0 6px;align-items:center}
.train-info h3 .anticon{color:var(--accent)}
.train-info b+small~small:last-of-type{margin-top:9px}
.train-info small,.train-info span,.train-scale small,header span{color:var(--muted);font-size:13px}
.train-info span{color:var(--text)}
.train-plot{border-left:1px solid var(--line);padding-left:22px}
.train-plot header,.train-read,.train-scale,.train-read button{display:flex;justify-content:space-between;align-items:center;gap:8px}
.train-scale{margin:10px 4px;gap:14px}
.train-scale>div:first-child{align-self:stretch;display:flex;flex-direction:column;justify-content:space-between;text-align:right}
.train-curve{position:relative;flex:1;min-width:0;cursor:crosshair;background:linear-gradient(to bottom,var(--canvas) 1px,transparent 1px) center / 100% 33.3%}
.train-curve:focus-visible{outline:2px solid var(--halo);outline-offset:4px;border-radius:3px}
.train-plot header{flex-wrap:wrap;justify-content:flex-start}
.train-plot header span:last-child{margin-left:auto}
.train-curve svg{display:block;width:100%;height:84px;overflow:visible}
.train-curve i{position:absolute;top:0;bottom:0;width:1.5px;background:var(--muted);opacity:.65}
.train-objective{font-size:13px;margin-top:8px;max-height:6.4em;overflow:auto}
.train-curve .mark{position:absolute;top:calc(100% + 2px);transform:translateX(-50%);color:var(--muted);font-size:11px;pointer-events:none}
.train-read{flex-wrap:wrap;gap:5px;margin-top:22px}
.train-read button{font-size:13px;gap:7px;padding:3px;border-radius:5px}
.train-read button[aria-pressed=true],.train-read button:hover{background:var(--soft)}
.train-read i{height:9px;width:9px;border-radius:50%;background:var(--tone)}
.train-read b{color:var(--tone)}
.native-train{margin-top:16px}
.native-train .ant-segmented{margin-bottom:9px}
</style>
