<script setup lang="ts">
import {computed,ref} from 'vue'
import {Segmented} from 'ant-design-vue'
import {DotChartOutlined,LineChartOutlined} from '@ant-design/icons-vue'
import {decimal,scoreName,type Notebook,type Trial} from './model'
import {t} from '../i18n'
const props=defineProps<{observations:NonNullable<Notebook['observations']>,trial?:Trial}>()
const scale=ref<'rank'|'activation'|'gradient'>('rank')
const axis=ref<'loss'|'norm'>('loss')
const cursor=ref<number>()
const rows=computed(()=>Object.entries(props.observations.layers??{}).flatMap(([name,data])=>{
 if(!Array.isArray(data)||data.length<3||!data.every(Number.isFinite))return []
 const [activation,rank,gradient]=data.slice(-3)
 return [{name:name.replace(/^baseline_layer_/,''),shape:data.slice(0,-3).join(' × '),activation,rank,gradient}]
}))
const high=computed(()=>Math.max(...rows.value.map(row=>row[scale.value]))||1)
const arms=computed(()=>(['baseline','candidate','control'] as const).flatMap((key,index)=>{
 const item=key!=='baseline'?props.trial?.diagnostics?.training?.[key]:undefined
 const data=key==='baseline'?props.observations.fit_loss_gradnorm:item?.loss_gradnorm
 if(!data?.length)return []
 const values=data.map(pair=>pair[axis.value==='loss'?0:1])
 if(!values.every(Number.isFinite))return []
 return [{key,values,count:item?.parameters,color:['#778ca7','var(--accent)','#158b78'][index]}]
}))
const chart=computed(()=>{
 const all=arms.value.flatMap(a=>a.values)
 if(!all.length)return
 const n=Math.max(...arms.value.map(a=>a.values.length)),low=Math.min(...all),max=Math.max(...all)
 const x=(i:number)=>74+i*502/Math.max(1,n-1)
 const y=(v:number)=>187-(v-low)*161/(max-low||1)
 const lines=arms.value.map(arm=>({...arm,points:arm.values.map((v,i)=>[x(i),y(v)]).join(' ')}))
 const at=Math.min(cursor.value??n-1,n-1)
 return {x,y,lines,n,at,labels:max===low?[max]:[max,(low+max)/2,low]}
})
function move(event:PointerEvent){
 const rect=(event.currentTarget as SVGElement).getBoundingClientRect()
 const ratio=(600*(event.clientX-rect.left)/rect.width-74)/502
 cursor.value=Math.round(Math.max(0,Math.min(1,ratio))*((chart.value?.n||1)-1))
}
</script>
<template>
 <div class="signals">
  <section>
   <h3><DotChartOutlined/>{{t('原模型的中间表征','Baseline representations','Représentations de référence')}}</h3>
   <p>{{t('真实前向观测，按执行顺序排列。横条相对当前列的最大值缩放。','Measured in forward-pass order. Bars use the maximum of the selected column.','Mesures par ordre d’exécution. Barres relatives au maximum de la colonne.')}}</p>
   <Segmented :options="[{label:t('有效秩','Effective rank','Rang effectif'),value:'rank'},{label:t('激活 RMS','Activation RMS','Activation RMS'),value:'activation'},{label:t('梯度 RMS','Gradient RMS','Gradient RMS'),value:'gradient'}]" v-model:value="scale"/>
   <div class="layers" v-if="rows.length">
    <div class="layer" v-for="row in rows" :key="row.name">
     <span>{{row.name}}<small>{{row.shape}}</small></span>
     <i><em :style="{width:(row[scale]/high*100)+'%'}"/></i>
     <strong :title="String(row[scale])">{{decimal(row[scale])}}</strong>
    </div>
   </div>
   <p v-else>{{t('未记录内部层。','No recorded layers.','Aucune couche enregistrée.')}}</p>
   <p>{{t('激活在拟合批次上按特征中心化。不同层的尺度可能不同，单个读数不能确定病因。','Activations are centered over the fit batch. Layer scales may differ. These readings alone cannot identify causes.','Activations centrées sur le lot. Les échelles diffèrent selon les couches. Ces mesures seules ne prouvent aucune cause.')}}</p>
  </section>
  <section v-if="chart">
   <h3><LineChartOutlined/>{{t('训练动力学','Training dynamics','Dynamique de l’entraînement')}}</h3>
   <p>{{t('按训练轮次查看每批读数的均值。不同目标函数的损失尺度可能不同。','Batch averages by epoch. Different loss functions may use different scales.','Moyennes des lots par époque. Les fonctions de perte peuvent avoir des échelles distinctes.')}}</p>
   <Segmented v-model:value="axis" :options="[{label:t('训练损失','Training loss','Perte'),value:'loss'},{label:t('梯度范数','Gradient norm','Norme du gradient'),value:'norm'}]"/>
   <div class="trend">
    <svg viewBox="0 0 600 220" role="img" :aria-label="t('逐轮训练记录','Training curves','Courbes d’entraînement')" @pointermove="move" @pointerleave="cursor=undefined">
     <g v-for="v in chart.labels" :key="v">
      <path :d="'M74 '+chart.y(v)+' H576'" stroke="var(--line)"/>
      <text :y="chart.y(v)+4" x="67" text-anchor="end">{{decimal(v)}}</text>
     </g>
     <path :d="'M'+chart.x(chart.at)+' 18 V192'" stroke="#a8b6c9" stroke-width="1.6"/>
     <g v-for="line in chart.lines" :key="line.key">
      <polyline :points="line.points" fill="none" :stroke="line.color" stroke-width="3.4" stroke-linejoin="round"/>
      <circle v-if="line.values[chart.at]!=null" :cx="chart.x(chart.at)" :cy="chart.y(line.values[chart.at])" r="5" :fill="line.color" stroke="white" stroke-width="1.5"/>
     </g>
     <text x="74" y="210">1</text><text x="576" y="210" text-anchor="end">{{chart.n}}</text>
    </svg>
    <input v-if="chart.n>1" :aria-label="t('查看训练轮','Inspect epoch','Consulter l’époque')" type="range" min="0" :max="chart.n-1" :value="chart.at" @input="cursor=Number(($event.target as HTMLInputElement).value)">
   </div>
   <div class="reading"><b>{{t('训练轮','Epoch','Époque')}} {{chart.at+1}}</b><small>{{t('参数量','Parameters','Paramètres')}}</small><small>{{t('读数','Reading','Mesure')}}</small></div>
   <div v-for="line in chart.lines" :key="line.key" class="reading">
    <span><i :style="{background:line.color}"/>{{scoreName(line.key)}}</span><span>{{line.count?.toLocaleString()||'—'}}</span><b>{{decimal(line.values[chart.at])}}</b>
   </div>
   <p v-if="trial?.diagnostics?.seconds!=null">
    {{trial.id}} · {{t('实验用时','Elapsed','Durée')}} {{decimal(trial.diagnostics.seconds)}} s
    <template v-if="trial.diagnostics.gpu_peak_mb"> · {{t('峰值显存','Peak GPU memory','Pic mémoire GPU')}} {{decimal(trial.diagnostics.gpu_peak_mb)}} MB</template>
   </p>
  </section>
 </div>
</template>
<style scoped>
.signals{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0}
.signals section{padding:var(--pad);min-width:0}
.signals section+section{border-left:1px solid var(--line)}
h3 .anticon{color:var(--accent)}
p,small{font-size:13px;color:var(--muted);line-height:1.7}
p{margin:8px 0 15px}
p:last-child{margin:15px 0 0}
.layers{margin:14px 0;overflow:auto;max-height:480px}
.layer,.reading{display:grid;align-items:center;gap:13px;padding:10px 0;grid-template-columns:minmax(110px,31%) minmax(30px,1fr) minmax(86px,auto);font-variant-numeric:tabular-nums;font-size:13px}
.layer+.layer,.reading+.reading{border-top:1px solid var(--line)}
.layer span{font-weight:550}
.layer small{display:block;font-weight:400;font-size:12px}
.layer strong,.reading :not(:first-child){text-align:right}
.layer i,.layer em{background:#edf1f6;height:10px;border-radius:4px;display:block}
.layer em{background:var(--accent)}
.reading i{display:inline-block;height:9px;width:9px;border-radius:3px;margin-right:7px}
.trend{background:var(--canvas);padding:14px 12px;border-radius:10px;margin:16px 0}
svg{width:100%;display:block}
svg text{font-size:13px;fill:var(--muted)}
input{width:84%;margin-left:12%;accent-color:var(--accent)}
@container lab (max-width:920px){.signals{grid-template-columns:1fr}.signals section+section{border-left:0;border-top:1px solid var(--line)}}
</style>
