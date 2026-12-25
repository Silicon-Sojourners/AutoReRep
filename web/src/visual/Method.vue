<script setup lang="ts">
import Article from '../components/Article.vue'
import {computed,defineAsyncComponent,ref,watch} from 'vue'
import {Segmented,Slider,InputNumber} from 'ant-design-vue'
import Impact from './Impact.vue'
import {t} from '../i18n'
import {type VisualData,type MethodPanel,matrixFill,percent,number} from './model'
import Scatter from './Scatter.vue'
const props=defineProps<{data:VisualData,method:NonNullable<VisualData['method']>,sampleId?:number}>()
defineEmits<{inspect:[id:number],choose:[id:number]}>()
const Algorithm=defineAsyncComponent(()=>import('./Algorithm.vue'))
const map=defineModel<MethodPanel>('panel',{required:true})
const panels=computed(()=>[
 {value:'basis',label:t('投影矩阵','Matrix','Matrice')},
 {value:'change',label:t('表征变化','Movement','Déplacement')},
 ...(props.method.impact?[{value:'impact',label:t('全维误差','Full error','Erreur complète')}]:[]),
 {value:'steps',label:t('算法步骤','Algorithm','Algorithme')}
].map(item=>({...item,label:item.label.replace(' (','\n(')})))
const mix=ref(100)
const axis=ref(1)
const hover=ref<{i:number,j:number,value:number}>()
const rows=computed(()=>props.method.axes)
const size=computed(()=>rows.value[0]?.length??0)
const maximum=computed(()=>Math.max(0,...rows.value.map(row=>Math.max(...row.map(v=>Math.abs(v))))))
const samples=computed(()=>rows.value.map((row,i)=>({feature:i+1,value:row[axis.value-1]}))
 .sort((a,b)=>Math.abs(b.value)-Math.abs(a.value)).filter(x=>x.value!==0).slice(0,4))
const truncated=computed(()=>rows.value.length<props.method.width||size.value<props.method.rank)
const displacement=computed(()=>{
 const {before,after}=props.method
 const lengths=before.map(([x,y],i)=>Math.hypot(x-after[i][0],y-after[i][1]))
 return lengths.reduce((a,b)=>a+b,0)/Math.max(1,lengths.length)
})
const delta=computed(()=>(props.method.accuracy-props.data.probabilities.accuracy)*100)
const slice=computed(()=>Math.min(24,Math.max(8,Math.round(385/Math.max(1,rows.value.length)))))
watch(()=>props.method.experiment_id,()=>{axis.value=1;mix.value=100;hover.value=undefined})
</script>
<template>
 <section class="vl-stage">
  <div class="vl-display">
   <div class="vl-head">
    <div><h3>{{method.title}}</h3><p>{{method.experiment_id}} · {{method.width}} → {{method.rank}} D</p></div>
    <Segmented v-model:value="map" :options="panels"/>
   </div>
   <template v-if="map==='basis'">
    <div class="matrix-wrap">
     <div class="matrix-rail"><span>{{t('输入维度','Inputs','Entrées')}}</span><span>1</span><span>{{rows.length}}</span></div>
     <div class="matrix-main">
      <div class="matrix-title"><span>1</span>{{t('保留方向','Retained axes','Axes retenus')}}<span>{{size}}</span></div>
      <div class="matrix" :style="{gridTemplateColumns:'repeat('+size+',1fr)',gridAutoRows:slice+'px'}" @mouseleave="hover=undefined">
       <template v-for="(row,i) in rows" :key="i">
        <span v-for="(cell,j) in row" :key="j" :style="{backgroundColor:matrixFill(cell,maximum)}" :class="{active:axis===j+1}"
         @mouseenter="hover={i:i+1,j:j+1,value:cell}" @click="axis=j+1"/>
       </template>
      </div>
      <div class="matrix-legend"><span>−{{number(maximum)}}</span><i/><span>+{{number(maximum)}}</span></div>
     </div>
    </div>
    <p class="vl-note" v-if="hover">{{t('输入维度','Input dimension','Dimension d’entrée')}} {{hover.i}} · {{t('方向','Axis','Axe')}} {{hover.j}} · {{t('权重','Weight','Poids')}} {{hover.value.toFixed(5)}}</p>
    <p class="vl-note" v-else>{{t('蓝色为正权重，青绿色为负权重。选择一列查看对应方向的高权重维度。','Blue indicates positive weights and teal negative weights. Select a column to see its largest weights.','Poids positifs en bleu et négatifs en vert. Choisissez une colonne pour voir ses poids principaux.')}}</p>
    <p class="vl-note" v-if="truncated">{{t('仅显示前','Showing only the first','Affichage limité aux')}} {{rows.length}} {{t('行和前','rows and','lignes et')}} {{size}} {{t('列，色阶与排序均限于所示范围。','columns. Color scale and ranks refer to this range.','colonnes. Couleurs et rangs se limitent à cette plage.')}}</p>
   </template>
   <Impact v-else-if="map==='impact'&&method.impact" :key="method.experiment_id" :data="data" :sample-id="sampleId"
     @inspect="id=>$emit('inspect',id)" @choose="id=>$emit('choose',id)"/>
   <Algorithm v-else-if="map==='steps'" :method="method" :classes="data.card.n_classes" :n="data.card.splits.train"/>
   <template v-else>
    <Scatter :sample-id="sampleId" :labels="data.labels" :points="method.before" :after="method.after" :blend="mix/100" @inspect="i=>$emit('inspect',i)"/>
    <div class="mix">
     <button type="button" @click="mix=0">{{t('变换前','Before','Avant')}}</button>
     <Slider v-model:value="mix" :min="0" :max="100" :tip-formatter="(n?:number)=>(n??0)+'%'"/>
     <button type="button" @click="mix=100">{{t('变换后','After','Après')}}</button>
    </div>
    <p v-if="displacement<0.0001" class="vl-note">{{t('两张图的坐标几乎重合。','The plotted coordinates nearly coincide. ','Les coordonnées coïncident presque. ')}}{{method.id==='M-F03-006'&&method.rank>=2?t('PCA 保留了画图使用的前两个主成分。','PCA retained both components plotted here. ','L’ACP conserve les deux composantes affichées.'):''}}{{t('其他维度仍可能改变，可点击样本核对概率。','Other dimensions may change. Select a sample to check its probabilities.','Les autres dimensions peuvent changer. Choisissez un exemple pour vérifier les probabilités.')}}</p>
    <p v-else class="vl-note">{{t('图中样本的平均二维位移为','Mean displacement in the plane','Déplacement moyen dans le plan')}} {{displacement.toFixed(3)}}{{t('。前后共用主成分坐标，中间位置由滑杆插值。','. The same PCA axes are used throughout. Drag the slider to interpolate.','. Les axes restent fixes. Faites glisser pour interpoler.')}}</p>
    <button v-if="method.impact" class="vl-link" @click="map='impact'">{{t('比较完整向量和概率分布的变化 →','Compare full-vector and probability changes →','Comparer les vecteurs et les probabilités →')}}</button>
   </template>
  </div>
  <aside class="vl-aside">
   <div class="vl-caption">{{method.id}} · {{t('诊断集','Diagnostic set','Jeu diagnostique')}}</div>
   <template v-if="map==='impact'&&method.impact">
    <h3>{{t('压缩对预测的影响','Impact of compression','Effet de la compression')}}</h3>
    <div class="vl-metrics">
     <div><small>{{t('平均相对误差','Mean relative error','Erreur relative moyenne')}}</small><b class="accent">{{percent(method.impact.residual_mean,2)}}</b></div>
     <div><small>{{t('平均概率总变差','Mean TV','TV moyenne')}}</small><b>{{percent(method.impact.tv_mean,3)}}</b></div>
    </div>
    <dl class="vl-meta">
     <dt>TV · P95</dt><dd>{{percent(method.impact.tv_p95,3)}}</dd>
     <dt>{{t('新增错分','New errors','Nouvelles erreurs')}}</dt><dd>{{method.impact.new_errors}}</dd>
     <dt>{{t('已纠正','Corrected','Corrigés')}}</dt><dd>{{method.impact.repaired}}</dd>
    </dl>
    <div class="vl-part">
     <h3>{{t('读图说明','How to read','Lecture')}}</h3>
     <p>{{t('重建误差是中心化向量的残差长度除以原长度。总变差 TV 是各类概率差绝对值之和的一半。','Relative error divides the residual norm by the centered norm. TV is half the sum of absolute changes in class probabilities.','L’erreur relative divise la norme résiduelle par la norme centrée. TV est la demi-somme des écarts absolus de probabilité.')}}</p>
     <p>{{t('右侧统计覆盖全部诊断样本。','This panel covers the full diagnostic set.','Ce panneau couvre tout le jeu diagnostique.')}}</p>
     <button class="vl-link" @click="$emit('inspect',data.probabilities.samples[method.impact.tv.indexOf(Math.max(...method.impact.tv))].id)">{{t('查看图中概率变化最大样本 →','See largest shift in plot →','Voir le plus grand écart →')}}</button>
    </div>
   </template>
   <template v-else>
   <h3>{{t('变换保留了什么？','What was retained?','Que reste-t-il ?')}}</h3>
   <Article :content="method.operation"/>
   <div class="vl-metrics">
    <div><small>{{t('能量保留率','Energy retained','Énergie retenue')}}</small><b class="accent">{{percent(method.energy)}}</b></div>
    <div><small>{{t('变换后准确率','Final accuracy','Précision finale')}}</small><b>{{percent(method.accuracy)}}</b></div>
   </div>
   <dl class="vl-meta">
    <dt>{{t('准确率变化','Accuracy change','Écart de précision')}}</dt><dd>{{delta>0?'+':''}}{{delta.toFixed(2)}} pp</dd>
    <dt>{{t('预测改变','Prediction changes','Changements')}}</dt><dd>{{method.changed}} {{t('例','cases','cas')}}</dd>
   </dl>
   <div class="vl-part" v-if="map==='basis'">
    <div class="select-axis">{{t('观察方向','Select axis','Choisir l’axe')}} <InputNumber :aria-label="t('观察方向','Select axis','Choisir l’axe')" :value="axis" :min="1" :max="size" :precision="0" size="small"
      @change="v=>axis=Math.min(size,Math.max(1,Number(v)||1))"/></div>
    <p v-if="!samples.length" class="vl-note">{{t('当前显示的行中没有非零权重。','All visible weights are zero.','Tous les poids visibles sont nuls.')}}</p>
    <template v-else>
     <p class="vl-note">{{t('按权重绝对值排序','By absolute weight','Par poids absolu')}}</p>
     <div v-for="entry in samples" :key="entry.feature" class="weights">
      <span>{{t('维度','Dimension','Dimension')}} {{entry.feature}}</span>
      <b :class="{negative:entry.value<0}">{{entry.value.toFixed(4)}}</b>
     </div>
    </template>
   </div>
   <div v-else class="vl-part">
    <div class="vl-caption">{{t('怎样读图','Reading the plot','Lecture')}}</div>
    <p v-if="map==='change'">{{t('高亮一个类别，连线显示每个样本从原位置到当前投影的位置。点击样本可以核对分类概率变化。','Highlight a class to see each displacement. Select a sample to compare class probabilities.','Choisissez une classe pour afficher les déplacements et un exemple pour comparer les probabilités.')}}</p>
    <p>{{t('能量保留率比较中心化表征的平方和。它和分类准确率衡量的是两个问题。','Retained energy compares sums of squared centered features. It measures a different property from accuracy.','L’énergie compare les sommes des carrés des représentations centrées. Elle diffère de l’exactitude.')}}</p>
   </div>
   </template>
  </aside>
 </section>
</template>
<style scoped>
.vl-link{margin-top:12px}
.vl-head :deep(.ant-segmented){max-width:100%;overflow:auto}
.vl-head :deep(.ant-segmented-group){width:max-content;max-width:100%}
.vl-head :deep(.ant-segmented-item-label){white-space:pre-line;overflow-wrap:anywhere;line-height:1.42;padding-block:5px}
.matrix-wrap{display:flex;align-items:center;justify-content:center;padding:8px 24px 8px 36px;background:#f8faff;border-radius:12px;border:1px solid #e7edf8;color:#60728d;font-size:12px}
.matrix-main{width:min(100%,520px)}
.matrix-title,.matrix-legend,.select-axis,.weights,.mix{display:flex;align-items:center;justify-content:space-between;gap:10px}
.matrix-title{margin-bottom:8px}
.matrix-legend{margin-top:10px;justify-content:center;font-size:11px}
.matrix-legend i{width:min(160px,50%);height:8px;background:linear-gradient(90deg,#de6633,#fff,#355de3);border:1px solid #becbe029;border-radius:2px}
.matrix-rail{align-self:stretch;display:flex;flex-direction:column;justify-content:space-between;padding:24px 8px 24px 0;position:relative;text-align:right}
.matrix-rail span:first-child{position:absolute;top:50%;transform:translateY(-50%);left:-20px;writing-mode:vertical-rl;letter-spacing:.1em}
.matrix{display:grid;gap:1px;background:white}
.matrix span{min-width:0;cursor:crosshair}
.matrix span.active{box-shadow:inset 1.5px 0 #365ddc,inset -1.5px 0 #365ddc}
.matrix span:hover{outline:1px solid #1b2e4c}
.select-axis{margin-bottom:10px}
.select-axis :deep(.ant-input-number){width:70px}
.weights{margin-top:7px;color:#627694;font-size:13px}
.weights b{color:#355de3;font-weight:500}
.weights b.negative{color:#c06237}
.mix{font-size:13px;color:var(--vl-indigo);gap:12px;margin-top:7px}
.mix .ant-slider{flex:1}
</style>
