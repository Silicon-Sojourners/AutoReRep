<script setup lang="ts">
import {computed,onBeforeUnmount,onMounted,ref,shallowRef} from 'vue'
import {Alert,Button,Modal,Pagination,Segmented,Spin} from 'ant-design-vue'
import {ExpandOutlined,LockOutlined,PictureOutlined} from '@ant-design/icons-vue'
import {errorText} from '../api'
import {t} from '../i18n'
import {projectTitle} from './catalog'
import {measure} from '../lab/model'
import {projects,type Study} from './model'
import {batchName,columns,displayedSample,inputColumn,isImage,maskDifference,psnr,viewKind,type SampleRow,type SampleBatch,type PixelMode} from './samples'
import SampleFrame from './SampleFrame.vue'
import SamplePixels from './SamplePixels.vue'
import SampleSeries from './SampleSeries.vue'
import SampleValues from './SampleValues.vue'
import SampleClasses from './SampleClasses.vue'

const props=defineProps<{study:Study,evaluation:SampleBatch,embedded?:boolean}>()
const open=ref(false),loading=ref(false),error=ref(''),index=ref(0)
const record=shallowRef<SampleRow>()
const pair=ref(0)
const sample=computed(()=>record.value&&displayedSample(record.value,pair.value))
const thumbnails=computed(()=>record.value?.thumbnails?.map(item=>({...item,values:item.pixels.map(v=>v/255)}))??[])
const group=ref('main')
const imageGroups=computed(()=>[
 {value:'main',label:t('方法对比','Methods','Méthodes')},
 {value:'controls',label:t('确认与对照','Confirmation & controls','Confirmation et témoins')}
])
const pairs=computed(()=>Array.from({length:record.value?.control_count??1},(_,value)=>({value,label:t('对照组','Control pair','Paire')+' '+(value+1)})))
const measureName=computed(()=>measure(({neg_log_loss:'log_loss',neg_mae:'mae',neg_mse:'mse'} as Record<string,string>)[props.evaluation.metric]??props.evaluation.metric))
const enlarged=ref(''),mode=ref<'mask'|'probability'>('mask')
const kind=computed(()=>sample.value&&viewKind(sample.value))
const masks=computed(()=>sample.value&&kind.value==='images'&&maskDifference(sample.value))
const imagePanels=computed(()=>{
 const row=sample.value
 if(!row||kind.value!=='images')return []
 const input=isImage(row.input_shape,row.input)?[{...inputColumn(row),shape:row.input_shape,mode:'image' as PixelMode}]:[]
 const display:PixelMode=row.metric==='miou'?mode.value:'image'
 const panels=[...input,...columns(row).map(a=>({...a,shape:row.shape,mode:display}))]
 if(masks.value)panels.push({key:'error',label:t('像素对照','Pixel agreement','Concordance'),values:masks.value.values,shape:[3,...row.shape.slice(-2)],mode:'image',color:'#8063d9'})
 const ordered=props.evaluation.stage==='probe'&&row.metric==='psnr'
   ?(group.value==='main'?['input','specialist','baseline','truth']:['confirmation','control','control_reference','truth']).flatMap(k=>panels.filter(a=>a.key===k))
   :panels
 return ordered.map(a=>({...a,psnr:row.metric==='psnr'&&a.key!=='truth'?psnr(a.values,row.truth):undefined}))
})
const selected=computed(()=>imagePanels.value.find(p=>p.key===enlarged.value))
const modes=computed(()=>[
 {value:'mask',label:t('二值蒙版','Binary mask','Masque binaire')},
 {value:'probability',label:t('前景概率','Foreground probability','Probabilité de premier plan')}
])
const formatShape=(shape:number[])=>shape.length?shape.join(' × '):t('标量','Scalar','Scalaire')
let revision=0
function close(){
 ++revision
 open.value=false
 enlarged.value=''
 record.value=undefined
}
onBeforeUnmount(close)
onMounted(()=>{if(props.embedded)show(0,true)})
async function show(i:number,initial=false):Promise<void>{
 const ticket=++revision
 open.value=true
 loading.value=true
 error.value=''
 index.value=i
 try{
  const data=await projects.sample(props.study.id,props.evaluation.id,i)
  if(ticket!==revision)return
  if(data.index!==i||data.metric!==props.evaluation.metric||data.total!==props.evaluation.n||data.total<=i)
   throw new Error(t('样本和当前评测不一致。','Sample does not match this evaluation.','L’exemple ne correspond pas à cette évaluation.'))
  displayedSample(data,pair.value)
  if(initial&&data.metric==='psnr'&&data.thumbnails?.length){
   // Use input brightness alone. Never rank by method, target, or gain.
   const visible=data.thumbnails.find(item=>item.pixels.some(v=>v>=48))
   if(visible&&visible.index!==i)return await show(visible.index)
  }
  record.value=data
 }catch(e){
  if(ticket!==revision)return
  record.value=undefined
  error.value=errorText(e)
 }finally{
  if(ticket===revision)loading.value=false
 }
}
</script>
<template>
 <Button v-if="!embedded" class="sample-trigger" @click="show(0)"><PictureOutlined/>{{t('样本对照','Compare samples','Comparer les exemples')}}</Button>
 <SampleFrame :open="open" :embedded="embedded" @close="close">
  <template #title>
   <div class="row sample-title">
    {{t('样本对照','Compare samples','Comparer les exemples')}}
    <span>{{evaluation.id}} · {{batchName(evaluation)}}</span>
   </div>
  </template>
  <div class="sample-replay">
   <header class="row">
    <div class="identity">
     <h3>{{study.project.dataset||projectTitle(study)}}</h3>
     <span v-if="evaluation.id==='F1'&&study.benchmark?.seed_review" class="sample-seed">{{t('开发种子','Development seed','Graine de développement')}} {{study.benchmark.seed}}</span>
     <span><template v-if="!embedded">{{projectTitle(study)}} · </template>{{measureName}} · {{evaluation.stage==='probe'?t('主方法与竞争方法','Primary method vs rival','Méthode principale et concurrente'):batchName(evaluation)}}</span>
    </div>
    <div class="grow"/>
    <Segmented v-if="kind==='images'&&sample?.metric==='psnr'&&evaluation.stage==='probe'" v-model:value="group" :options="imageGroups"/>
    <Segmented v-if="pairs.length>1" v-model:value="pair" :options="pairs"/>
    <div class="row pagination">
     <b>{{t('样本','Sample','Exemple')}}</b>
     <Pagination simple :current="index+1" :total="sample?.total??evaluation.n" :page-size="1" :show-size-changer="false" :disabled="loading" @change="page=>show(page-1)"/>
    </div>
   </header>
   <Alert v-if="error" type="error" :message="error" show-icon>
    <template #action><Button size="small" @click="show(index)">{{t('重试','Retry','Réessayer')}}</Button></template>
   </Alert>
   <Spin v-else :spinning="loading">
    <article v-if="sample" :class="{loading}">
     <p v-if="evaluation.stage==='fit'" class="fit-label">{{t('原始权重在拟合集上的输出，仅供检查模型行为。未进入独立评测。','Original weights on fit data for inspection only. No independent evaluation.','Sorties du modèle original sur le jeu d’ajustement. Aucune évaluation indépendante.')}}</p>
     <nav v-if="thumbnails.length" class="sample-strip" :aria-label="t('输入缩略图','Input thumbnails','Aperçus des entrées')">
      <button v-for="p in thumbnails" :key="p.index" :aria-pressed="p.index===index" :disabled="loading" @click="show(p.index)">
       <SamplePixels :shape="p.shape" :values="p.values" mode="image" :label="t('样本','Sample','Exemple')+' '+(p.index+1)"/>
       <span>{{p.index+1}}</span>
      </button>
     </nav>
     <SampleSeries v-if="kind==='series'" :row="sample"/>
     <template v-else-if="kind==='classes'">
      <SampleClasses :row="sample"/>
      <details>
       <summary>{{t('全部类别概率','All class probabilities','Toutes les probabilités')}} · {{sample.arms.specialist?.length??sample.arms.candidate?.length??sample.arms.baseline?.length}}</summary>
       <SampleValues :key="sample.index" :row="sample" mode="classes"/>
      </details>
     </template>
     <template v-else-if="kind==='images'">
      <div class="row masks" v-if="sample.metric==='miou'">
       <Segmented v-model:value="mode" :options="modes"/>
       <div class="grow"/>
       <span v-if="mode==='mask'">{{t('前景','Foreground','Premier plan')}} ≥ 0.5</span>
       <div class="row">0 <i class="ramp" :class="{binary:mode==='mask'}"/> 1</div>
      </div>
      <div class="images" :class="{quad:imagePanels.length===4}">
       <button v-for="p in imagePanels" :key="p.key" :class="{featured:p.key===(evaluation.stage==='fit'?'baseline':'specialist')}" @click="enlarged=p.key">
        <SamplePixels :values="p.values" :mode="p.mode" :shape="p.shape" :label="p.label"/>
        <span class="row"><i :style="{background:p.color}"/>{{p.label}}<div class="grow"/><strong v-if="p.psnr!=null">{{p.psnr.toFixed(2)}} dB</strong><ExpandOutlined/></span>
       </button>
      </div>
      <div class="mask-key" v-if="masks">
       <b>{{sample.arms.specialist?t('主方法','Primary method','Méthode principale'):sample.arms.candidate?t('候选方案','Candidate','Candidat'):t('原模型','Original','Modèle initial')}} · {{t('单张前景 Dice','Image foreground Dice','Dice au premier plan')}} (≥ 0.5) {{masks.dice==null?'—':(masks.dice*100).toFixed(2)+'%'}}</b>
       <span><i style="background:#29cfb0"/>{{t('重合','Overlap','Intersection')}} {{masks.tp}}</span>
       <span><i style="background:#8f78f2"/>{{t('多分','Extra','En trop')}} {{masks.fp}}</span>
       <span><i style="background:#388ffa"/>{{t('漏分','Missed','Manqués')}} {{masks.fn}}</span>
      </div>
      <p v-if="sample.metric==='psnr'">{{t('本张图像的 PSNR 越高，像素误差越小。各图使用相同的 0–1 量程，点击可放大。','Higher PSNR means lower pixel error on this image. Same 0–1 scale. Click to enlarge.','Un PSNR élevé indique moins d’erreurs sur cette image. Échelle commune de 0 à 1. Cliquez pour agrandir.')}}</p>
      <Modal v-if="selected" open :width="'min(1080px,88vw)'" :footer="null" centered @cancel="enlarged=''">
       <template #title>{{selected.label}} · {{formatShape(selected.shape)}}</template>
       <SamplePixels class="full" :values="selected.values" :mode="selected.mode" :shape="selected.shape" :label="selected.label"/>
      </Modal>
     </template>
     <SampleValues v-else :row="sample" mode="raw"/>
     <details v-if="kind==='series'||kind==='images'">
      <summary>{{t('真值与预测数值','Truth & prediction values','Valeurs cibles et prédites')}} · {{formatShape(sample.shape)}}</summary>
      <SampleValues :row="sample" mode="raw"/>
     </details>
     <details v-if="record?.input.length">
      <summary>{{t('输入数值','Input values','Valeurs d’entrée')}} · {{formatShape(record.input_shape)}}</summary>
      <SampleValues :row="record" mode="input"/>
     </details>
    </article>
    <div v-else class="waiting"/>
   </Spin>
  </div>
  <template #footer>
   <div class="row privacy">
    <LockOutlined/><span v-if="evaluation.stage==='fit'">{{t('拟合集回放，仅供研究。不能据此判断泛化表现。','Fit data for research only. Generalization has not been measured here.','Données d’ajustement. La généralisation n’est pas mesurée ici.')}}</span>
    <span v-else>{{t('本机回放已评分的样本。单例仅供观察，完整结论见批次结果。','Local replay of scored samples. See batch results for conclusions.','Exemples évalués en local. Consultez les résultats du lot pour les conclusions.')}}</span>
   </div>
  </template>
 </SampleFrame>
</template>
<style scoped>
.sample-trigger,.sample-trigger .anticon{color:var(--accent)!important}
.sample-title,.sample-replay .row{flex-wrap:wrap}
.sample-title span{display:inline-block;padding:3px 9px;border-radius:5px;background:var(--soft);color:var(--tint);font-weight:550;font-size:13px}
.sample-replay{font-variant-numeric:tabular-nums;color:var(--text)}
.sample-replay header{border-bottom:1px solid var(--line);padding-bottom:16px;margin-bottom:19px}
.identity{min-width:0}
.identity h3{margin-bottom:3px}
.identity span,.privacy,.sample-replay p{color:var(--muted);font-size:13px;overflow-wrap:anywhere}
.pagination{padding:6px 9px 6px 14px;border:1px solid var(--line);border-radius:8px;background:#f9fbfe}
.pagination b{font-size:13px;font-weight:550;color:var(--text)}
.pagination :deep(input){width:74px}
.sample-replay .loading{visibility:hidden}
.identity .sample-seed{display:inline-block;font-size:12px;font-weight:550;color:var(--tint);margin-right:10px;padding:2px 6px;border-radius:4px;background:var(--soft)}
.waiting{height:240px}
.sample-strip{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:17px}
.sample-strip button{background:var(--canvas);border:1px solid var(--line);padding:3px 9px 3px 3px;display:flex;align-items:center;gap:7px;border-radius:8px;min-width:0;color:var(--muted);font-size:12px}
.sample-strip button:hover,.sample-strip button[aria-pressed=true]{border-color:var(--accent);background:var(--soft);color:var(--accent)}
.sample-strip button[aria-pressed=true]{box-shadow:inset 0 0 0 1px var(--accent);font-weight:600}
.sample-strip canvas{width:43px;height:43px;border-radius:5px}
.images{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
.images.quad{grid-template-columns:repeat(4,minmax(0,1fr))}
.images.quad canvas{height:auto;aspect-ratio:1}
.images strong{color:var(--ink);font-size:14px;font-weight:600}
.images.quad button.featured{border-color:#b6d3f4;background:#f6faff}
.images button{border-radius:10px;padding:9px 9px 0;border:1px solid var(--line)}
.images button:hover{border-color:var(--accent);background:var(--canvas)}
.images canvas{width:100%;height:clamp(150px,24vh,335px);background:#f4f7fb}
.images span.row{gap:7px;color:var(--text);font-size:13px;font-weight:550;padding:9px 4px}
.images span.row i{width:9px;height:9px;border-radius:50%}
.images .anticon{color:var(--muted)}
.full{width:100%;height:76vh;background:#f4f7fb}
.masks{margin-bottom:16px;font-size:13px}
.ramp{width:98px;height:10px;border-radius:3px;background:linear-gradient(90deg,#142842,#38dfc5)}
.ramp.binary{background:linear-gradient(90deg,#142842 50%,#38dfc5 50%)}
.sample-replay p{margin-top:10px}
.sample-replay .fit-label{margin:-6px 0 14px}
.mask-key,.mask-key span{display:flex;align-items:center;gap:6px}
.mask-key{flex-wrap:wrap;gap:20px;font-size:13px;margin:14px 0}
.mask-key i{width:10px;height:10px;border-radius:3px}
.sample-replay details{margin-top:16px;padding-top:12px;border-top:1px solid var(--line)}
.sample-replay summary{cursor:pointer;font-size:13px;color:var(--text)}
.sample-replay details[open] summary{margin-bottom:11px}
.privacy{padding:7px 4px;line-height:1.65}
.privacy .anticon{font-size:15px;color:var(--accent)}
</style>
