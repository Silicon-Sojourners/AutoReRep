<script setup lang="ts">
import Article from '../components/Article.vue'
import {computed,ref} from 'vue'
import {Button,Select,Tooltip,Drawer,Tag} from 'ant-design-vue'
import {ArrowRightOutlined,CodeOutlined,LeftOutlined,RightOutlined} from '@ant-design/icons-vue'
import {t} from '../i18n'
import {number,percent,layerName,type Layer,type VisualData} from './model'
import {activation} from './space'
const props=defineProps<{data:VisualData,layer:Layer,sampleId?:number}>()
const emit=defineEmits<{select:[id:string],inspect:[],choose:[id:number]}>()
const expose=ref(false)
const samples=computed(()=>props.data.probabilities.samples)
const options=computed(()=>samples.value.map(s=>({label:'#'+s.id,value:s.id})))
const row=computed(()=>Math.max(0,samples.value.findIndex(s=>s.id===props.sampleId)))
const sample=computed(()=>samples.value[row.value])
// Keep all layers aligned on the same page of 16 diagnostic examples.
const nonNegative=computed(()=>signal.value?.every(s=>s.value>=0))
const start=computed(()=>Math.floor(row.value/16)*16)
const matrix=computed(()=>props.data.layers.map(layer=>{
 const values=layer.space?.values.slice(start.value,start.value+16)??[]
 const peak=Math.max(0,...values.flat().map(Math.abs))
 return {layer,peak,values}
}))
const signal=computed(()=>{
 const space=props.layer.space
 if(!space)return
 const vector=space.values[row.value]
 const limit=Math.max(...vector.map(Math.abs))||1
 return vector.map((value,i)=>({id:space.channels[i]+1,value,height:100*Math.abs(value)/limit}))
})
function step(delta:number){
 const n=samples.value.length
 emit('choose',samples.value[(row.value+delta+n)%n].id)
}
function pick(layer:Layer,i:number){
 emit('select',layer.id)
 emit('choose',samples.value[start.value+i].id)
}
const modelSource=computed(()=>({imported:t('导入参数','Imported','Importé'),trained:t('本机拟合','Local fit','Ajustement local'),embedded:t('外部表征','Features','Représentation')}))
const lossLine=computed(()=>{
 const series=props.data.loss
 const min=Math.min(...series), max=Math.max(...series)
 return series.map((v,i)=>[i*200/Math.max(1,series.length-1),36-32*(v-min)/(max-min||1)].join(',')).join(' ')
})
</script>
<template>
 <section class="vl-stage">
  <div class="vl-display">
   <div class="vl-head">
    <div>
     <h3>{{t('前向传播','Forward pass','Propagation avant')}}</h3>
     <div class="intro">
      <span>{{modelSource[data.card.model_source]}}</span><b>{{data.card.model}}</b>
      <Button type="link" size="small" v-if="data.card.code" @click="expose=true"><CodeOutlined/>{{t('查看代码结构','View code structure','Structure du code')}}</Button>
     </div>
    </div>
    <div class="vl-actions">
     <span>{{t('样本','Sample','Exemple')}}</span>
     <Select :aria-label="t('前向样本','Forward sample','Exemple actif')" :value="sample.id" :options="options" show-search option-filter-prop="label" @change="v=>emit('choose',Number(v))"/>
     <Button type="text" :aria-label="t('上一个样本','Previous sample','Exemple précédent')" @click="step(-1)"><LeftOutlined/></Button>
     <Button type="text" :aria-label="t('下一个样本','Next sample','Exemple suivant')" @click="step(1)"><RightOutlined/></Button>
    </div>
   </div>
   <div class="net">
    <div class="net-canvas" :style="{'--count':matrix.length}">
     <template v-for="({layer:part,values,peak},index) in matrix" :key="part.id">
      <svg v-if="index" class="arrow" viewBox="0 0 30 22" aria-hidden="true">
       <path d="M2 11H26M19 4L26 11L19 18" fill="none" stroke="currentColor" stroke-width="4.6" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      <button type="button" class="block" :aria-pressed="part.id===layer.id" :aria-label="layerName(part)+' · '+part.dim+' D'" @click="emit('select',part.id)">
       <Tooltip :title="layerName(part)+' · '+part.operation"><strong>{{layerName(part).replace(' (','\n(')}}</strong></Tooltip>
       <span class="shape">{{number(data.card.splits.diagnostic)}} × {{number(part.dim)}}</span>
       <svg v-if="values.length" viewBox="0 0 100 128" preserveAspectRatio="none" aria-hidden="true" class="tiles">
        <g v-for="(vector,i) in values" :key="i" :transform="'translate(0 '+i*128/values.length+')'" @click.stop="pick(part,i)">
         <rect x="0" y="0" width="100" :height="128/values.length" fill="#fff"/>
         <rect v-for="(v,j) in vector" :key="j" :x="100*j/vector.length+.22" :y=".22"
          :width="100/vector.length-.44" :height="128/values.length-.44" :fill="activation(v,peak)">
          <title>#{{samples[start+i].id}} · {{t('通道','Channel','Canal')}} {{part.space!.channels[j]+1}} · {{number(v)}}</title>
         </rect>
         <rect v-if="row===start+i" x=".9" y=".5" :width="98.2" :height="128/values.length-1" stroke="#0d274b" vector-effect="non-scaling-stroke" stroke-width="2.1" fill="none" pointer-events="none"/>
        </g>
       </svg>
       <span class="op" :title="part.operation">{{part.operation}}</span>
      </button>
     </template>
    </div>
   </div>
   <div class="matrix-key" v-if="signal">
    <span><i/>{{t('负值','Negative','Négatif')}}</span><span>{{t('正值','Positive','Positif')}}<i/></span>
    <small>{{t('每层最多显示 16 行 × 16 列，独立着色。点击行切换样本。','Up to 16 × 16 cells per layer. Pick a row to follow a sample.','Jusqu’à 16 × 16 cases par couche. Choisissez une ligne.')}}</small>
   </div>
   <div class="signal" v-if="signal">
    <header>
     <b>{{layerName(layer)}} · #{{sample.id}}</b>
     <span>{{t('实际','True','Réel')}} {{data.labels[sample.actual]}}　{{t('原始预测','Prediction','Prédiction')}} {{data.labels[sample.predicted]}} · {{percent(sample.probabilities[sample.predicted],2)}}</span>
    </header>
    <div class="bars" :class="{unsigned:nonNegative}">
     <div class="column" v-for="s in signal" :key="s.id">
      <Tooltip :title="t('通道','Channel','Canal')+' '+s.id+' · '+number(s.value)">
       <div class="stem"><i :class="{neg:s.value<0}" :style="{height:s.height*(nonNegative?.93:.48)+'%'}"/></div>
      </Tooltip>
      <small>{{s.id}}</small>
     </div>
    </div>
    <p>{{layer.dim>16?t('拟合方差最大的 16 个通道，按方差从高到低排列。','Top 16 channels by fit variance, in descending order.','Les 16 canaux de plus grande variance, par ordre décroissant.'):t('横轴为通道编号。','Channel IDs on the horizontal axis.','Abscisse par numéro de canal.')}} {{t('柱高为当前样本的绝对响应。','Bar height follows magnitude.','La hauteur indique la valeur absolue.')}}</p>
   </div>
  </div>
  <aside class="vl-aside">
   <div class="vl-caption">{{t('当前选层','Selected layer','Couche sélectionnée')}} · {{layer.id}}</div>
   <h3>{{layerName(layer)}}<Tag v-if="data.card.site===layer.id" color="geekblue" :bordered="false">{{t('研究位置','Study site','Site étudié')}}</Tag></h3>
   <Article :content="layer.operation"/>
   <div class="vl-metrics">
    <div><small>{{t('输入维度','Input','Entrée')}}</small><b>{{number(layer.input_dim)}}</b></div>
    <div><small>{{t('输出维度','Output','Sortie')}}</small><b class="accent">{{number(layer.dim)}}</b></div>
   </div>
   <dl class="vl-meta">
    <dt>{{t('参数数量','Parameters','Paramètres')}}</dt><dd>{{number(layer.parameters)}}</dd>
    <dt>{{t('诊断张量','Diagnostic tensor','Tenseur diagnostique')}}</dt><dd>{{number(data.card.splits.diagnostic)}} × {{number(layer.dim)}}</dd>
    <dt>{{t('零值占比','Zeros','Zéros')}}</dt><dd>{{percent(layer.zero_rate)}}</dd>
   </dl>
   <button type="button" class="vl-link inspect" @click="emit('inspect')">{{t('查看这层的样本分布','Explore this layer','Explorer cette couche')}} <ArrowRightOutlined/></button>
   <div class="vl-part">
    <div class="vl-caption">{{t('整个模型','Model totals','Modèle complet')}}</div>
    <dl class="vl-meta"><dt>{{t('参数总量','Parameters','Paramètres')}}</dt><dd>{{number(data.card.parameters)}}</dd>
     <template v-if="data.loss?.length"><dt>{{t('训练损失','Training loss','Perte')}}</dt><dd>{{number(data.loss[0])}} → {{number(data.loss.at(-1)!)}}</dd></template>
     <template v-else><dt>{{t('输出类别','Classes','Classes')}}</dt><dd>{{number(data.card.n_classes)}}</dd></template>
    </dl>
    <svg v-if="data.loss?.length>1" viewBox="0 0 200 40" class="spark" preserveAspectRatio="none"
      role="img" :aria-label="t('训练损失','Training loss','Perte d’entraînement')+' · n = '+data.loss.length">
     <polygon :points="'0,40 '+lossLine+' 200,40'" fill="var(--soft)"/>
     <polyline :points="lossLine" fill="none" stroke="var(--accent)" stroke-width="2.8" vector-effect="non-scaling-stroke"/>
    </svg>
   </div>
  </aside>
 </section>
 <Drawer v-if="expose&&data.card.code" open :title="t('代码结构','Code structure','Structure du code')" :width="480" @close="expose=false">
  <Tag :color="data.card.code.matched?'cyan':'geekblue'">{{data.card.code.matched?t('结构匹配','Matched','Correspondance'):t('未确认匹配','Unconfirmed','Non confirmé')}}</Tag>
  <Article class="code-copy" :content="data.card.code.summary"/>
  <div v-for="(items,key) in {[t('来源文件','Source files','Fichiers sources')]:data.card.code.files,[t('声明的层','Layer declarations','Couches déclarées')]:data.card.code.layers,[t('符号','Symbols','Symboles')]:data.card.code.symbols}" :key="key">
   <h4 v-if="items?.length">{{key}}</h4>
   <div v-for="item in items" :key="item" class="code-row">{{item}}</div>
  </div>
  <p class="code-copy">{{t('这里只解析代码结构。导入的源文件不会在本机执行。','This view inspects structure only and never runs imported source files.','Cette vue lit la structure sans exécuter les sources.')}}</p>
 </Drawer>
</template>

<style scoped>
.vl-actions,.intro,.matrix-key,.matrix-key span,.signal header{display:flex;align-items:center;flex-wrap:wrap}
.vl-actions,.intro{font-size:13px;color:var(--muted);gap:7px}
.vl-actions .ant-select{width:106px}
.vl-actions .ant-btn{padding:0;width:24px}
.intro{margin-top:5px}
.intro b{font-weight:500;color:#435976;overflow-wrap:anywhere}
.net{overflow:auto;padding:2px}
.net-canvas{display:flex;align-items:center;gap:clamp(3px,.45vw,10px);min-width:calc(var(--count)*96px - 20px)}
.block{flex:1;min-width:0;text-align:left;padding:12px clamp(6px,.7vw,12px);border:1px solid #dfe6f1;border-radius:10px;background:#fff}
.block[aria-pressed=true]{background:var(--soft);border-color:var(--accent);box-shadow:inset 0 0 0 1px var(--accent)}
.block:hover{border-color:var(--accent)}
.block strong,.block span{font-size:13px;line-height:1.65;display:block;white-space:nowrap;text-overflow:ellipsis;overflow:hidden;color:#294262}
.block[aria-pressed=true] strong{color:var(--accent)}
[data-dual=true] .block strong{white-space:pre-line;height:3.2em;line-height:1.5;font-size:12px}
.block .shape{font-size:12px;color:#637896}
.block .op{font:13px/20px Consolas,monospace;color:#536989;text-align:center}
.arrow{width:clamp(16px,1.8vw,30px);flex:none;color:#6988b8}
.tiles{display:block;width:100%;height:clamp(112px,15vh,164px);margin:11px 0}
.tiles g:hover{filter:brightness(.92)}
.matrix-key{gap:12px;color:#58708f;font-size:12px;margin:12px 0 18px}
.matrix-key span{gap:5px}
.matrix-key i{width:11px;height:11px;background:#ef7839;border-radius:2px}
.matrix-key span+span i{background:#1854ca;order:-1}
.matrix-key small{margin-left:auto;font-size:12px}
.signal{padding:12px 18px;border:1px solid var(--line);border-radius:10px;color:#677b99;font-size:12px}
.signal header{justify-content:space-between;gap:6px;overflow-wrap:anywhere}
.signal b{color:#2d486e;font-size:13px;font-weight:600}
.bars{display:flex;margin:8px 0}
.column{flex:1;text-align:center}
.column small{font-size:11px}
.stem{position:relative;height:74px;display:flex;justify-content:center;align-items:center}
.stem:before{content:'';width:100%;height:1.5px;background:#c7d6ed}
.stem i{position:absolute;width:min(55%,30px);bottom:50%;background:#3268da;border-radius:3px 3px 0 0}
.unsigned .stem:before{position:absolute;bottom:0}
.unsigned .stem i{bottom:0}
.stem i.neg{top:50%;background:#e87738;border-radius:0 0 3px 3px}
.column:hover{background:#f5f8fe}
.inspect{margin-top:20px}
.spark{width:100%;height:48px;margin-top:10px}
.code-copy{color:#536985;line-height:1.85;margin:16px 0}
.code-row{overflow-wrap:anywhere;font:13px/1.75 Consolas,monospace;color:#445a7b}
@container lab (max-width:995px){
 .block{padding-inline:5px}
 .block strong,.block .op{font-size:12px}
 .block .shape{font-size:11px}
 .arrow{width:20px}
 .net-canvas{gap:4px}
}
</style>
