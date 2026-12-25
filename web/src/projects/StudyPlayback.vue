<script setup lang="ts">
import {computed,nextTick,onBeforeUnmount,ref,watch} from 'vue'
import {Button,Modal,Segmented,Select,Slider} from 'ant-design-vue'
import {ArrowRightOutlined,HistoryOutlined,PauseOutlined,CaretRightOutlined,StepBackwardOutlined,StepForwardOutlined} from '@ant-design/icons-vue'
import Article from '../components/Article.vue'
import StudyContext from './StudyContext.vue'
import {timestamp} from '../format'
import {measure} from '../lab/model'
import {t} from '../i18n'
import {sections} from './actions'
import {replayJournal,milestones,replayPosition} from './playback'
import {localized} from './catalog'
import type {Study} from './model'
import {chosenStep,decisionFor,verdictText} from './hub'
import {bounds,change,effect,measured} from './studyResults'

const props=defineProps<{study:Study}>()
const emit=defineEmits<{visit:[tab:string,id?:string]}>()
const open=ref(false),playing=ref(false),cursor=ref(0),speed=ref(5),mode=ref('key')
const rail=ref<HTMLElement>()
const panel=ref<HTMLElement>()
const journal=computed(()=>replayJournal(props.study))
const retries=computed(()=>journal.value.filter(row=>row.retry))
const entries=computed(()=>mode.value==='all'?journal.value:milestones(journal.value))
const item=computed(()=>entries.value[cursor.value]??entries.value[0])
const body=computed(()=>sections(item.value))
const b=computed(()=>props.study.study_results)
const trial=computed(()=>b.value?.trials.find(r=>r.id===item.value.node))
const decision=computed(()=>{
 const row=item.value
 if(row.tool!=='hub_decision'||row.retry)return
 // A switch is logged on the destination hypothesis. Its cause is the last
 // successful measurement before that event, never a later trial on that H.
 const trial=journal.value.findLast(e=>e.i<row.i&&!e.retry&&e.tool==='measure_candidate')
 return decisionFor(props.study,row.node)??decisionFor(props.study,trial?.node)
})
const reading=computed(()=>item.value.retry?undefined:item.value.tool==='measure_candidate'?trial.value?.result:
 ['evaluate_target','publish_review','verify_implementation'].includes(item.value.tool)?b.value?.final:undefined)
const report=computed(()=>{
 const e=item.value
 if(e.retry)return ''
 if(e.tool==='start')return props.study.goal
 if(e.tool==='evaluate_target')return ''
 if(e.tool==='publish_review'){
  const review=b.value?.implementation_review
  if(!review)return localized(props.study)
  const prior=localized({executive_summary:review.original_summary,summary:review.original_review})
  return t('初次解读，后续已复核。','First interpretation, subsequently checked.','Lecture initiale vérifiée ensuite.')+'\n\n'+prior
 }
 if(e.tool==='verify_implementation')return localized(props.study)
 if(e.tool==='ground')return props.study.grounding?.observations.filter(o=>!o.observation_type).map(o=>'**'+o.id+' · '+o.title+'**\n\n'+o.finding).join('\n\n')
 if(e.tool==='measure_candidate'&&trial.value)return '**'+trial.value.title+'**'
 if(decision.value){
  const d=decision.value
  return ['**'+d.evidence+' · '+verdictText(d)+'**',d.reason,'**'+d.id+' · '+chosenStep(d)+'**',d.rationale].filter(Boolean).join('\n\n')
 }
 try{
  const args=JSON.parse(body.value.input??'{}')
  if(e.tool==='hypothesize')return args.hypotheses.map((h:{claim:string,prediction:string},i:number)=>
    '**'+(i===args.choose_index?'✓  ':'')+h.claim+'**\n\n'+h.prediction).join('\n\n')
  if(e.tool==='design_experiment')return [args.derivation,args.rival,args.falsifier].join('\n\n')
  if(e.tool==='interpret_trial')return [args.analysis,args.next_step].join('\n\n')
  if(e.tool==='hub_decision')return [args.choice,args.target,args.rationale].filter(Boolean).join('\n\n')
  if(e.tool==='freeze_selection')return ['**'+args.selected+'**',args.rationale,args.forecast].join('\n\n')
  if(e.tool==='search_units')return args.queries.map((s:string)=>'• '+s).join('\n\n')
  if(e.tool==='read_units')return JSON.parse(body.value.output).map((r:Record<string,string>)=>
   '**'+r.unit_id+' · '+r.method_id+'**\n\n'+[r.unit_title,r.method_title,r.operator].filter(Boolean).join(' — ')).join('\n\n')
 }catch{ /* Truncated journal entries remain accessible below. */ }
 return ''
})
const last=computed(()=>entries.value.length-1)
const expanded=ref(false)
const longReview=computed(()=>['publish_review','verify_implementation'].includes(item.value.tool)&&(report.value?.length??0)>280)
let timer:ReturnType<typeof setTimeout>|undefined
function reset(){playing.value=false;cursor.value=0;mode.value='key';open.value=true}
function showRetries(){
 const next=retries.value.find(row=>row.i>item.value.i)??retries.value[0]
 if(next){mode.value='all';seek(next.i)}
}
function seek(n:number){playing.value=false;cursor.value=Math.min(last.value,Math.max(0,n))}
function toggle(){
 if(!playing.value&&cursor.value===last.value)cursor.value=0
 playing.value=!playing.value
}
function jump(tab:string){open.value=false;emit('visit',tab)}
function schedule(){
 clearTimeout(timer)
 if(open.value&&playing.value&&cursor.value<last.value)timer=setTimeout(()=>cursor.value++,speed.value*1000)
 else playing.value=false
}
watch([cursor,speed,playing,open],schedule)
function setMode(value:string|number){
 const position=item.value.i
 mode.value=String(value)
 seek(replayPosition(entries.value,position))
}
watch(()=>props.study.id,()=>{open.value=false;seek(0)})
watch(item,async()=>{
 expanded.value=false
 await nextTick()
 rail.value?.querySelector('[aria-current="step"]')?.scrollIntoView({block:'nearest'})
 if(panel.value)panel.value.scrollTop=0
})
onBeforeUnmount(()=>clearTimeout(timer))
</script>
<template>
 <Button @click="reset"><HistoryOutlined/>{{t('过程回放','Replay','Relecture')}}</Button>
 <Modal v-model:open="open" centered :width="1120" :footer="null" :destroy-on-close="true" @cancel="playing=false">
  <template #title><div class="replay-name"><HistoryOutlined/>{{t('研究回放','Research replay','Relecture de l’étude')}}<span>{{study.title||study.project.title}}</span></div></template>
  <div class="replay-top">
   <Segmented :value="mode" @change="setMode" :options="[{label:t('关键节点','Milestones','Étapes'),value:'key'},{label:t('全部操作','All actions','Toutes les actions')+' · '+study.events.length,value:'all'}]"/>
   <button v-if="retries.length" class="text-link retry-link" @click="showRetries">{{t('查看重试','Review retries','Revoir les essais')}} · {{retries.length}}</button>
   <span>{{t('历史记录 · 不执行实验','Recorded events · no execution','Historique · sans exécution')}} · {{study.model}}</span>
  </div>
  <div class="replay-body">
   <nav ref="rail">
    <button v-for="(row,i) in entries" :key="row.i" :aria-current="i===cursor?'step':undefined" @click="seek(i)">
     <i>{{String(row.i).padStart(2,'0')}}</i><span>{{row.name}}<small>{{row.role}} <template v-if="row.retry"> · {{t('重试','Retry','Nouvel essai')}}</template></small></span>
     <b>{{row.node}}</b>
    </button>
   </nav>
   <section ref="panel" :key="item.i">
    <header><span>{{item.role}}</span><span>{{timestamp(item.at)}}</span></header>
    <h2>{{item.name}} <small v-if="item.node">{{item.node}}</small></h2>
    <template v-if="item.retry">
     <p class="scope">{{t('本次调用失败，未产生研究结论。','This attempt failed and yielded no conclusion.','Cette tentative a échoué et ne permet aucune conclusion.')}}</p>
     <pre v-if="body.output">{{body.output}}</pre>
    </template>
    <template v-if="!item.retry&&item.tool==='verify_implementation'&&b?.implementation_review">
     <pre>{{b.implementation_review.signature}}</pre>
      <Article :content="t(b.implementation_review.note.zh??'',b.implementation_review.note.en??'',b.implementation_review.note.fr??'')"/>
    </template>
    <p v-if="reading&&b" class="scope">{{measure(b.metric)}} {{b.higher?'↑':'↓'}} · {{item.tool==='measure_candidate'?t('训练侧比较','Fit comparison','Comparaison sur apprentissage'):t('冻结后测试','Frozen evaluation','Évaluation après gel')}} · n = {{reading.n}}</p>
    <div v-if="reading&&b" class="values">
     <div><span>{{t('基线','Baseline','Référence')}}</span>{{measured(reading.baseline,b.unit)}}</div>
     <div><span>{{t('干预后','Intervention','Intervention')}}</span>{{measured(reading.candidate,b.unit)}}</div>
     <div><span>{{t('净改善','Gain','Gain')}}</span>{{change(effect(reading,b.higher),b.unit)}}</div>
    </div>
    <p v-if="reading?.interval&&b">95% CI · {{bounds(reading,b.unit)}}</p>
    <div v-if="report" :class="{compact:longReview&&!expanded}"><Article :content="report"/></div>
    <StudyContext v-if="item.i===0" :study="study"/>
    <template v-if="item.tool==='measure_candidate'&&trial&&!item.retry">
     <div v-if="trial.formula" class="formula">
      <Article :content="trial.formula" formula/>
      <details @toggle="playing=false">
       <summary>{{t('公式原文','Original formula','Formule originale')}}</summary>
       <pre>{{trial.formula}}</pre>
      </details>
     </div>
     <Article :content="trial.forecast"/>
    </template>
    <button v-if="longReview" class="text-link" @click="expanded=!expanded;playing=false">{{expanded?t('收起','Collapse','Réduire'):t('展开完整审阅','Read full review','Lire le bilan complet')}}</button>
    <details v-if="item.detail" :open="!report&&!reading&&!item.retry" @click="playing=false">
     <summary>{{t('查看工具输入与输出','Tool input and output','Entrée et sortie')}}</summary>
     <pre v-if="body.input">{{body.input}}</pre>
     <pre v-if="body.output">{{body.output}}</pre>
     <pre v-if="body.metadata">{{body.metadata}}</pre>
     <pre v-if="!body.input&&!body.output">{{item.detail}}</pre>
    </details>
    <div v-if="cursor===last" class="paths">
     <Button @click="jump('hub')">Evidence Hub <ArrowRightOutlined/></Button>
     <Button @click="jump('visual')">{{t('可视化实验室','Visual lab','Visualisation')}} <ArrowRightOutlined/></Button>
     <Button @click="jump('evidence')">{{t('研究结果','Results','Résultats')}} <ArrowRightOutlined/></Button>
    </div>
   </section>
  </div>
  <footer class="controls">
   <Button type="text" :disabled="!cursor" :aria-label="t('上一步','Previous','Précédent')" @click="seek(cursor-1)"><StepBackwardOutlined/></Button>
   <Button type="primary" shape="circle" :aria-label="playing?t('暂停','Pause','Pause'):t('播放','Play','Lecture')" @click="toggle"><PauseOutlined v-if="playing"/><CaretRightOutlined v-else/></Button>
   <Button type="text" :disabled="cursor===last" :aria-label="t('下一步','Next','Suivant')" @click="seek(cursor+1)"><StepForwardOutlined/></Button>
   <Slider :value="cursor" :max="last" :tooltip-open="false" @change="value=>seek(Number(value))"/>
   <span>{{cursor+1}} / {{last+1}}</span>
   <Select v-model:value="speed" :options="[2,5,10].map(n=>({value:n,label:n+t(' 秒 / 步',' s / step',' s / étape')}))"/>
  </footer>
 </Modal>
</template>
<style scoped>
.replay-name,.replay-top,.controls,.paths,header{display:flex;align-items:center;gap:12px}
.replay-name{font-size:17px;padding-right:32px;white-space:nowrap}
.replay-name>span:last-child{overflow:hidden;text-overflow:ellipsis}
.replay-top{flex-wrap:wrap}
.replay-name>span:last-child,.replay-top,header{font-size:13px;font-weight:400;color:var(--muted)}
.replay-top,header{justify-content:space-between}
.replay-top{margin:18px 0 12px}
.retry-link{margin-right:auto}
.replay-body{display:grid;grid-template-columns:clamp(250px,22vw,292px) minmax(0,1fr);height:clamp(330px,60vh,622px);border:1px solid var(--line);border-radius:12px;overflow:hidden}
nav,section{overflow:auto;overscroll-behavior:contain;scrollbar-gutter:stable}
nav{padding:8px;background:var(--canvas);border-right:1px solid var(--line)}
nav button{display:grid;align-items:center;grid-template-columns:28px minmax(0,1fr) auto;overflow-wrap:anywhere;gap:5px;text-align:left;width:100%;color:var(--text);background:none;border:0;padding:10px 9px;border-radius:7px;cursor:pointer;font:inherit;font-weight:550}
nav button:hover{background:var(--soft)}
nav button[aria-current]{background:white;box-shadow:inset 3px 0 var(--accent),0 1px 5px #28466f12;color:var(--tint)}
nav button[aria-current] b{color:inherit}
nav small{display:block;font-weight:400;margin-top:3px;opacity:.78}
nav i,nav b{font:12px ui-monospace,monospace;opacity:.76}
section>header{border-bottom:1px solid var(--line);padding-bottom:16px;margin-bottom:20px}
section{padding:24px 30px;word-break:break-word}
h2{margin:8px 0 22px;font-size:25px;letter-spacing:-.4px}
h2 small{font:18px ui-monospace,monospace;color:var(--accent)}
.values{display:flex;gap:40px;background:var(--canvas);border-radius:10px;padding:16px 20px;margin:0 0 18px;font-size:23px;font-weight:600;font-variant-numeric:tabular-nums}
.values span{display:block;font-size:13px;font-weight:400;color:var(--muted)}
.values div:last-child{color:var(--accent)}
.scope{font-weight:550;color:var(--muted)}
.compact{max-height:140px;overflow:hidden;mask-image:linear-gradient(black 74%, transparent)}
details,.paths{margin-top:24px}
.formula{padding:14px 16px;background:var(--canvas);border-radius:9px;overflow:auto;line-height:1.8;margin:16px 0}
.formula details{margin-top:9px;font-size:13px}
.formula pre{padding:8px 0;margin:0}
summary{color:var(--accent);cursor:pointer}
pre{background:var(--canvas);border-radius:8px;padding:15px;white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}
.controls{gap:8px;margin-top:14px;font-variant-numeric:tabular-nums}
.controls .ant-slider{flex:1;margin:0 18px}
.controls .ant-select{width:120px;margin-left:12px}
</style>

