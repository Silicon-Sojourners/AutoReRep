<script setup lang="ts">
import MathLabel from '../components/MathLabel.vue'
import {briefText} from './brief'
import {computed} from 'vue'
import {Button,Dropdown,Menu,MenuItem} from 'ant-design-vue'
import {
  ApartmentOutlined,ArrowRightOutlined,ClockCircleOutlined,CopyOutlined,DatabaseOutlined,DeleteOutlined,
  DownloadOutlined,EditOutlined,FileTextOutlined,FlagOutlined,GithubOutlined,InboxOutlined,
  MoreOutlined,RobotOutlined,RollbackOutlined
} from '@ant-design/icons-vue'
import {t,ui} from '../i18n'
import {isLive,states,timestamp} from '../format'
import {modelName} from '../lab/research'
import {httpLink,projects,statusText} from './model'
import {signalLabel,targetLabel} from './performance'
import {benchmarkLabel} from './benchmark'
import {trainingScope} from './protocol'
import {origin,type StudyItem} from './catalog'
import {phaseLabel} from './studyResults'
import type {ProjectRow} from './shelf'
import Narrative from './Narrative.vue'

const props=defineProps<{row:ProjectRow}>()
defineEmits<{rename:[row:StudyItem],remove:[row:StudyItem],archive:[row:StudyItem]}>()
const item=computed(()=>props.row.item)
const source=computed(()=>item.value.legacy?.project)
const protocol=computed(()=>item.value.item?.source_protocol??source.value?.source_protocol)
const result=computed(()=>props.row.result)
const score=computed(()=>props.row.score)
const path=computed(()=>'#run/'+item.value.id)
const hasHub=computed(()=>item.value.autonomous||item.value.item?.engine==='openlab')
const resultLink=computed(()=>path.value+(hasHub.value?item.value.autonomous&&item.value.benchmark?.status==='scored'?'/evidence/F1':'/evidence':''))
const chart=computed(()=>{
  const {low,high,delta}=result.value
  if(!score.value.interval||!score.value.gain||low==null||high==null||delta==null||delta<low||delta>high)return
  const half=Math.max(Math.abs(low),Math.abs(high))
  if(!half)return
  return {left:(50+low*46/half)+'%',width:(high-low)*46/half+'%',point:(50+delta*46/half)+'%'}
})
</script>
<template>
 <aside class="project-reading panel" :aria-label="t('项目预览','Project preview','Aperçu du projet')">
  <header>
   <span class="state"><i class="beacon" :class="item.retired?'':item.status"/>{{item.retired?statusText('retired'):states[item.status]}}</span>
   <span class="origin clip" :title="origin(item)">{{origin(item)}}</span>
   <div class="grow"/>
   <Button type="text" :disabled="isLive(item.status)" @click="$emit('archive',item)">
    <RollbackOutlined v-if="item.archived"/><InboxOutlined v-else/>
    {{item.archived?t('恢复','Restore','Restaurer'):t('归档','Archive','Archiver')}}
   </Button>
   <Dropdown :trigger="['click']" placement="bottomRight">
    <Button type="text" class="icon-button" :aria-label="t('更多操作','More actions','Autres actions')"><MoreOutlined/></Button>
    <template #overlay><Menu>
     <MenuItem :disabled="isLive(item.status)" @click="$emit('rename',item)"><EditOutlined/> {{t('修改名称','Rename','Renommer')}}</MenuItem>
     <MenuItem v-if="item.item"><a :href="'#copy/'+item.id"><CopyOutlined/> {{t('复用配置','Reuse settings','Réutiliser')}}</a></MenuItem>
     <MenuItem><a :href="item.autonomous?projects.archive(item.id):'/api/runs/'+item.id+'/bundle.zip'" download><DownloadOutlined/> {{t('导出实验记录','Export study','Exporter')}}</a></MenuItem>
     <MenuItem v-if="item.item" :disabled="isLive(item.status)" @click="$emit('remove',item)"><DeleteOutlined/> {{t('删除研究','Delete study','Supprimer')}}</MenuItem>
    </Menu></template>
   </Dropdown>
  </header>
  <div class="reading" tabindex="0" :aria-label="item.title">
   <h2><MathLabel :text="item.title"/></h2>
   <div class="meta">
    <span v-if="item.dataset&&!item.title.includes(item.dataset)"><DatabaseOutlined/> {{item.dataset}}</span>
    <span v-if="item.model"><RobotOutlined/> {{modelName(item.model)}}</span>
    <time :datetime="item.updated_at"><ClockCircleOutlined/> {{timestamp(item.updated_at,true)}}</time>
   </div>
   <a v-if="!item.retired&&(score.gain||item.benchmark)" :href="resultLink" class="readout">
    <div class="source">
     <img src="/icons/icon_evidence_audit.png" alt=""/>
     <strong>{{result.basis!=='none'?row.basis:item.benchmark?benchmarkLabel(item.benchmark.status):row.label}}</strong>
     <span v-if="score.gain&&item.benchmark?.test_count">n = {{item.benchmark.test_count.toLocaleString('en-US')}}</span>
     <ArrowRightOutlined class="jump"/>
    </div>
    <div v-if="score.gain" class="metric">
     <div>
      <div class="metric-label">{{score.metric}} · {{t('增益','Gain','Gain')}}</div>
      <b class="value">{{score.gain}} <small :title="score.unit==='pp'?t('个百分点','Percentage points','Points de pourcentage'):''">{{score.unit}}</small></b>
     </div>
     <div v-if="score.pair" class="pair">
      <div class="metric-label">{{t('基线 → 干预','Baseline → Intervention','Référence → Intervention')}}</div>
      {{score.pair.a}} <ArrowRightOutlined/> {{score.pair.b}}
     </div>
    </div>
    <div v-if="score.interval" class="interval">
     <div v-if="chart" class="scale" aria-hidden="true">
      <span class="bounds" :style="{left:chart.left,width:chart.width}"/>
      <i :style="{left:chart.point}"/>
     </div>
     <div class="line"><span>{{t('配对区间','Paired interval','Intervalle apparié')}} <small v-if="chart">· {{t('中线为零','Zero at center','Zéro au centre')}}</small></span><b>{{score.interval}} {{score.unit}}</b></div>
    </div>
    <div v-if="score.seeds" class="line"><span>{{t('增益为正的验证种子','Replication seeds with a gain','Réplications positives')}}</span><b>{{score.seeds}}</b></div>
    <div v-if="result.status!=='unknown'" class="line evidence-link"><b>{{row.label}}</b><span>{{t('查看研究结果','View results','Voir les résultats')}}</span></div>
   </a>
   <a v-if="!item.retired&&!item.benchmark&&item.performance&&item.performance.status!=='unavailable'" :href="path+'/hub'" class="readout source">
    <img src="/icons/icon_evidence_audit.png" alt=""/>
    <div><strong>{{signalLabel(item.performance.status)}}</strong>
     <div>{{t('独立留出','Independent holdout','Réserve indépendante')}} · {{targetLabel(item.performance.target)}}</div>
    </div>
    <ArrowRightOutlined class="jump"/>
   </a>
   <a v-if="!item.retired&&protocol&&(protocol.coverage||protocol.inputs?.rows?.fit!=null)" :href="path" class="train-scope">
    <DatabaseOutlined/><span>{{trainingScope(protocol)}}</span><ArrowRightOutlined/>
   </a>
   <section v-if="item.summary||item.retired">
    <h3><FileTextOutlined/>{{item.retired?t('无正式证据','No formal evidence','Aucune preuve formelle'):isLive(item.status)?t('最新进展','Latest activity','Dernière activité'):t('执行摘要','Executive summary','Synthèse')}}</h3>
    <a v-if="item.item?.registered&&item.item.stage&&isLive(item.status)" :href="path+'/trace'" class="text-link">
      {{phaseLabel(item.item.stage)}} · {{t('查看运行轨迹','View activity','Voir le journal')}} <ArrowRightOutlined/>
    </a>
    <a v-else-if="item.item?.registered&&item.status==='paused'" :href="path" class="text-link">
      {{states.paused}} · {{t('查看已保存的研究进度','View saved progress','Voir l’avancement enregistré')}} <ArrowRightOutlined/>
    </a>
    <Narrative v-else-if="item.summary" :key="ui.primary" :content="briefText(item.summary)"/>
   </section>
   <section v-if="item.goal">
    <h3><FlagOutlined/>{{t('研究目标','Objective','Objectif')}}</h3>
    <Narrative :content="item.goal"/>
   </section>
   <div v-if="source" class="refs">
    <a v-if="httpLink(source.paper_url)" class="ref-link" :href="httpLink(source.paper_url)" target="_blank" rel="noopener noreferrer"><FileTextOutlined/> {{source.venue||t('论文','Paper','Article')}}</a>
    <a v-if="httpLink(source.repo_url)" class="ref-link" :href="httpLink(source.repo_url)" target="_blank" rel="noopener noreferrer"><GithubOutlined/> {{t('源码','Code','Code')}}</a>
   </div>
  </div>
  <footer>
   <Button v-if="hasHub" :href="path+'/hub'"><ApartmentOutlined/>Evidence Hub</Button>
   <Button type="primary" :href="path">{{t('进入研究','Open study','Ouvrir')}}<ArrowRightOutlined/></Button>
  </footer>
 </aside>
</template>
<style scoped>
.project-reading{display:grid;grid-template-columns:minmax(0,1fr);grid-template-rows:auto minmax(0,1fr) auto;container-type:inline-size;min-height:0;--inset:clamp(18px,1.5vw,28px)}
header,footer,.state,.meta,.refs,.line,.source,.metric{display:flex;align-items:center}
header{margin:0 var(--inset);padding:11px 0;border-bottom:1px solid var(--line);gap:6px}
header .ant-btn{font-size:13px;padding-inline:8px;flex:none}
header .icon-button{margin-right:-6px}
.state{gap:8px;flex:none;font-size:13px;font-weight:550;color:var(--ink)}
.origin,.meta{color:var(--muted);font-size:12px}
.origin{padding-left:10px;margin-left:4px;border-left:1px solid var(--line)}
.reading{overflow:auto;padding:20px calc(var(--inset) - 8px) 24px var(--inset)}
h2{font-size:20px;line-height:1.45;overflow-wrap:anywhere;margin:0 0 9px;text-wrap:pretty}
.meta,.refs{gap:5px 16px;flex-wrap:wrap;overflow-wrap:anywhere}
.meta .anticon{margin-right:3px}
.readout{display:block;padding:15px 17px;background:linear-gradient(115deg,color-mix(in srgb,var(--soft) 75%,white),#f5f9ff);border:1px solid transparent;border-radius:10px;font-size:13px;text-decoration:none;color:var(--text);margin-top:20px}
.train-scope{display:flex;align-items:center;gap:9px;padding:11px 4px 0;color:var(--muted);font-size:12px;line-height:1.65;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.train-scope:hover{color:var(--accent)}
.train-scope .anticon:last-child{margin-left:auto}
.readout:hover{border-color:var(--halo);background:var(--soft)}
.source{display:flex;gap:8px;color:var(--text);flex-wrap:wrap}
.source img{width:22px;height:22px;object-fit:contain}
.source strong{font-size:14px}
.source .jump{margin-left:auto;color:var(--tint)}
.metric,.line{justify-content:space-between;flex-wrap:wrap;gap:6px 10px}
.metric{margin-top:16px}
.metric-label{font-size:12px;color:#526482;font-weight:400}
.value{font-size:28px;color:var(--tint);line-height:1.4;letter-spacing:-.025em;font-weight:600}
.value small{font-size:15px;letter-spacing:0}
.pair{font-size:16px;color:var(--ink);font-weight:550}
.pair .metric-label{margin-bottom:5px}
.pair .anticon{margin-inline:3px;font-size:12px;color:var(--muted)}
.interval{margin-top:8px}
.scale{position:relative;height:28px;margin-bottom:4px}
.scale:before,.scale:after,.bounds,.bounds:before,.bounds:after,.scale i{position:absolute;content:''}
.scale:before{inset:13px 0;height:2px;background:#cfd9ea}
.scale:after{left:50%;top:3px;height:22px;width:1px;background:#8a9cb7}
.bounds{top:12px;height:4px;border-radius:5px;background:var(--accent);z-index:1}
.bounds:before,.bounds:after{height:12px;width:2px;top:-4px;background:inherit;border-radius:2px}
.bounds:after{right:0}
.scale i{width:13px;height:13px;top:14px;background:var(--accent);border:2px solid white;box-shadow:0 1px 4px var(--halo);border-radius:50%;transform:translate(-50%,-50%);z-index:2}
.line{font-size:12px;color:#536682;line-height:1.55;padding-block:2px}
.line b{font-size:13px;font-weight:550}
.line small{font-size:12px}
.line.evidence-link{margin-top:9px;border-top:1px solid var(--halo);padding-top:10px}
.line.evidence-link b,.line.evidence-link span{color:var(--tint)}
.reading section,.refs{margin-top:21px}
.reading h3{font-size:14px;margin-bottom:7px}
.reading h3 .anticon{font-size:15px}
footer{gap:10px;padding:15px 0;margin:0 var(--inset);border-top:1px solid var(--line)}
footer .ant-btn{flex:1;min-width:0;min-height:38px;text-decoration:none;padding-inline:8px;overflow-wrap:anywhere}
@container(max-width:450px){
 html[data-dual=true] .origin{display:none}
 html[data-dual=true] footer .ant-btn{font-size:13px}
}
@container(max-width:399px){
 .reading{padding-top:14px}
 .readout{padding:12px;margin-top:15px}
 h2{font-size:18px}
 .value{font-size:23px}
 .pair{font-size:14px}
 .line small{display:none}
 footer .ant-btn{font-size:13px}
}
@media(max-height:805px){
 header{padding-block:7px}
 footer{padding-block:10px}
 .reading{padding-top:14px}
 .readout,.reading section{margin-top:15px}
}
</style>
