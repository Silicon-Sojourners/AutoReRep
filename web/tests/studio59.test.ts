import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {describe,it,expect} from 'vitest'
import type {Run,Summary} from '../src/api'
import {defaults,ui} from '../src/i18n'
import {recentHint} from '../src/format'
import {recentStudies,mergeStudies} from '../src/projects/catalog'
import {formalLinks,transferOf,armReadings,inquiryFor,citations,armLabel,forkDelta} from '../src/lab/inquiry'
import {verifiedDemo} from '../src/lab/views'
import {graphOf,neighbors} from '../src/lab/hub'
import LabVisual from '../src/lab/LabVisual.vue'
import ScienceDesk from '../src/lab/ScienceDesk.vue'
import Records from '../src/components/Records.vue'
import StudyHome from '../src/lab/StudyHome.vue'
import LabHub from '../src/lab/LabHub.vue'
import Journal from '../src/lab/Journal.vue'
import Evidence from '../src/components/Evidence.vue'

function runOf(){
 const fork={trajectory:[{step:1,loss:.54},{step:2,loss:.51}],loss:.45,benefit:.05,learned_benefit:-.01,
   without_operator_loss:.51,update_norm:.1,update_cosine:null,update_relative:0,activation_rms:0,output_rms:.004}
 const trials=[1,2,3].map(number=>({
  id:'E'+number,state:'done',plan:{unit_id:'U1',site:'head',title:'Feature scale',metric:'mse',candidate_arm:'candidate',from_probe:'control'},
  attempts:[{version:1}],files:[],inquiry:{
   site:'head',diagnosis:'Unbalanced coordinates',prediction:'Lower loss',alternative:'Outliers',falsifier:'Equal variances',
   evidence:['large spread'],synthesis:'Scale',expected:'candidate',control:'Shuffle',action:'retain',revision:'Confirm',
   active_hypothesis:'H2',hypotheses:['H1','H2'].map(id=>({id,claim:id==='H2'?'variance $s^2$':'Different means',
     alternative:'Shift',prediction:'Lower MSE',falsifier:'No effect',site:'head',status:'investigating',parents:number===3?['E2','E1','E2','E3','E9']:[]})),
   contributions:[{unit_id:'U1',unit_title:'Scaling',method_id:'M',method_title:'Equilibration',role:'axis'}],
   workspace:[{tool:'observe',phase:'initial',hypothesis:'',question:'Measure spread',result:{values:{spread:4.2,skew:0}},code:'print("x")'},
    {tool:'math',hypothesis:'H2',question:'Contraction?',error:'Undefined derivative'},{tool:'dynamics',hypothesis:'H1',question:'Compare steps'}],
   memories:[{lesson:'Locate the outlier',scope:'fit',source:'historical',trial:'E4'}],
   dynamics:{scope:'fit_train_prefix',site:'head',rows:32,steps:2,optimizer:'AdamW',warmup:2,
    arms:{baseline:{...fork,loss:.5,benefit:0,learned_benefit:0},candidate:fork,control:{...fork,loss:.6,benefit:-.1}}},
   measurements:{arms:{candidate:{loss:.2,benefit:.3},control:{loss:.4,benefit:.1}}},verdict:'consistent'},
   lesson:{lesson:'Read the paired loss',source:'session',scope:'head',trial:'E'+number},
   audit:{validity:'U',direction:null,level:null,summary:'Not resolved'}
 }))
 return {title:'Study',question:'Why?',engine:'openlab',lab:{trials,selected:'E3',target:{...trials[2],id:'T1',from:'E3',inquiry:undefined}},
  status:'completed',events:[],round:3,rounds:3,engine_version:'5.9'} as unknown as Run
}
function summary(){
 return {id:'run',engine:'openlab',status:'completed',engine_version:'5.9',title:'Positive case',dataset:'npz',holdout:{reviewed:false,n:37,
  validity:'V',level:'A',direction:1,metric:'mse',scores:{candidate:.125,baseline:.25,control:.24}}} as Summary
}
describe('open inquiry 5.9',()=>{
 it('typesets recorded objectives, activity previews and prerequisite findings without interpreting HTML',async()=>{
  const run=runOf()
  run.question='Estimate $s^2$ for this layer'
  run.usage={requests:2,tokens:310}
  run.events=[{time:'2026-01-01T00:00:00Z',stage:'analysis',round:1,title:'Audit',summary:'Check p^gamma <img src=x>',details:{}}]
  const hub=await renderToString(createSSRApp(LabHub,{run}))
  const journal=await renderToString(createSSRApp(Journal,{run}))
  const exp={kind:'prerequisite',result:{checks:[{name:'Bound',passed:true,detail:'Check $x_i$'}]}}
  const audit=await renderToString(createSSRApp(Evidence,{exp,runId:'r1'}))
  expect(hub).toMatch(/Estimate <span class="katex"/)
  expect(journal).toContain('class="katex"')
  expect(journal).not.toContain('<img src=x>')
  expect(audit).toContain('class="katex"')
 })
 it('keeps the task and scope in the rail and announces the branch goal once',()=>{
  const parent={lab_kind:'taskbench',title:'图像恢复 · 优化重建',question:'优化重建',profile:'coco2017-val-320'}
  const branch={...parent,title:parent.title+' · 优化重建',profile:'default',research:{parent_id:'study'}}
  const rows=recentStudies(mergeStudies([parent,branch].map((r,i)=>({...r,id:String(i)} as Summary)),[]))
  expect(rows.map(r=>[r.heading,r.condition])).toEqual([['图像恢复 · COCO 320',''],['图像恢复 · 分支','标准']])
  expect(recentHint(branch)).toBe('图像恢复 · 分支 · 标准 — 优化重建')
 })
 it('preserves distinct titles and adds an ID for otherwise identical recent entries',()=>{
  const summaries=['研究 · A','研究 · B','研究 · A','C-B'].map((title,i)=>({id:'prefix'+i,title,question:'fallback'} as Summary))
  const rows=recentStudies(mergeStudies(summaries,[]))
  expect(rows.map(r=>[r.heading,r.condition])).toEqual([['研究 · A','prefix0'],['研究 · B',''],['研究 · A','prefix2'],['C-B','']])
  expect(rows[0].hint).toContain('prefix0')
  expect(recentStudies(rows.map(r=>({...r,archived:r.id==='prefix0'})))[1].condition).toBe('')
 })
 it('uses paired loss drop and signed metric differences without imputing missing references',()=>{
  expect(forkDelta('loss',.2,.25)).toBeCloseTo(.05)
  expect(forkDelta('loss',.25,.2)).toBeCloseTo(-.05)
  expect(forkDelta('gradient_norm',.2,.25)).toBeCloseTo(-.05)
  expect(forkDelta('update_cosine',0,0)).toBe(0)
  expect(forkDelta('loss',1,undefined)).toBeNull()
  expect(forkDelta('lr',NaN,0)).toBeNull()
 })
 it('keeps initial observations independent of later hypotheses',async()=>{
  const run=runOf(),trial=run.lab!.trials[0]
  trial.inquiry!.workspace=trial.inquiry!.workspace!.slice(0,1)
  delete trial.inquiry!.dynamics
  const g=graphOf(run)
  expect(neighbors(g,'workspace-E1').children).toHaveLength(0)
  const html=await renderToString(createSSRApp(ScienceDesk,{trial,inquiry:trial.inquiry!}))
  expect(html).toContain('初始观测')
 })
 it('preserves the selected operator and the registered comparator when one arm is promoted',()=>{
  const run=runOf(),tr=run.lab!.trials[0],q=tr.inquiry!
  expect(armReadings(q).map(r=>r.name)).toEqual(['主方法','对照'])
  expect(transferOf(q,tr.plan).statement).toContain('正式方法 · 主方法')
  q.contributions.push({...q.contributions[0],unit_id:'U2'})
  tr.plan.candidate_arm='b_only';tr.plan.from_probe='candidate'
  q.measurements!.arms.b_only={...q.measurements!.arms.candidate!,benefit:.2}
  expect(formalLinks(run,tr).map(u=>u.unit_id)).toEqual(['U2'])
  expect(inquiryFor(run,tr).readout).toBe('仅 B Δ +0.2')
  expect(transferOf(q,tr.plan).statement).toContain('唯一正式机制对照 · 组合')
 })
 it('preserves recorded predecessors across rounds, with no inferred selected hypothesis or future parent',async()=>{
  const run=runOf()
  const g=graphOf(run)
  const inputs=(id:string)=>neighbors(g,id).parents.map(n=>n.id)
  expect(inputs('cause-E3')).toEqual(['reflection-E1','reflection-E2','observation-E3','workspace-E3','memory-E3'])
  expect(g.nodes.find(n=>n.id==='cause-E3')?.hypothesis?.id).toBe('H2')
  expect(inputs('cause-E3')).not.toContain('branch-E3-0')
  expect(inputs('hypothesis-E3')).toEqual(['probe-E3'])
  expect(inputs('branch-E3-0')).toContain('dynamics-E3')
  expect(inputs('cause-E3')).not.toContain('dynamics-E3')
  expect(new Set(g.links.map(e=>e.id)).size).toBe(g.links.length)
  for(const [i,n] of g.nodes.entries()){
   expect(g.nodes.slice(0,i).some(m=>n.x<m.x+m.width&&m.x<n.x+n.width&&n.y<m.y+m.height&&m.y<n.y+n.height)).toBe(false)
  }
  expect(g.links.every(l=>g.nodes.findIndex(n=>n.id===l.from)<g.nodes.findIndex(n=>n.id===l.to))).toBe(true)
  const html=await renderToString(createSSRApp(LabHub,{run}))
  expect(html).toContain('自由探究')
  expect(html).toContain('本轮选用')
  expect(html).toContain('训练分叉')
 })
 it('distinguishes observation-only records without inventing a probe or an intervention',()=>{
  const run=runOf(),tr=run.lab!.trials[1]
  Object.assign(tr.inquiry!,{contributions:[],no_probe:true,measurements:{},dynamics:undefined})
  Object.assign(tr.plan,{observation_only:true,unit_id:'',from_probe:undefined})
  expect(formalLinks(run,tr)).toEqual([])
  expect(inquiryFor(run,tr).measured).toContain('未沿用')
  const nodes=graphOf(run).nodes.filter(n=>n.trial?.id===tr.id)
  expect(nodes.some(n=>['control','fusion','unit','probe'].includes(n.kind))).toBe(false)
  expect(nodes.find(n=>n.kind==='hypothesis')?.label).toContain('仅观察')
 })
 it('preserves custom unit provenance separately from early probes and unselected observation references',()=>{
  const run=runOf(),trial=run.lab!.trials[0],q=trial.inquiry!
  trial.plan.contributions=[q.contributions[0],{...q.contributions[0],unit_id:'U2'}]
  delete trial.plan.from_probe
  q.no_probe=true
  expect(formalLinks(run,trial).map(u=>u.unit_id)).toEqual(['U1','U2'])
  expect(transferOf(q,trial.plan).title).toContain('独立设计')
  expect(armLabel('baseline',q)).toBe('原模型')
  const [other,selected]=q.hypotheses!
  other.evidence=[1];selected.evidence=[0]
  expect(citations(q,selected)[0].value).toBe('large spread')
  expect(citations(q,other)[0].value).toBeUndefined()
  q.observations=['large spread','skew']
  expect(citations(q,other)[0].value).toBe('skew')
 })
 it('shows observations including zero, explicit errors and scoped notes in the current language',async()=>{
  const run=runOf(),trial=run.lab!.trials[0]
  try{
   Object.assign(ui,{primary:'fr',secondary:'en'})
   const html=await renderToString(createSSRApp(ScienceDesk,{trial,inquiry:trial.inquiry!}))
   expect(html).toContain('Exploration libre (Open inquiry)')
   expect(html.replace(/<[^>]*>/g,'')).toContain('skew 0')
   expect(html).toContain('Undefined derivative')
   expect(html).toContain('Locate the outlier')
   expect(html).toContain('Read the paired loss')
   expect(html).toContain('katex')
  }finally{Object.assign(ui,defaults())}
 })
 it('uses the origin trial for fork plots, including measured effect after operator removal',async()=>{
  const run=runOf(),trial=run.lab!.target!
  const html=await renderToString(createSSRApp(LabVisual,{run,trial,mode:'dynamics'}))
  expect(html).toContain('E3 · head')
  expect(html).toContain('预热 2')
  expect(html).toContain('原模型损失 − 分支损失')
  expect(html).toContain('部分曲线重叠')
  expect(html).toContain('移除后降幅')
  expect(html).toContain('-0.01')
  expect(html).toContain('n = 32')
  expect(html).not.toMatch(/NaN|Infinity|T1 · head/)
  const home=await renderToString(createSSRApp(StudyHome,{run,steps:[],current:-1}))
  expect(home).toContain('自由探究')
  expect(home).toContain('训练分叉')
 })
 it('filters demonstrations by version, final stage, score, audit level, direction and review',async()=>{
  const s=summary()
  expect(verifiedDemo(s)).toBe(true)
  for(const engine_version of ['5.8',undefined])expect(verifiedDemo({...s,engine_version})).toBe(false)
  expect(verifiedDemo({...s,status:'running'})).toBe(false)
  expect(verifiedDemo({...s,engine:'compression'})).toBe(false)
  for(const fields of [{reviewed:true},{n:0},{level:'F'},{validity:'U'},{direction:-1},{direction:null},{scores:{}}]){
   expect(verifiedDemo({...s,holdout:{...s.holdout,...fields}} as Summary)).toBe(false)
  }
  const html=await renderToString(createSSRApp(Records,{demo:true,items:[s,{...s,title:'Past study',engine_version:undefined}]}))
  expect(html).toContain('Positive case')
  expect(html).not.toContain('Past study')
  expect(html).toContain('-50.00%')
  const annotated={...s,presentation:{scope:'Known prior',note:'Index erratum',title:'Harmonics'}}
  const gallery=await renderToString(createSSRApp(Records,{demo:true,items:[annotated]}))
  for(const label of ['Known prior','Index erratum','Harmonics'])expect(gallery).toContain(label)
  expect(verifiedDemo({...annotated,holdout:null})).toBe(false)
 })
})
