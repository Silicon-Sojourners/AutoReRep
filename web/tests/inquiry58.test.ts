import {describe,expect,it} from 'vitest'
import {graphOf,neighbors} from '../src/lab/hub'
import {nodeLabel} from '../src/components/richText'
import {formalLinks,linksFor,signalFacts,sourceOf,orderedSignals,percent,type FitSignals,armReadings,transferOf} from '../src/lab/inquiry'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import FitView from '../src/lab/FitSignals.vue'
import ProbeReport from '../src/lab/ProbeReport.vue'
import LabHub from '../src/lab/LabHub.vue'
import StudyHome from '../src/lab/StudyHome.vue'
import type {Takeover} from '../src/lab/model'
import type {Run} from '../src/api'

function study(rounds=2,holdout=true){
 const rows=Array.from({length:rounds},(_,i)=>({
   id:'E'+(i+1),plan:{title:'Test '+i,metric:'log_loss',site:'body.0',mode:'activation',
     unit_id:'U'+i+'a',method_id:'M1',unit_title:'Unit A',method_title:'Method 1',source:'main'},
   inquiry:{evidence:['layers'],diagnosis:'flat',alternative:'alias',prediction:'lower',verdict:'mixed',control:'permutation',
     synthesis:'combine',revision:'fit only',site:'body.0',action:'revise',expected:'candidate',
     measurements:{rows:20,baseline_loss:.5,arms:{candidate:{loss:.375,benefit:.125,half_benefits:[.11,.14]},control:{loss:.7,benefit:-.2}}},
     contributions:['a','b'].map((key,j)=>({
       unit_id:'U'+i+key,method_id:'M'+(j+1),unit_title:'Unit '+key,method_title:'Method '+(j+1),role:key
     }))},
   attempts:[{version:1}],analysis:'comment',next_question:'question',state:'finished',files:[],
   audit:i?{validity:'U',direction:null,level:null}:{validity:'V',direction:1,level:'F',scores:{candidate:.1}}
 }))
 return {lab:{trials:rows,selected:'E1',target:holdout?{...rows[0],id:'T1',from:'E1',audit:null}:null},
  title:'A',dataset:'digits'} as unknown as Run
}
describe('evidence graph for model investigation',()=>{
 it('renders math without nesting links or active HTML in graph buttons',()=>{
   const label=nodeLabel('增益 $g^2$ [详情](https://example.org) <img src="a">')
   expect(label).toContain('class="katex"')
   expect(label).toContain('详情')
   expect(label).not.toMatch(/<a |<img /)
 })
 it('shows the measured zero of a failed counterexample, distinct from its prediction',async()=>{
   const trial=study().lab!.trials[0]
   const plan={...trial.plan,threshold:0,synthetic_check:{shape:[10],example:[1],counterexample:[0],example_value:1,counterexample_value:0,issue:'Equal to lower bound'}}
   const html=await renderToString(createSSRApp(ProbeReport,{inquiry:trial.inquiry!,trial:'E1',plan}))
   expect(html).toContain('合成张量')
   expect(html).toContain('Equal to lower bound')
   expect(html.replace(/<[^>]*>/g,'')).toContain('反例00')
 })
 it('retains parents, competing explanations, unit attribution and direction across rounds',()=>{
   const run=study()
   const g=graphOf(run)
   const incoming=(id:string)=>neighbors(g,id).parents.map(n=>n.id)
   expect(incoming('fusion-E1')).toEqual(['unit-E1-0','unit-E1-1'])
   expect(incoming('control-E1')).toEqual(['rival-E1','fusion-E1'])
   expect(incoming('probe-E1')).toEqual(['control-E1','forecast-E1'])
   expect(incoming('cause-E2')).toEqual(['reflection-E1','observation-E2'])
   expect(incoming('hub')).toEqual(['audit-E1','audit-E2'])
   expect(g.nodes.filter(n=>n.kind==='unit').map(n=>n.unit?.unit_id)).toEqual(['U0a','U0b','U1a','U1b'])
   expect(g.nodes.find(n=>n.id==='direction-T1')?.title).toBe('E1')
   expect(g.nodes.find(n=>n.id==='result-T1')?.tone).toBe('gray')
   expect(g.nodes.find(n=>n.id==='audit-E2')?.tone).toBe('amber')
   expect(g.nodes.find(n=>n.id==='hub')?.title).toContain('1 / 2')
   expect(g.links.every(l=>g.nodes.findIndex(n=>n.id===l.from)<g.nodes.findIndex(n=>n.id===l.to))).toBe(true)
 })
 it('keeps every branch navigable and separated, even in a long study',()=>{
   const r=study(32)
   const g=graphOf(r)
   expect(g.rows).toHaveLength(33)
   const ids=new Set(g.nodes.map(n=>n.id))
   expect(ids.size).toBe(g.nodes.length)
   expect(g.links.every(e=>ids.has(e.from)&&ids.has(e.to)&&!e.path.includes('NaN'))).toBe(true)
   expect(g.nodes.every(n=>n.x>=0&&n.y>=0&&n.x+n.width<=g.width&&n.y+n.height<=g.height)).toBe(true)
   for(const [i,n] of g.nodes.entries()){
     expect(g.nodes.slice(0,i).some(m=>n.x<m.x+m.width&&m.x<n.x+n.width&&n.y<m.y+m.height&&m.y<n.y+n.height)).toBe(false)
   }
 })
 it('does not transfer evidence from an unrelated round or create probe data for old studies',()=>{
   const r=study(),target=r.lab!.target!
   delete target.inquiry
   expect(sourceOf(r,target)?.id).toBe('E1')
   expect(linksFor(r,target).map(u=>u.unit_id)).toEqual(['U0a','U0b'])
   target.from='E77'
   expect(sourceOf(r,target)).toBeUndefined()
   expect(linksFor(r,target).map(u=>u.unit_id)).toEqual(['U0a'])
   expect(signalFacts()).toEqual([])
   for(const tr of r.lab!.trials)delete tr.inquiry
   const g=graphOf(r)
   expect(g.rows).toBeUndefined()
   expect(g.nodes.some(n=>n.kind==='probe')).toBe(false)
 })
 it('renders fit-only measurements with their original revision and no fabricated ablation',async()=>{
  const q=study().lab!.trials[0].inquiry!
  q.history=[{...q,action:'abandon',verdict:'unavailable',measurements:null}]
  expect(armReadings(q).map(r=>[r.key,r.benefit,r.predicted])).toEqual([['candidate',.125,true],['control',-.2,false]])
  expect(armReadings(q.history[0])).toEqual([])
  const html=await renderToString(createSSRApp(ProbeReport,{inquiry:q,trial:'E1'}))
  expect(html).toContain('不计入独立诊断或留出验证')
  expect(html).toContain('2 · 修订')
  expect(html).toContain('1 · 放弃')
  expect(html).toContain('+0.125')
  expect(html).toContain('-0.2')
  expect(html).not.toContain('仅 B')
  expect(html).not.toMatch(/NaN|Infinity/)
 })
 it('links the visible claims and their sources across the study home and graph',async()=>{
  const run=study(2,false)
  run.status='completed'
  const hub=await renderToString(createSSRApp(LabHub,{run}))
  const home=await renderToString(createSSRApp(StudyHome,{run,steps:[],current:-1}))
  expect(hub).toContain('病因假设')
  expect(hub).toContain('拟合区微实验')
  expect(hub).toContain('U1b')
  expect(home).toContain('瓶颈探查')
  expect(home).toContain('组合 Δ +0.125')
  expect(home).toContain('U0a')
  expect(home).not.toContain('U0b')
  expect(home).toContain('另拟草案，探查未验证正式算式')
  expect(home+hub).not.toMatch(/NaN|Infinity/)
 })
 it('distinguishes true formula reuse from a new proposal even when both sites are the same',async()=>{
  const run=study()
  const s=run.lab!.trials[0],q=s.inquiry!
  expect(transferOf(q,s.plan).statement).toContain('另拟草案')
  expect(transferOf(q,s.plan).sites).toContain('同一位置')
  expect(formalLinks(run,s)).toHaveLength(1)
  s.plan.site='body.1'
  expect(transferOf(q,s.plan).sites).toBe('探查位置 body.0 → 正式位置 body.1')
  s.plan.site=q.site
  for(const key of ['control','a_only','b_only'] as const){
   s.plan.from_probe=key
   expect(formalLinks(run,s)).toHaveLength(2)
   const note=transferOf(q,s.plan)
   expect(note.statement).toContain('唯一正式机制对照')
   const html=await renderToString(createSSRApp(ProbeReport,{inquiry:q,trial:'E1',plan:s.plan}))
   expect(html).toContain(note.statement)
   expect(html).not.toContain('另拟草案')
  }
 })
 it('preserves attempts with no code or measurements and never exposes the early hypothesis as current',async()=>{
  const run=study(1,false)
  const tr=run.lab!.trials[0],q=tr.inquiry!
  tr.attempts=[]
  q.initial_diagnosis='speculation since corrected'
  Object.assign(q,{measurements:{},verdict:'unavailable',action:'revise'})
  delete q.probe_code
  const html=await renderToString(createSSRApp(ProbeReport,{inquiry:q,trial:'E1',plan:tr.plan}))
  expect(html).toContain('无实测结果')
  expect(html).toContain('没有可比较的实测值')
  expect(html).not.toContain('分臂数值')
  const graph=graphOf(run)
  expect(graph.nodes.find(x=>x.kind==='cause')?.title).toBe('flat')
  expect(graph.nodes.find(x=>x.kind==='probe')?.title).toBe('无实测结果')
  expect(graph.nodes.find(x=>x.kind==='experiment')?.title).toBe('暂无干预代码')
 })
})
describe('measured fit diagnostics',()=>{
 const signals:FitSignals={scope:'fit_train_prefix',rows:64,target:'input',loss:.12345,gradient_norm:10,layers:[
   {name:'layer1',shape:[3,8],rank_ceiling:24,effective_rank:7,top_share:.73,zero_share:.2,gradient_rms:.01,scale_derivative:-.012},
   {name:'layer2',shape:[8],rank_ceiling:8,effective_rank:1,top_share:1,zero_share:0,gradient_rms:.12,scale_derivative:0},
   {name:'layer3',shape:[8],rank_ceiling:8,effective_rank:null,top_share:null,zero_share:null,gradient_rms:null,scale_derivative:null}
  ],errors:{metric:'mse',mean:.1,median:.07,p90:.2,tail_share:.2,input_mse:0,output_input_rms:.22},
  dynamics:{epochs:2,steps:8,first:.15,last:.105,best:.105,best_epoch:2,tail_slope:-.045}}
 it('does not impute missing gradients or ranks and keeps the actual layer order',()=>{
  expect(signalFacts({fit_signals:{unavailable:'not recorded'}} as Takeover)).toEqual([])
  expect(signalFacts({fit_signals:signals} as Takeover).map(x=>x.value)).toEqual(['10','12.5%','20%','0.105'])
  expect(orderedSignals(signals.layers,'gradient').map(l=>l.name)).toEqual(['layer2','layer1','layer3'])
  expect(orderedSignals(signals.layers,'rank').map(l=>l.index)).toEqual([1,0,2])
  expect(orderedSignals(signals.layers,'execution').map(l=>l.name)).toEqual(['layer1','layer2','layer3'])
  expect(percent(null)).toBe('—')
  expect(percent(0)).toBe('0%')
 })
 it('renders the selected layer, true row count and actual loss without an invented curve',async()=>{
  const html=await renderToString(createSSRApp(FitView,{data:signals,site:'layer2',curve:[.2]}))
  expect(html).toContain('n = 64')
  expect(html).toContain('一阶响应为零')
  expect(html).toContain('0.12345')
  expect(html).toContain('7 例占总损失')
  expect(html).not.toMatch(/NaN|Infinity|每轮训练损失/)
 })
})
