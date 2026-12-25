import {describe,expect,it} from 'vitest'
import {bounded,focusAt,scaleFor} from '../src/evidence/canvas'
import {buildGraph, comparisons, verdict} from '../src/evidence/graph'
import type {Run,Audit} from '../src/api'

const review = (level:Audit['level'],direction:Audit['direction']=1):Audit=>({
  direction,validity:direction===null?'U':'V',level:direction===null?null:level,
  eligible:direction===1&&level==='F',metrics:[{name:'主方法准确率',value:97.49,unit:'%'}],
  checks:[{name:'记录一致',passed:true,detail:'通过'}],summary:'诊断分析'
})

function example(rounds=2){
 const serial=Array.from({length:rounds},(_,i)=>i+1)
 return {
  dataset:'digits',status:'completed',goal:'intervention',card:{n_samples:1797,n_classes:10},
  hypotheses:serial.map(i=>({id:'H'+i,parent:i>1?'H'+(i-1):null,strategy:i%2?'subspace':'channel',fraction:.5})),
  routes:serial.map(i=>({hypothesis_id:'H'+i, units:[], candidates:[],complete:true})),
  experiments:[
   {id:'P1',kind:'prerequisite',result:{effective_rank:44}},
   ...serial.map(i=>({id:'E'+i,kind:'hypothesis',hypothesis_id:'H'+i,protocol:{sample_size:359},audit:review('F',i===1?1:-1)})),
   {id:'E2A',kind:'intervention',hypothesis_id:'H1',protocol:{sample_size:360},audit:review('A')}
  ],
  directions:[{id:'D1',hypothesis_id:'H1',source:'E1',protocol:'E2A',evidence:'E2A',status:'validated'}],validated:['D1']
 } as unknown as Run
}
describe('Single-study Evidence Hub',()=>{
 it('uses the chosen supporting record even when a later experiment did not support the hypothesis',()=>{
  const {nodes,edges}=buildGraph(example())
  expect(nodes.find(n=>n.id==='D1')?.caption).toContain('E1')
  expect(nodes.find(n=>n.id==='result-D1')?.tone).toBe('green')
  expect(nodes.find(n=>n.id==='E2')?.tone).toBe('red')
  expect(edges.find(e=>e.to==='revision-H2')?.from).toBe('E1')
  expect(nodes.find(n=>n.id==='trial-E1')?.title).toBe('97.49%')
  expect(nodes.filter(n=>n.kind==='audit')).toHaveLength(2)
 })
 it('counts each route or transfer source once in the diagram and its accessible caption',()=>{
  const r=example()
  Object.assign(r.routes[0],{units:[{id:'U-A'},{id:'U-B'}]})
  Object.assign(r.hypotheses[0],{transfers:[{unit_id:'U-A'},{unit_id:'U-C'},{unit_id:'U-C'}]})
  const node=buildGraph(r).nodes.find(n=>n.id==='route-H1')
  expect(node?.unitCount).toBe(3)
  expect(node?.caption).toBe('3 个研究单元')
 })
 it('distinguishes a planned comparison from audit-driven revision',()=>{
  const r=example()
  expect(buildGraph(r).nodes.find(n=>n.id==='revision-H2')?.title).toBe('修订假设')
  Object.assign(r,{compare_both:true})
  expect(buildGraph(r).nodes.find(n=>n.id==='revision-H2')?.title).toBe('同维比较')
 })
 it('never fabricates an intervention or evidence level in a diagnosis-only run',()=>{
  const r=example(1)
  r.experiments.pop()
  r.directions=[]
  r.validated=[]
  r.goal='diagnosis'
  r.experiments[1].audit=review('F',null)
  expect(verdict(r.experiments[1].audit!)).toBe('U')
  const {nodes}=buildGraph(r)
  expect(nodes.find(n=>n.kind==='audit')?.tone).toBe('amber')
  expect(nodes.find(n=>n.kind==='result')).toBeUndefined()
  expect(nodes.find(n=>n.kind==='hub')?.title).toBe('仅作诊断')
 })
 it('leaves a direction unconfirmed until status, holdout review and membership in I agree',()=>{
  const r=example()
  r.validated=[]
  expect(buildGraph(r).nodes.find(n=>n.kind==='result')?.tone).not.toBe('green')
  r.validated=['D1']
  r.experiments.at(-1)!.audit!.level='F'
  expect(buildGraph(r).nodes.find(n=>n.kind==='result')?.tone).not.toBe('green')
 })
 it('does not mark an unlinked or incompletely audited intervention as validated',()=>{
  const r=example()
  r.directions[0].source='E2'
  expect(buildGraph(r).nodes.find(n=>n.kind==='result')?.tone).not.toBe('green')
  r.directions[0].source='E1'
  r.experiments.at(-1)!.audit!.checks[0].passed=false
  expect(buildGraph(r).nodes.find(n=>n.kind==='result')?.tone).not.toBe('green')
 })
 it('renders partially executed and not-yet-planned tasks',()=>{
  const r=example()
  r.hypotheses=[];r.routes=[];r.experiments=[];r.directions=[];r.validated=[];r.card=null
  expect(buildGraph(r).nodes.map(n=>n.id)).toEqual(['task'])
  const live=example(1)
  live.directions=[]
  live.experiments.pop()
  live.experiments[1].audit=null
  expect(buildGraph(live).nodes.find(n=>n.kind==='audit')).toBeUndefined()
 })
 it.each([1,2,3,6])('lays out %i rounds without overlapping nodes or dangling links',rounds=>{
  const {width,height,nodes,edges}=buildGraph(example(rounds))
  const ids=new Set(nodes.map(n=>n.id))
  expect(ids.size).toBe(nodes.length)
  for(const e of edges)expect(ids.has(e.from)&&ids.has(e.to)).toBe(true)
  for(const n of nodes){
   expect(n.x>=0&&n.y>=0&&n.x+n.width<=width&&n.y+n.height<=height).toBe(true)
   for(const m of nodes.filter(m=>m.id!==n.id)){
    expect(n.x+n.width<=m.x||m.x+m.width<=n.x||n.y+n.height<=m.y||m.y+m.height<=n.y,n.id+' / '+m.id).toBe(true)
   }
  }
 })
})

describe('Multi-round evidence',()=>{
 it.each([3,12,32])('keeps %i rows readable, scrollable and anchored',count=>{
  const run=example(count)
  const g=buildGraph(run)
  const screen={width:1282,height:550}
  const k=scaleFor(screen,g,true)
  expect(k).toBeGreaterThan(.95)
  const bottom=focusAt(screen,g,k,{y:g.height})
  expect(bottom.y+k*g.height).toBeCloseTo(screen.height-10)
  const first=bounded(screen,g,{...bottom,y:1000})
  expect(first.y).toBe(10)
  for(const index of [1,Math.ceil(count/2),count]){
   const target=g.nodes.find(n=>n.id==='H'+index)!
   const camera=focusAt(screen,g,k,{y:target.y+target.height/2})
   const top=-camera.y/k,end=(screen.height-camera.y)/k
   const {nodes,edges}=buildGraph(run,{top,bottom:end})
   for(const id of ['task','P1','hub',target.id]){
    const n=nodes.find(n=>n.id===id)!
    expect(n.y).toBeGreaterThanOrEqual(top)
    expect(n.y+n.height).toBeLessThanOrEqual(end)
   }
   expect(edges.filter(e=>e.from==='task'&&e.to!=='P1')).toHaveLength(count)
   expect(edges.filter(e=>e.to==='hub')).toHaveLength(count)
   expect(edges.filter(e=>e.to.startsWith('revision-'))).toHaveLength(count-1)
   expect(edges.every(e=>!e.path.includes('NaN')&&!e.path.includes('undefined'))).toBe(true)
   expect(nodes.find(n=>n.id===target.id)?.y).toBe(target.y)
  }
 })
 it('distinguishes extensions of supported hypotheses from corrections',()=>{
  const r=example(3)
  r.hypotheses[0].status='supported'
  const {nodes}=buildGraph(r)
  expect(nodes.find(n=>n.id==='revision-H2')?.title).toBe('继续探究')
  expect(nodes.find(n=>n.id==='revision-H3')?.title).toBe('修订假设')
 })
 it('plots recorded diagnostic intervals only, including null and negative values',()=>{
  const r=example(4)
  const record={name:'主方法较基线',unit:'nat',delta:-.026,low:-.032,high:-.011}
  r.experiments[1].audit!.comparisons=[record]
  r.experiments[2].audit!.comparisons=[{...record,delta:0,low:-.02,high:.03}]
  r.experiments[3].audit!.comparisons=[{...record,unit:'pp'}]
  r.experiments[4].audit!.validity='X'
  r.experiments[4].audit!.comparisons=[record]
  r.experiments.at(-1)!.audit!.comparisons=[{...record,high:20}]
  const {rows,radius}=comparisons(r)
  expect(radius).toBeCloseTo(.032)
  expect(rows).toHaveLength(4)
  expect(rows.map(row=>row.interval?.delta)).toEqual([-.026,0,undefined,undefined])
  expect(rows[3].accuracy).toBeUndefined()
  expect(rows[0].selected).toBe(true)
  expect(rows.filter(row=>row.selected)).toHaveLength(1)
  expect(rows.every(row=>row.experiment!=='E2A')).toBe(true)
 })
 it('marks missing and pending diagnostic results without substituting a zero',()=>{
  const r=example(2)
  r.experiments[1].audit=null
  r.experiments.splice(2,1)
  const {rows,radius}=comparisons(r)
  expect(rows.every(row=>row.accuracy==null&&row.interval==null)).toBe(true)
  expect(radius).toBeGreaterThan(0)
 })
})
