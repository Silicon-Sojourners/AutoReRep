import {describe,it,expect} from 'vitest'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {researchGraph} from '../src/lab/researchGraph'
import ResearchHub from '../src/lab/ResearchHub.vue'
import InterventionSignal from '../src/projects/InterventionSignal.vue'
import {interventionReading} from '../src/projects/intervention'
import type {Study,Evaluation} from '../src/projects/model'

const evaluation:Evaluation={
 node:'D1',claim:'contrast',prediction:'increase',alternative:'rival',control:'matched',reason:'audit',units:[],
 id:'E1',stage:'diagnosis',metric:'accuracy',n:1500,reviewed:true,verdict:'unresolved',
 scores:{baseline:.701,candidate:.741,control:.739,reference:.737},
 comparisons:[
  {against:'control',delta:.002,low:-.01,high:.008},
  {against:'reference',delta:.004,low:-.003,high:.01},
  {against:'baseline',delta:.04,low:.018,high:.062}
 ],
 guard_checks:[{against:'baseline',metric:'log_loss',passed:false,delta:.02,low:-.01,high:.05,max_drop:0}]
}
const study={id:'s',evaluations:[evaluation],evidence:[{kind:'intervention',id:'E1',direction_id:'D1',validity:'U',direction:null,summary:'Audit record'}]} as Study
describe('intervention nodes report baseline and joint outcomes separately',()=>{
 it('surfaces baseline gain on the graph with a positive adjusted lower bound only',async()=>{
  const html=await renderToString(createSSRApp(ResearchHub,{study}))
  for(const label of ['优于原模型','Top-1','+4 pp','[1.8, 6.2]','70.1% → 74.1%'])expect(html).toContain(label)
  expect(html).not.toContain('干预已验证')
  expect(researchGraph(study).index.get('E1')?.status).toBe('U')
 })
 it('preserves the control, reference and guard bottlenecks in detail',async()=>{
  const html=await renderToString(createSSRApp(InterventionSignal,{study,evaluation}))
  for(const label of ['+4 个百分点','70.1%','74.1%','竞争对照','独立参照','[-1, 0.8]','[-0.3, 1]','保护指标','对数损失','低于保护要求','尚未满足全部条件'])expect(html).toContain(label)
  expect(html).not.toContain('诊断获支持')
 })
 it('shows raw guard changes and orientation independently of the signed gain',async()=>{
  const measured={...evaluation,by_arm:{baseline:{log_loss:1.043},candidate:{log_loss:.869}},
   guard_checks:[{against:'baseline',metric:'log_loss',passed:true,delta:.174,low:.143,high:.204,max_drop:0}]}
  const html=await renderToString(createSSRApp(InterventionSignal,{study,evaluation:measured}))
  for(const term of ['原始基线 1.043','候选方案 0.869','越低越好','增益 +0.174','满足'])expect(html).toContain(term)
 })
 it('does not infer validation from a target score or invalid comparison',()=>{
  const target={...evaluation,stage:'target' as const,comparisons:[{against:'baseline',delta:.01,low:-.02,high:.04}]}
  expect(interventionReading(target)).toMatchObject({positive:false,status:'独立留出 · 正向趋势'})
  expect(interventionReading({...evaluation,verdict:'invalid'})).toMatchObject({positive:false})
  expect(interventionReading({...evaluation,comparisons:[]})).toBeUndefined()
 })
})
