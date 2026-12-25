import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {afterEach,describe,expect,it,vi} from 'vitest'
import {api,type Run} from '../src/api'
import {defaults,ui} from '../src/i18n'
import {execution} from '../src/intake/client'
import {projects} from '../src/projects/model'
import {graphOf,neighbors} from '../src/lab/hub'
import {patchResult} from '../src/lab/inquiry'
import {trialEvidence,localizationOf,modelName,modeName,sourceGroups} from '../src/lab/research'
import NativeMetrics from '../src/lab/NativeMetrics.vue'
import TaskSignals from '../src/lab/TaskSignals.vue'
import TaskStudy from '../src/lab/TaskStudy.vue'
import Localization from '../src/lab/Localization.vue'
import GalleryAsset from '../src/gallery/GalleryAsset.vue'
import ResearchProgress from '../src/lab/ResearchProgress.vue'
import ForkChart from '../src/lab/ForkChart.vue'

const direction={loss:.42,benefit:.03,control_loss:.45,control_benefit:0,advantage:.03,shift_rms:.1}
const patch={rows:32,changed_rows:30,baseline_loss:.40,contrast_loss:.45,
 tests:[{sites:['stem','body'],forward:direction,reverse:{...direction,benefit:-.02,advantage:-.02}}]}
const localization={status:'measured',claim:'test color',alternative:'scale',prediction:'restoration',code:'def contrast(x): return x',sites:['stem','body'],result:patch}
const sources=[{id:'U1',method:'M1',title:'one theory',role:'derive'},{id:'U1',method:'M2',title:'one theory',role:'check'},
 {id:'U2',method:'M3',title:'another theory',role:'adapt'}]
const study={sources,diagnosis:'low rank',prediction:'restore',procedure:'linear',observed:'fit only',controls:'random'}
function runOf(){
 const trials=['E1','E2','E3'].map(id=>({id,state:'done',analysis:'analyzed',task_study:study,
  plan:{title:'test '+id,alternative:'scale',witness:'peak',metric:'mae',claim:'low rank'},diagnostics:{},attempts:[],files:[],audit:null}))
 return {id:'run',title:'a task',engine:'openlab',status:'completed',lab:{
  kind:'taskbench',metric:'mae',trials,localization:{E2:localization},
  target:{...trials[1],from:'E2',id:'T1'}},research:{can_continue:true,children:[{id:'r2',question:'another test'}],
  history:[{trial:'E1',effect:'limited',mechanism:'exploratory'},{trial:'E3',parents:['E1','E2','E1','E4'],effect:'supported',mechanism:'unresolved'}]}} as unknown as Run
}
afterEach(()=>{vi.unstubAllGlobals();Object.assign(ui,defaults())})
describe('goal-driven studies and follow-ups',()=>{
 it('starts with a goal and a resource profile but leaves method choice open',async()=>{
  const fetch=vi.fn().mockResolvedValue({ok:true,json:async()=>({})})
  vi.stubGlobal('fetch',fetch)
  const opts={research_mode:'guided' as const,rounds:9,max_minutes:28,profile:'dataset-1',gpu:true}
  const limits={gpu:true,minutes:28,rounds:9,cpus:3,memory_mb:4096}
  await projects.launch('classification','  Optimize robustness  ',limits)
  const [url,request]=fetch.mock.calls[0]
  expect(url).toBe('/api/projects/classification/start')
  expect(JSON.parse(request.body)).toEqual({...limits,goal:'Optimize robustness'})
  expect(request.method).toBe('POST')
  await api.branch('saved/a','  What changes? ',opts)
  expect(fetch.mock.calls[1][0]).toBe('/api/runs/saved%2Fa/continue')
  expect(JSON.parse(fetch.mock.calls[1][1].body)).toEqual({...opts,question:'What changes?'})
  expect(execution().research_mode).toBe('autonomous')
  expect(execution().rounds).toBeGreaterThan(1)
  expect(modelName('gpt-6.3-astra')).toBe('OpenAI · Astra 6.3')
  ui.primary='fr'
  expect(modeName('quick')).toBe('Test rapide')
 })
 it('keeps parent and paused branch actions available only on continuable records',async()=>{
  const run=runOf()
  const output=()=>renderToString(createSSRApp(ResearchProgress,{run}))
  expect(await output()).toContain('继续研究')
  run.status='paused'
  expect(await output()).toContain('从此处开分支')
  run.research!.can_continue=false
  expect(await output()).not.toContain('从此处开分支')
  expect(await output()).toContain('研究脉络')
 })
 it('separates prediction and effect, deduplicates parents, and retains multiple methods per unit',async()=>{
  const run=runOf(),graph=graphOf(run)
  expect(trialEvidence(run,'E3')?.mechanism).toBe('unresolved')
  expect(trialEvidence(run,'T1')).toBeUndefined()
  expect(localizationOf(run,run.lab!.target!)).toBe(localization)
  expect(localizationOf(run,run.lab!.trials[0])).toBeUndefined()
  expect(graph.nodes.filter(n=>n.kind==='unit'&&n.trial?.id==='E2')).toHaveLength(2)
  expect(sourceGroups(sources)[0].items.map(s=>s.method)).toEqual(['M1','M2'])
  expect(neighbors(graph,'hypothesis-E3').parents.map(n=>n.id)).toEqual(['reflection-E1','reflection-E2'])
  expect(neighbors(graph,'hypothesis-E2').parents.map(n=>n.id)).toEqual(['patch-E2'])
  expect(neighbors(graph,'experiment-E1').children.map(n=>n.id)).toEqual(['decision-E1','audit-E1'])
  expect(neighbors(graph,'reflection-E3').parents.map(n=>n.id)).toEqual(['decision-E3','audit-E3'])
  expect(neighbors(graph,'direction-T1').parents.map(n=>n.id)).toEqual(['reflection-E2'])
  for(const [i,a] of graph.nodes.entries()){
   for(const b of graph.nodes.slice(i+1)){
    expect(a.x+a.width<=b.x||b.x+b.width<=a.x||a.y+a.height<=b.y||b.y+b.height<=a.y).toBe(true)
   }
  }
  const html=await renderToString(createSSRApp(TaskStudy,{study,trial:run.lab!.trials[0]}))
  expect(html.match(/one theory/g)).toHaveLength(1)
  for(const content of ['M1','M2','M3','analyzed','peak'])expect(html).toContain(content)
 })
 it('treats fit patching as exploratory and preserves reverse sign and random control',async()=>{
  expect(patchResult({tool:'patch',question:'test',result:patch})).toBe(patch)
  expect(patchResult({tool:'patch',question:'test',error:'failed',result:patch})).toBeUndefined()
  expect(patchResult({tool:'patch',question:'test',result:{tests:[{sites:['x'],forward:direction}]}})).toBeUndefined()
  const html=await renderToString(createSSRApp(Localization,{probe:localization}))
  for(const content of ['拟合区','联合','反向替换','-0.02','stem + body','随机对照','30 / 32','其他任务指标需另行检验'])expect(html).toContain(content)
 })
 it('shows measured rank and trajectory and preserves missing arms',async()=>{
  const observations={layers:{baseline_layer_stem:[64,16,16,.5,12,.12]},fit_loss_gradnorm:[[1,4],[.7,3]],pilot:{},reference:''}
  const html=await renderToString(createSSRApp(TaskSignals,{observations}))
  expect(html).toContain('64 × 16 × 16')
  expect(html).toContain('有效秩')
  expect(html).toContain('训练动力学')
  expect(html).not.toContain('候选方法')
  expect(html).not.toContain('NaN')
 })
 it('shows the decomposition into train, inference and interaction effects',async()=>{
  const arm={trajectory:[{step:1,loss:.5},{step:2,loss:.4}],loss:.35,benefit:.05,inference_benefit:.04,learned_benefit:.02,interaction_benefit:-.01}
  const data={rows:16,site:'body',steps:2,arms:{baseline:{...arm,loss:.4,benefit:0},candidate:arm,control:arm}}
  const html=await renderToString(createSSRApp(ForkChart,{trial:'E1',data,inquiry:{workspace:[]}}))
  for(const content of ['仅训练','仅推理','交互项','-0.01'])expect(html).toContain(content)
 })
 it('respects lower-is-better primary MAE and separates goal estimates from intervals',async()=>{
  const audit={metric:'mae',higher_is_better:false,by_arm:{candidate:{mae:.36,accuracy:.82},baseline:{mae:.4,accuracy:.78}},
   goal_progress:{metric:'mae',against:'baseline',estimate:10,target:15,unit:'%',met:false},
   guards:[{metric:'accuracy',low:-.08,max_drop:.03,passed:false}]}
  const html=await renderToString(createSSRApp(NativeMetrics,{audit}))
  expect(html).toContain('↓')
  expect(html).toContain('↑')
  expect(html.match(/\+0.04/g)).toHaveLength(2)
  for(const content of ['未通过','目标进度','这里只比较点估计','最强对照'])expect(html).toContain(content)
 })
 it('loads the selected experiment and displays captions as text',async()=>{
  const fetch=vi.fn().mockResolvedValue({ok:true,json:async()=>({})})
  vi.stubGlobal('fetch',fetch)
  await api.gallery('r1',false,'E1')
  await api.gallery('r1',true,'T1')
  expect(fetch.mock.calls.map(([url,init])=>[url,init.method])).toEqual([['/api/runs/r1/gallery?trial=E1','GET'],['/api/runs/r1/gallery?trial=T1','POST']])
  const html=await renderToString(createSSRApp(GalleryAsset,{run:'r1',panel:{kind:'text',title:'answer'},asset:{caption:'<b>retrieved</b>'}}))
  expect(html).toContain('&lt;b&gt;retrieved&lt;/b&gt;')
  expect(html).not.toContain('<b>retrieved</b>')
 })
})
