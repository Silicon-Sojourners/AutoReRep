import {afterEach,describe,expect,it,vi} from 'vitest'
import {createSSRApp,h} from 'vue'
import {renderToString} from 'vue/server-renderer'
import StoryReview from '../src/projects/StoryReview.vue'
import {ui,useSingleLanguage} from '../src/i18n'
import type {StoryReview as Report} from '../src/projects/researchStory'

vi.mock('ant-design-vue',()=>({
 Drawer:{template:'<section><slot/></section>'}
}))
const report:Report={
 sources:[
  {id:'O1',basis:'command',conflict:false},{id:'D1',basis:'program',conflict:false},
  {id:'E1',basis:'recomputed',conflict:false,baseline:78,candidate:83,n:9,metric:'top1'},
  {id:'I1',basis:'receipt',conflict:false,baseline:80,candidate:81,n:7,metric:'top1'}
 ],
 checks:{
  O1:[{code:'unnormalized_log'},{code:'unmatched_values',values:[0.36]},
   {code:'residual_regression',groups:[0,3],slopes:[0.8,0.2]},
   {code:'grid_minima',groups:[0,3],weights:[0.5,0.8],last_column:true},
   {code:'aggregation',observed:82,official:78,metric:'top1',unit:'%'}],
  D1:[{code:'tail_slice',start:7,stop:16,block_start:5,block_stop:16,meaning:'predicted values'},
   {code:'reassigned',variable:'c',initial_line:2,update_line:4},
   {code:'reassigned',variable:'m',initial_line:3,update_line:5},
   {code:'label_index',left:'X',right:'M',indices:'y',line:21},
   {code:'shrinkage',count:1,coefficient:0.375},{code:'sample_weighting',divisor:'n'}],
  E1:[{code:'foreground_excess',fit_row_zero_based:4,truth_fraction:.25,baseline_fraction:.67,candidate_fraction:.44},
   {code:'paired',positive:2,negative:1,count:4,guard:false,interval:[-.3,1.5]}]
 },
 revisions:[['observation','title'],['design']]
}
const render=(data:Report=report)=>renderToString(createSSRApp({render:()=>h(StoryReview,{report:data,model:'test'})}))
afterEach(()=>useSingleLanguage('zh'))
describe('Program evidence in the story review',()=>{
 it('renders actual evidence, column bounds, fit provenance and revision sections',async()=>{
  useSingleLanguage('zh')
  const html=await render()
  for(const detail of ['交叉熵','0.36','3 → 0.2','3 → 0.8','直接取末列','82%','[7, 16) ⊆ [5, 16)','预测值','L2 → L4','L3 → L5','X[y] − M[y]','0.375','除以 n','67%','44%','保护指标未通过','[-0.3, 1.5]','复算','回执','关键现象','设计动机','标题']){
   expect(html).toContain(detail)
  }
  for(const source of report.sources)expect(html).toContain('Evidence Hub · '+source.id)
  expect(html.match(/初始值后续有更新/g)).toHaveLength(1)
 })
 it('keeps English and French separate, supports bilingual captions',async()=>{
  useSingleLanguage('en')
  const english=await render()
  expect(english).not.toMatch(/[\u3400-\u9fff]/)
  expect(english).toContain('Guard missed')
  expect(english).toContain('Receipt only')
  useSingleLanguage('fr')
  expect(await render()).toContain('Portée des vérifications')
  ui.secondary='zh'
  expect(await render()).toContain('Portée des vérifications (核对范围)')
 })
 it('does not present unresolved numbers as confirmed measurements',async()=>{
  useSingleLanguage('en')
  const html=await render({sources:[{id:'E1',basis:'recomputed',conflict:true,baseline:78,candidate:83}],checks:{E1:[report.checks.E1[1]]},revisions:[]})
  expect(html).toContain('Record conflict')
  expect(html).toContain('No revision triggered')
  expect(html).not.toContain('78 → 83')
  expect(html).not.toContain('Guard missed')
 })
})
