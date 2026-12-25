import {afterEach,describe,expect,it} from 'vitest'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {defaults,ui} from '../src/i18n'
import {researchGraph} from '../src/lab/researchGraph'
import type {Study} from '../src/projects/model'
import type {Benchmark,DiagnosticTrial,GainForecast,Generalization,OperatorTrial} from '../src/projects/benchmark'
import {change,direction,researchInsights,reviewedForecast} from '../src/projects/insights'
import StudyComparison from '../src/projects/StudyComparison.vue'
import ResearchHub from '../src/lab/ResearchHub.vue'
import GainForecastPanel from '../src/projects/GainForecast.vue'
import CandidateComparison from '../src/projects/CandidateComparison.vue'

const risk:Generalization={
 previous_point:.019,transported:.01,reliability:.5,tail_n:25,tail_delta:-.04,core_delta:.04,
 outward_delta:-.06,inward_delta:.09,stable_fixes:1,stable_harms:0,fixes:4,harms:2,correct:80,errors:20,
 vulnerable_n:10,vulnerable_errors:5,vulnerable_delta:0,agreement_delta:2/90,control_delta:.01,scenarios:[.01,-.07,.075]
}
const forecast:GainForecast={
 point:.005,raw:.02,low:-.10,high:.12,tried:3,groups:100,folds:4,leave_one_fold_low:0,leave_one_fold_high:.03,
 leave_one_group_low:.01,leave_one_group_high:.03,mix_low:-.01,mix_high:.03,confidence:'fragile',generalization:risk
}
const first:DiagnosticTrial={
 id:'D1',parent:'',hypothesis:'H1',title:'A',site:'source',diagnosis:'',prediction:'',rival:'',metric:'delta',direction:'increase',
 threshold:0,observed:.02,supported:true,cards:[],
 stats:{baseline:.8,candidate:.82,delta:.02,low:0,high:.04,stress_low:0,stress_high:.03,improved:4,harmed:2,loss_delta:0,class_delta:[],fold_delta:[],warnings:[]},
 consistency:{observed:{nonzero_displacements:13,switches:7,rank_ties:0,baseline_rank_of_new_winner:{2:6,3:1}},
 rules:[{rule:'original_rank(new_winner) <= bound',bound:2,n:7,violations:1,verdict:'contradicted'}]}
}
const second:DiagnosticTrial={
 ...first,id:'D3',parent:'D1',title:'B',forecast,consistency:undefined,
 operator:{effect:{comparisons:{D1:{retained_harms:1,new_fixes:2,lost_fixes:2,retained_fixes:2,new_harms:1,recovered_harms:1}},
 actual:{delta:.02},null:{delta:.01}},checks:{fixes:true,harms:true,specificity:false}} as unknown as OperatorTrial
}
const studyFor=(b:Benchmark)=>({id:'example',benchmark:b,project:{metric:'accuracy'},events:[],evaluations:[],hypotheses:[]} as unknown as Study)
function sample():Benchmark{
 return {
  status:'scored',name:'Benchmark',metric:'accuracy',train_count:100,validation_count:0,test_count:100,seed:2,policy:'',limitations:[],
  inquiry:{trials:[first,{...first,id:'D2',parent:'',consistency:undefined},second],selection:{id:'D2',reason:'',tradeoff:''}},
  prospective:{choice:'D3',trials:['D1','D2','D3'],forecasts:{D3:forecast}},
  result:{metric:'accuracy',n:100,baseline:{accuracy:.70},candidate:{accuracy:.68},improved:2,harmed:4,
   delta:-.02,low:-.04,high:.01,p_value:null,per_class:[],seconds:0,peak_mb:0},
  forecast_review:{estimated:.005,actual:-.02,error:-.025,inside:true}
 }
}
afterEach(()=>Object.assign(ui,defaults()))
describe('research insights',()=>{
 it('keeps a negative match distinct from reversal, a null effect and a missed change',()=>{
  expect(direction(-.01,-.02)).toBe('方向命中')
  expect(direction(.01,-.02)).toBe('方向反转')
  expect(direction(.01,0)).toBe('实测净变化为零')
  expect(direction(0,.01)).toBe('未预测到变化')
  expect(direction(0,0)).toBe('预测与实测均为零')
  expect(change(.00001)).toBe('+0.001')
  expect(change(1/(3*6149))).toBe('+0.0054')
  expect(change(-5/(3*6149))).toBe('-0.0271')
  expect(change(null)).toBe('—')
 })
 it('uses the frozen choice and actual recorded parent even if the latest selection differs',()=>{
  const b=sample(),insight=researchInsights(b)!
  expect(insight.trial.id).toBe('D3')
  expect(insight.highlights.map(x=>[x.kind,x.id,x.from])).toEqual([['counterexample','D1',undefined],['revision','D3','D1']])
  expect(insight.highlights[0].observation).toContain('7 次改判中有 1 次')
  expect(insight.highlights[1].observation).toContain('挽回 1 例误伤')
  expect(researchGraph(studyFor(b)).index.get('F1')?.references).toEqual(['D3'])
 })
 it('does not infer a counterexample from an unobserved rule or a revision without its parent',()=>{
  const b=sample()
  b.inquiry!.trials=[{...second,consistency:{observed:first.consistency!.observed,rules:[{rule:'original_rank(new_winner) <= bound',bound:2,n:0,violations:0,verdict:'unobserved'}]}}]
  expect(researchInsights(b)?.highlights.map(x=>x.kind)).toEqual(['movement','control'])
  b.inquiry!.trials[0].consistency!.rules=[{rule:'nonzero_steps in [lo,hi]',bound:[20,25],n:13,violations:1,verdict:'contradicted'}]
  expect(researchInsights(b)?.highlights[0].observation).toContain('13 个非零位移请求')
 })
 it('uses the locked local shifts and avoids implying sign changes from missing or zero shifts',()=>{
  const b=sample()
  b.inquiry!.trials=[second]
  const locked={...risk,inward_delta:-.03,outward_delta:.04}
  b.prospective!.forecasts.D3={...forecast,generalization:locked}
  const facts=()=>researchInsights(b)!.highlights
  expect(facts()[0].observation).toContain('靠近邻点后 -3')
  locked.inward_delta=0
  expect(facts().map(x=>x.kind)).toEqual(['control'])
  b.prospective!.forecasts.D3.generalization={...risk,outward_delta:null}
  expect(facts().map(x=>x.kind)).toEqual(['control'])
 })
 it('reports log loss in its own units only after the full test',async()=>{
  const b=sample()
  b.result!.baseline.log_loss=.718
  b.result!.candidate.log_loss=.761
  const html=()=>renderToString(createSSRApp(StudyComparison,{study:studyFor(b)}))
  expect(await html()).toContain('对数损失变化 +0.0430')
  b.status='frozen'
  expect(await html()).not.toContain('对数损失变化')
 })
 it('withholds test data while frozen and falls back for legacy or inconsistent records',async()=>{
  const b=sample()
  b.status='frozen'
  expect(researchInsights(b)?.review).toBeUndefined()
  const html=await renderToString(createSSRApp(StudyComparison,{study:studyFor(b)}))
  expect(html).toContain('训练侧预测')
  for(const s of ['→ F1','方向反转','68%','测试纠正'])expect(html).not.toContain(s)
  b.status='scored'
  b.result!.n=5
  expect(researchInsights(b)).toBeUndefined()
  b.result!.n=b.test_count
  b.forecast_review!.estimated=-.01
  expect(reviewedForecast(b)).toBeUndefined()
  expect(researchInsights(b)).toBeUndefined()
  delete b.prospective
  delete b.forecast_review
  expect(researchInsights(b)).toBeUndefined()
 })
 it('links a concise home summary and a compact graph index without preloading the code',async()=>{
  const study=studyFor(sample())
  const home=await renderToString(createSSRApp(StudyComparison,{study}))
  for(const s of ['研究洞察','方向反转','D1 → D3','D3 → F1','70%','68%','-2.5','D1 · 查看执行源码','D3 · 查看执行源码'])expect(home).toContain(s)
  expect(home).not.toContain('candidate.py')
  const hub=await renderToString(createSSRApp(ResearchHub,{study}))
  for(const s of ['研究洞察','D1 → D3','D3 → F1','方向反转'])expect(hub).toContain(s)
 })
 it('explains train-only shifts and old estimates, ignoring empty comparisons and supporting bilingual labels',async()=>{
  const render=(p:GainForecast)=>renderToString(createSSRApp(GainForecastPanel,{forecast:p,trial:'D3'}))
  const html=await render(forecast)
  for(const s of ['远离邻点','靠近邻点','调整前的平滑估计','保留权重','50%','4 / 20','2 / 80','+1.9','按距离加权'])expect(html).toContain(s)
  expect(await render({...forecast,generalization:undefined})).not.toContain('保留权重')
  Object.assign(ui,{primary:'fr',secondary:'en'})
  const fr=await render({...forecast,generalization:{...risk,vulnerable_n:0,vulnerable_delta:null,tail_n:0,tail_delta:null,errors:0}})
  expect(fr).toContain('Poids conservé (Retained weight)')
  for(const s of ['NaN','undefined','0 / 0','null'])expect(fr).not.toContain(s)
 })
 it('compares equally adjusted pre-test estimates, ties and a non-top choice without leaking observed gains',async()=>{
  const b=sample()
  const render=()=>renderToString(createSSRApp(CandidateComparison,{benchmark:b}))
  b.inquiry!.selection={id:'D3',reason:'Selected for a narrower risk range',tradeoff:'Lower forecast'}
  const leading={...forecast,point:.025,generalization:{...risk,unstable_n:12}}
  b.prospective!.forecasts={D2:leading,D1:leading,D3:forecast}
  b.inquiry!.forecasts={D2:leading,D1:leading,D3:{...forecast,point:.11}}
  const html=await render()
  for(const s of ['D1 / D2 · +2.5','入选差距','>+2</b>','12 / 100','D1 · Evidence Hub','D3 · Evidence Hub','narrower risk range','Lower forecast','只有入选方案进入独立测试'])expect(html).toContain(s)
  expect(html).not.toContain('68%')
  expect(html).not.toContain('+11')
  b.inquiry!.selection.id='D2'
  expect(await render()).not.toContain('narrower risk range')
  b.status='exploring'
  delete b.prospective
  expect(await render()).toContain('+11')
  b.inquiry!.forecasts.D3.tried=1
  expect(await render()).not.toContain('最高预测')
 })
 it('keeps error profiles specific to the measured layer and handles empty strata',async()=>{
  const b=sample()
  const profile={site:'source',accuracy:.95,rank:4,between_ratio:null,neighbor_accuracy:null,permutation_p:null,warnings:[],n:100,
   error_structure:{agreement:{errors:5,n:100},conflict:{errors:0,n:0},distant:{errors:3,n:25},nearer:{errors:2,n:75}}}
  b.inquiry!.profile={...profile,layer_id:1}
  b.inquiry!.profiles=[b.inquiry!.profile,{...profile,layer_id:2,error_structure:{...profile.error_structure,distant:{errors:1,n:25},nearer:{errors:4,n:75}}}]
  b.inquiry!.trials=b.inquiry!.trials.map(r=>({...r,layer_id:r.id==='D3'?2:1}))
  const hub=()=>renderToString(createSSRApp(ResearchHub,{study:studyFor(b)}))
  const html=await hub()
  for(const s of ['训练误差线索','无样本','5 / 100','1 / 25','4 / 75'])expect(html).toContain(s)
  expect(html).not.toContain('3 / 25')
  b.inquiry!.profiles.pop()
  expect(await hub()).not.toContain('训练误差线索')
 })
})
