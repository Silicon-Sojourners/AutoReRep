import {describe,it,expect,afterEach,vi} from 'vitest'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {projects,type Study} from '../src/projects/model'
import {bounds,effect,outcomeLabels,readingScope,resultNode,trialFor,type StudyResults} from '../src/projects/studyResults'
import {scoreText} from '../src/projects/shelf'
import {layout,researchGraph} from '../src/lab/researchGraph'
import {ui} from '../src/i18n'
import RegisteredStudy from '../src/intake/RegisteredStudy.vue'
import StudyContext from '../src/projects/StudyContext.vue'
import RunScore from '../src/projects/RunScore.vue'
import StudyFindings from '../src/projects/StudyFindings.vue'
import StudyVisual from '../src/projects/StudyVisual.vue'
import ResearchSamples from '../src/projects/ResearchSamples.vue'

function results():StudyResults{
 const result={baseline:31,candidate:35,interval:null,wins:3,losses:1}
 return {model:'Vision model',metric:'ap',unit:'%',higher:true,train_count:8,test_count:12,sample_count:12,
  trials:['D1','D2'].map(id=>({id,title:'Operator '+id,hypothesis:'H1',formula:'x → x + ε',forecast:'test prediction',code:'delta = 0.1',units:['U-42'],result})),
  selected:'D1',final:{baseline:32,candidate:31,interval:[-3,2],wins:1,losses:2,n:12,n_groups:6,
    details:{win_unit:'classes',categories:3,images:12,baseline:{ap50:48},candidate:{ap50:45}}}}
}
function study(r=results()){
 return {id:'r1',project:{id:'alpha',title:'Registered input',model:r.model,metric:r.metric,registered:true,dataset:'Test dataset',goal:'Must not prefill this'},
 study_results:r,grounding:{observations:[{id:'O1',finding:'Patterns',sites:['hidden']}]},hypotheses:[{id:'H1',status:'active',observations:['O1']}],
 directions:r.trials.map(d=>({id:d.id,hypothesis:d.hypothesis,status:'measured',site:'hidden'})),evidence:[{id:'I1',kind:'intervention',hypothesis:'H1',direction_id:'D1',reviewed:true}],
 evaluations:[{id:'I1',stage:'target',result:r.final}],events:[],route:[]} as unknown as Study
}
const render=(c:Parameters<typeof createSSRApp>[0],props:Record<string,unknown>)=>renderToString(createSSRApp(c,props))

describe('Registered projects inside the research workspace',()=>{
 afterEach(()=>{vi.unstubAllGlobals();ui.primary='zh';ui.secondary=''})
 it('shows the study context in the replay opening without revealing any outcomes',async()=>{
  ui.primary='en'
  const r=results()
  const html=await render(StudyContext,{study:study(r)})
  for(const label of ['Test dataset',r.model,'Train 8','Test 12','Primary metric'])expect(html).toContain(label)
  for(const value of ['D1','Operator','31%','35%','Must not prefill this'])expect(html).not.toContain(value)
 })
 it('keeps study context available before measurements exist',async()=>{
  const s=study()
  delete s.study_results
  const html=await render(StudyContext,{study:s})
  expect(html).toContain('Test dataset')
  expect(html).not.toContain('样本规模')
 })
 it('starts an original run with a goal and computational budget only',async()=>{
  ui.primary='en'
  const source=study().project,limits={minutes:45,rounds:5,cpus:3,memory_mb:4096,gpu:true}
  const html=await render(RegisteredStudy,{sources:[source],settings:{model:'deepseek-flash',connected:true},busy:false,runtimeError:''})
  expect(html).toContain(source.title)
  expect(html).not.toContain(source.goal)
  const call=vi.fn(async()=>new Response(JSON.stringify({id:'fresh'})))
  vi.stubGlobal('fetch',call)
  expect((await projects.launch(source.id,' Raise AP ',limits,'en')).id).toBe('fresh')
  expect(call).toHaveBeenCalledWith('/api/projects/alpha/start',expect.objectContaining({method:'POST',body:JSON.stringify({goal:'Raise AP',...limits,locale:'en'})}))
 })
 it('preserves raw percentage points across shelf, overview and test evidence',async()=>{
  ui.primary='en'
  const r=results(), s=study(r)
  const row=scoreText({status:'negative',basis:'test',metric:'accuracy',unit:'%',delta:-1,baseline:32,candidate:31})
  expect(row).toMatchObject({gain:'-1',unit:'pp',pair:{a:'32%',b:'31%'}})
  const html=await render(RunScore,{results:r})
  for(const term of ['Post-freeze test','Earlier studies used this benchmark','32%','31%','-1 pp','6 groups','Improved classes','Worsened classes'])expect(html).toContain(term)
  const g=researchGraph(s)
  expect(g.index.get('I1')?.reading).toContain('-1 pp')
  expect(g.index.get('I1')?.status).toBe('Reviewed')
  expect(g.index.get('D1')?.reading).toContain('+4 pp')
  expect(g.index.get('D1')?.site).toBe('hidden')
  expect(g.edges).toEqual(expect.arrayContaining([{from:'D1',to:'I1'},{from:'H1',to:'D1'},{from:'O1',to:'H1'}]))
  expect(g.edges).not.toContainEqual({from:'D2',to:'I1'})
 })
 it('distinguishes cross-fit training from a direct fit and discloses worse secondary metrics',async()=>{
  ui.primary='en'
  const r=results(),d=r.trials[0]
  d.units=['U-D01-002/M-F02-003']
  d.derivation='An explicit derivation'
  d.title='D1: Weighted forecast'
  d.formula='b0*P_h + b1*last + b2*trend'
  d.modules={'lib/weights.py':'weight = 0.25'}
  d.falsifier='A counterexample'
  d.result.scope='cross_fit'
  d.result.partitions=4
  r.forecast='A forecast before testing'
  r.final!.details={precision_at_1:[35,23],cross_entropy:[0.7,0.8],guard_ok:false}
  const html=await render(StudyFindings,{study:study(r),results:r,selection:'I1'})
  for(const term of ['P@1','35%','23%','Cross-entropy','0.7','0.8','Degraded','Cross-fitting × 4',d.derivation,d.falsifier,r.forecast,'U-D01-002','M-F02-003'])expect(html).toContain(term)
  expect(html).not.toContain('U-D01-002/M-F02-003')
  expect(html).toContain('D1 · Weighted forecast')
  expect(html).toContain(d.formula)
  expect(html).toContain('candidate.py')
  expect(html).toContain('lib/weights.py')
  expect(html).toContain('Candidates and controls share design references')
  expect(readingScope({...d.result,scope:'in_sample'},8)).toBe('In-sample · n = 8')
 })
 it('keeps the selected algorithm separate from another inspected training candidate',async()=>{
  ui.primary='en'
  const r=results(),s=study(r)
  expect(resultNode(s)).toBe('I1')
  expect(trialFor(s,'I1')?.id).toBe('D1')
  expect(trialFor(s,'D2')?.id).toBe('D2')
  const html=await render(StudyFindings,{study:s,results:r,selection:'D2'})
  for(const term of ['D2 · Operator D2','U-42','48%','45%','-1 pp','+4 pp'])expect(html).toContain(term)
  const plot=await render(StudyVisual,{study:s,results:r,selection:'I1'})
  expect(plot).toContain('Improved classes')
  expect(plot).toContain('Operator D1')
 })
 it('marks the actual entry for the selected run and keeps the earlier summary collapsed in every language',async()=>{
  const r=results()
  const renderFindings=()=>render(StudyFindings,{study:study(r),results:r,selection:'D2'})
  expect(await renderFindings()).not.toContain('implementation-review')
  r.review='The selected run did not apply query expansion.'
  r.implementation_review={at:'2026-12-21T12:09:00Z',entry:'cand_v3.py',signature:'predict(X, y, Q, qa=0.0)',
   verdict:'discrepancy',assessment:'No override',original_review:'Old review',
   note:{zh:'扩展未启用',en:'Expansion was off',fr:'Extension désactivée'},
   original_summary:{zh:'曾报告启用',en:'Reported enabled',fr:'Annoncée active'}}
  for(const lang of ['zh','en','fr'] as const){
   ui.primary=lang
   const html=await renderFindings()
   const section=html.slice(html.indexOf('class="implementation-review"')).split('</section>')[0]
   for(const text of ['D1','cand_v3.py','predict(X, y, Q, qa=0.0)',r.implementation_review.note[lang]!,r.implementation_review.original_summary[lang]!, 'Old review'])expect(section).toContain(text)
   expect(section).not.toContain('D2')
   expect(section).not.toMatch(/<details[^>]*\sopen/)
   expect(html).toContain(r.review)
  }
 })
 it('requires a successful section read before linking a search index to the method column',()=>{
  const r=results(),s=study(r)
  r.trials[0].units=['U1/M1','U2/M2']
  const event={at:'',role:'',node:'H1',summary:'Read units'}
  const search=[[0,'U1','Source A','M1','Operator A'],[1,'U2','Source B','M2','Operator B']]
  s.events.push({...event,tool:'search_units',detail:'{}\n\n'+JSON.stringify(search)})
  expect(researchGraph(s).nodes.some(n=>n.lane==='K')).toBe(false)
  s.events.push({...event,tool:'read_units',detail:'{}\n\n'+JSON.stringify([{index:0,section:'unit.4',text:'Excerpt'},{index:1,section:'unit.6',text:''}])})
  const g=researchGraph(s)
  expect(g.nodes.filter(n=>n.lane==='K')).toHaveLength(1)
  expect(g.index.get('K1')?.source).toMatchObject({paper:'Source A',unit:'U1',method:'M1',sections:['unit.4']})
 })
 it('links only methods read and cited in this study, without inventing support',()=>{
  const r=results(),s=study(r)
  for(const trial of r.trials){
   trial.units=['U1/M1','U1/unseen']
   trial.derivation='Shared design'
  }
  const cards=[{unit_id:'U1',method_id:'M1',method_title:'Actual source'},{unit_id:'U2',method_id:'M2'}]
  s.events.push({tool:'read_units',at:'',role:'',node:'H1',summary:'Read units',detail:'{"indices":[0,1]}\n\n'+JSON.stringify(cards)})
  const g=researchGraph(s)
  expect(g.nodes.filter(n=>n.lane==='K')).toHaveLength(1)
  expect(g.index.get('K1')).toMatchObject({title:'Actual source',reading:'M1',status:'U1'})
  expect(g.index.get('K1')?.evidence).toBeUndefined()
  expect(g.index.get('K1')?.source?.designs).toHaveLength(1)
  expect(g.edges).toEqual(expect.arrayContaining([{from:'H1',to:'K1'},{from:'K1',to:'D1'},{from:'K1',to:'D2'}]))
  expect(g.edges).not.toContainEqual({from:'H1',to:'D1'})
  expect(layout(g,1150,'',false).columns.map(x=>x.lane)).toEqual(['O','H','K','D','I'])
 })
 it('does not convert a training result into an independent finding',async()=>{
  ui.primary='en'
  const r=results();delete r.final
  const html=await render(RunScore,{results:r})
  expect(html).toContain('Training exploration')
  expect(html).toContain('No post-freeze result yet')
  expect(await render(ResearchSamples,{study:study(r),results:r})).not.toContain('/research-samples/')
 })
 it('labels reused benchmarks and only suppresses the notice when explicitly marked fresh',async()=>{
  const r=results()
  for(const [language,heading,notice] of [['zh','冻结后测试','此基准已在历史研究中使用'],['fr','Test après gel','déjà servi'],['en','Post-freeze test','Earlier studies used this benchmark']] as const){
   ui.primary=language
   const html=await render(RunScore,{results:r})
   expect(html).toContain(heading)
   expect(html).toContain(notice)
   expect(await render(RunScore,{results:{...r,reused_benchmark:false}})).not.toContain(notice)
  }
 })
 it('preserves the gain sign and paired uncertainty for lower-is-better scores',async()=>{
  const r=results().final!
  expect(effect(r,false)).toBe(1)
  expect(bounds(r,'mm')).toBe('[-3, +2] mm')
  expect(bounds({...r,interval:[0.00999942,0.04473828]},'%')).toBe('[+0.01, +0.0447] 个百分点')
  expect(outcomeLabels({...r,details:{count_unit:'scene'}})).toEqual(['改善场景','退化场景'])
 })
 it('only requests a sample scoped to its own run and zero-based index',async()=>{
  const html=await render(ResearchSamples,{study:study(),results:results()})
  expect(html).toContain('/api/runs/r1/research-samples/0.png')
  expect(html).not.toContain('/api/exhibition/')
  expect(html).not.toContain('/research-samples/1.png')
 })
})
