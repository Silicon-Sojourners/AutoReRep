import {it,expect,describe,afterEach} from 'vitest'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import type {Summary} from '../src/api'
import {ui} from '../src/i18n'
import {mergeStudies,searchStudies,destination,routePage,localized} from '../src/projects/catalog'
import {researchGraph,layout,neighborhood} from '../src/lab/researchGraph'
import {autonomousRequest,execution,materialRequest,setup,type Draft} from '../src/intake/client'
import ResearchHub from '../src/lab/ResearchHub.vue'
import MethodDetails from '../src/lab/MethodDetails.vue'
import {methodRecords} from '../src/projects/actions'
import EvidenceReadings from '../src/lab/EvidenceReadings.vue'
import StudyTabs from '../src/lab/StudyTabs.vue'
import Intake from '../src/intake/Intake.vue'
import StudyViews from '../src/projects/StudyViews.vue'
import ProbeResults from '../src/projects/ProbeResults.vue'
import Grounding from '../src/projects/Grounding.vue'
import {assessmentLabel,type Evaluation,type Study,type Hypothesis,type Evidence} from '../src/projects/model'

const h=(id:string,parents:string[]=[]):Hypothesis=>({id,claim:id+' claim',parents,site:'layer',observations:['O1'],status:'active',estimand:'rate',prediction:'test',falsifier:'inversion'})
const e=(id:string,hypothesis:string,parents:string[]=[]):Evidence=>({id,hypothesis,parents,kind:'hypothesis',summary:'observation',site:'x',validity:'U',direction:null,level:null,protocol:'paired'})
const study={
 id:'aa',status:'completed',project:{title:'original',dataset:'ETTm2'},goal:'reduce error',model:'m',created_at:'2026-12-12T00:00:00Z',updated_at:'2026-12-12T01:00:00Z',summary:'fallback',executive_summary:{en:'English',zh:'中文',fr:'Résumé'},
 hypotheses:[h('H1'),h('H2'),h('H3',['P1','missing']),h('H4')],
 evidence:[e('P1','H1',['H1','H2']),e('P2','H2'),{...e('E1','H1',['D1']),kind:'intervention',direction_id:'D1'}],
 directions:[{id:'D1',hypothesis:'H1',parents:['P1','P2'],target:'layer',operation:'change head',invariants:['width'],scope:'fixed data',status:'proposed'}],
 grounding:{task:{objective:'predict power',estimand:'MAE'},model:{entry:'train.py',sites:['features']},data:{unit:'day'},observations:[{id:'O1',finding:'Recorded measurement'}]},
 evaluations:[],validated:[],route:[{id:'route-only'}]
} as unknown as Study
afterEach(()=>{ui.primary='zh';ui.secondary=''})
describe('unified workbench',()=>{
 it('merges old and autonomous work without duplicating a project or losing archived studies',()=>{
  const item={...study,dataset:'digits',title:'fresh',question:'Fit error',lab_kind:'autonomous',archived:true} as unknown as Summary
  const all=mergeStudies([item],[study,{...study,id:'b'}])
  expect(all).toHaveLength(2)
  expect(all.find(r=>r.id==='aa')?.title).toBe('fresh')
  expect(all.find(r=>r.id==='aa')?.autonomous).toBe(true)
  expect(searchStudies(all,'','all',false,'current')).toHaveLength(0)
  expect(searchStudies(all,'','all',true,'current').map(s=>s.id)).toEqual(['aa'])
  expect(searchStudies(all,'','all',false,'history').map(s=>s.id)).toEqual(['b'])
  expect(searchStudies(all,'error Fit','all',true).map(s=>s.id)).toEqual(['aa'])
  expect(searchStudies(all,'ETT','completed',false).map(s=>s.id)).toEqual(['b'])
  expect(searchStudies(all,'ETT','paused',false)).toHaveLength(0)
 })
 it('opens bookmarked project and history pages in the main workbench',()=>{
  expect(destination('')).toBe('workspace')
  for(const bad of ['run','run/','run?from=entry','copy/','missing','old/path'])expect(destination(bad)).toBe('workspace')
  const closed='knowledge?from=run%2Fabc%2Fhub'
  expect(destination(closed)).toBe(closed)
  expect(routePage(destination(closed))).toBe('knowledge')
  expect(routePage(destination('knowledge/M1?from=run%2Fabc%2Fhub'))).toBe('knowledge')
  expect(destination('history')).toBe('workspace')
  for(const category of ['demos','papers','tasks']){
   expect(destination('history/'+category)).toBe('workspace/'+category)
   expect(destination('workspace/'+category)).toBe('workspace/'+category)
  }
  expect(destination('workspace/unknown')).toBe('workspace')
  expect(destination('projects/ab/results/E2')).toBe('run/ab/evidence/E2')
  expect(destination('projects/ab/activity/A')).toBe('run/ab/trace/A')
  expect(destination('run/ab/hub/P1')).toBe('run/ab/hub/P1')
 })
 it('uses the UI locale for executive summaries, falling back to the original English',()=>{
  expect(localized(study)).toBe('中文')
  ui.primary='fr'
  expect(localized(study)).toBe('Résumé')
  expect(localized({...study,executive_summary:{en:'Original'}})).toBe('Original')
 })
 it('shares six main destinations and keeps the sample gallery inside results',async()=>{
  const html=await renderToString(createSSRApp(StudyTabs,{tab:'gallery'}))
  for(const term of ['研究首页','研究过程','Evidence Hub','可视化实验室','研究结果','实验沙箱','样本展厅'])expect(html).toContain(term)
 })
 it('uses the conversational intake with no task presets or special import path',async()=>{
  const html=await renderToString(createSSRApp(Intake,{settings:{connected:true,model:'m'}}))
  for(const term of ['研究材料','立项助理','分析并讨论'])expect(html).toContain(term)
  for(const term of ['从任务出发','从完整工程开始','表征压缩','导入工程'])expect(html).not.toContain(term)
  expect(materialRequest(setup()).get('autonomous_lab')).toBe('true')
 })
 it('launches an objective without pinning code, methods or model-specific loops',()=>{
  const draft={directions:[{id:'x',title:'My study'}]} as Draft
  const p=execution()
  p.use_project=true
  p.resources.gpu=true
  ui.primary='en'
  const body=autonomousRequest(draft,'x',p)
  expect(body).toMatchObject({direction:'x',autonomous_lab:true,locale:'en',resources:{gpu:true,location:'local'}})
  for(const k of ['use_project','use_native','use_model','metric','unit','method'])expect(body).not.toHaveProperty(k)
  expect(autonomousRequest(draft,'x',p,'mse').metric).toBe('mse')
  expect(()=>autonomousRequest(draft,'stale',p)).toThrow()
 })
 it('renders only the grounding fields actually supplied',async()=>{
  const html=await renderToString(createSSRApp(Grounding,{study}))
  for(const value of ['predict power','train.py','features','day','MAE'])expect(html).toContain(value)
  expect(html).not.toContain('undefined')
 })
})
describe('typed multi-parent Evidence Hub',()=>{
 it('binds a route to its original unit and method, planned level, prerequisite and registered controls',async()=>{
  const route={id:'R1',hypothesis:'H1',specialist:'M1',baseline:'M2',confirmation:'M3',rationale:'Paired design',controls:['Matched scale','Equal compute'],
   methods:[{method:'M1',unit:'U1',role:'specialist',status:'confirmed',reason:'Correspondence',level:'F',support:'K1'},
    {method:'M2',unit:'U2',role:'baseline',status:'analogy',reason:'Reference',level:'D'},
    {method:'M3',unit:'U3',role:'confirmation',status:'confirmed',reason:'Confirm',level:'F'}]}
  const action=(tool:string,input:unknown,output:unknown)=>({tool,detail:JSON.stringify(input)+'\n\n'+JSON.stringify(output),summary:'',role:'',at:'',node:''})
  const result={...e('P1','H1'),route:'R1'}
  const data={...study,routes:[route],evidence:[result],prerequisites:[{id:'K1',hypothesis:'H1',method:'M1',condition:'Minimal support',command:'',minimum:2,maximum:8,value:5,status:'confirmed'}],
   events:[action('read_units',{},[{unit_id:'U1',method_id:'M1',unit_title:'Actual source',method_title:'Actual operator',premise:'Shared inputs',transfer_limit:'Finite sample'},
     {unit_id:'U2',method_id:'M1',method_title:'Wrong pair'}]),
    action('test_hypothesis',{measurement:'Observed change',specialist_min:0,control_tolerance:0.08},result),
    action('test_hypothesis',{measurement:'Unrelated',rehearsal:true},result),
    action('test_hypothesis',{measurement:'Wrong route'},{...result,route:'R9'})]}
  const html=await renderToString(createSSRApp(MethodDetails,{study:data,routes:[route]}))
  for(const term of ['Actual source','Actual operator','Shared inputs','Finite sample','U1','M1','F · 功能诊断','D · 结构描述','Minimal support','Matched scale','Equal compute','Observed change','± 0.08'])expect(html).toContain(term)
  expect(html.match(/class="method-meta"/g)).toHaveLength(3)
  expect(html.indexOf('Paired design')).toBeGreaterThan(html.indexOf('独立复核'))
  expect(html).toContain('设计依据与方法比较')
  expect(html).toContain('方法推导与选用依据')
  for(const term of ['Wrong pair','Wrong route','Unrelated','干预已验证'])expect(html).not.toContain(term)
  expect(methodRecords({...data,events:data.events.slice(2)}).tests.size).toBe(0)
  ui.primary='fr';ui.secondary='en'
  const dual=await renderToString(createSSRApp(MethodDetails,{study:data,routes:[route]}))
  expect(dual).toContain('Conditions du test (Test conditions)')
  expect(dual).toContain('Fiche méthode (Method card)')
 })
 it('links observations and competing hypotheses through shared evidence and directions',()=>{
  const g=researchGraph(study)
  expect(g.edges.filter(x=>x.to==='P1').map(x=>x.from)).toEqual(['H1','H2'])
  expect(g.edges.filter(x=>x.to==='D1').map(x=>x.from)).toEqual(['P1','P2','H1'])
  expect(g.edges.filter(x=>x.from==='O1')).toHaveLength(4)
  expect(g.edges.filter(x=>x.to==='E1')).toEqual([{from:'D1',to:'E1'}])
  expect(g.edges).not.toContainEqual({from:'missing',to:'H3'})
  expect(g.index.get('E1')?.lane).toBe('I')
  expect(g.index.get('D1')?.status).not.toBe('已验证')
  expect(researchGraph({...study,validated:['D1']}).index.get('D1')?.status).toBe('已验证')
 })
 it('renders registered margins inside unresolved hypothesis evidence without a verdict override',async()=>{
  const evidence={...e('P1','H1'),n:104,n_groups:17,checks:[{name:'control_1_upper',low:-.2,high:.7,margin:.15,passed:false}]}
  const html=await renderToString(createSSRApp(EvidenceReadings,{evidence}))
  for(const term of ['n = 104','17 个独立组','对照 1 · 上界','+0.15','[-0.2, 0.7]'])expect(html).toContain(term)
  expect(html).not.toContain('已验证')
  expect(researchGraph({...study,evidence:[evidence]}).index.get('P1')?.status).toBe('U')
 })
 it('displays measured candidate comparisons and skips missing or non-finite bounds',async()=>{
  const evidence={...e('E1','H1'),kind:'intervention'}
  const evaluation={n:36,scores:{candidate:.88},metric:'accuracy',comparisons:[{against:'baseline',low:0,high:.04,delta:.03},{against:'control',low:NaN,high:1,delta:.5}]}
  const html=await renderToString(createSSRApp(EvidenceReadings,{evidence,evaluation}))
  expect(html).toContain('88%')
  expect(html).toContain('[0, 0.04]')
  expect(html).not.toContain('NaN')
  expect(await renderToString(createSSRApp(EvidenceReadings,{evidence}))).not.toContain('readings')
 })
 it('does not call a positive score validated when the intervention remains unresolved',()=>{
  const evaluation={id:'T1',stage:'target',verdict:'supported'} as Evaluation
  const result={...e('T1','H1'),kind:'intervention',direction_id:'D1'}
  expect(assessmentLabel({...study,evidence:[result]},evaluation)).toContain('未确认')
  expect(assessmentLabel({...study,evidence:[{...result,validity:'V',direction:1}]},evaluation)).toContain('未确认')
  expect(assessmentLabel({...study,evidence:[{...result,validity:'V',direction:1}],validated:['D1']},evaluation)).toBe('干预已验证')
 })
 it('shows P scores on results and visualization before any intervention exists',async()=>{
  const probe={...e('P1','H1'),n:200,n_groups:24,checks:[{name:'specialist',low:.151,high:.95,margin:.6,passed:true}]}
  const measured={...study,evidence:[probe]}
  for(const doc of [createSSRApp(ProbeResults,{study:measured,probes:[probe]}),createSSRApp(StudyViews,{study:measured,gallery:false,selection:''})]){
   const html=await renderToString(doc)
   for(const term of ['H1 claim','假设检验','+0.6','0.151','24 个独立组'])expect(html).toContain(term)
   expect(html).not.toContain('完成评分与独立复算后')
  }
  const history=await renderToString(createSSRApp(StudyViews,{study:{...measured,retired:true},gallery:false,selection:''}))
  expect(history).not.toContain('0.151')
 })
 it('supports repeated falsification and hides unrelated branches without adding edges',()=>{
  const g=researchGraph(study)
  expect(neighborhood(g,'P1',true).children.has('H3')).toBe(true)
  const v=layout(g,1120,'D1',true)
  expect(v.boxes.map(b=>b.n.id)).not.toContain('H4')
  expect(v.boxes.map(b=>b.n.id)).toContain('H2')
  expect(v.boxes.every(b=>b.x>=0&&b.y>=0&&b.x+b.w<=v.width&&b.y+b.h<=v.height)).toBe(true)
  expect(v.links.every(l=>!l.path.includes('NaN'))).toBe(true)
 })
 it('keeps engineering plans and withdrawn findings out of the scientific graph',async()=>{
  expect(researchGraph({...study,retired:true}).nodes).toEqual([])
  const html=await renderToString(createSSRApp(ResearchHub,{study}))
  for(const label of ['研究假设','检验依据','干预方向','干预验证','H3 claim','P1','D1','E1'])expect(html).toContain(label)
  expect(html).not.toContain('route-only')
 })
})
