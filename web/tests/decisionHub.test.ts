import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {afterEach,describe,expect,it} from 'vitest'
import ResearchHub from '../src/lab/ResearchHub.vue'
import {layout,researchGraph,neighborhood} from '../src/lab/researchGraph'
import {defaults,ui} from '../src/i18n'
import {chosenStep,closureSummary,decisionFor,validationLabel,verdictText,type HubDecision} from '../src/projects/hub'
import {fitReading,resultNode,trialFor} from '../src/projects/studyResults'
import {milestones,replayJournal} from '../src/projects/playback'
import type {Study} from '../src/projects/model'
import DecisionRecord from '../src/projects/DecisionRecord.vue'
import StudyFindings from '../src/projects/StudyFindings.vue'
import ResearchProcess from '../src/projects/ResearchProcess.vue'
import ResearchSamples from '../src/projects/ResearchSamples.vue'
import RunScore from '../src/projects/RunScore.vue'

const render=(c:Parameters<typeof createSSRApp>[0],props:Record<string,unknown>)=>renderToString(createSSRApp(c,props))
const first:HubDecision={id:'J1',hypothesis:'H1',trial:'D1',evidence:'E1',parents:['H1','D1','E1'],
  validity:'V',level:'D',direction:-1,action:'narrow',reason:'Signed evidence',choice:'revise',
  next_hypothesis:'H3',rationale:'A testable alternative',gate:false,allowed:['close','revise']}
function fixture():Study{
 const fit={baseline:45,candidate:44,wins:1,losses:3,interval:null,n:17,scope:'cross_fit'}
 const target={baseline:22,candidate:27,wins:35,losses:2,n:425,interval:[1,7],scope:'target'}
 const hypotheses=['H1','H2','H3'].map(id=>({id,status:'open',parents:id==='H3'?['H1','E1','D1']:[],claim:id+' claim',site:'layer',observations:['O1']}))
 const trials=hypotheses.filter(h=>h.id!=='H2').map((h,i)=>({
  id:'D'+(i+1),hypothesis:h.id,units:['U1/M1'],forecast:'Forecast',formula:'z',role:i?'control':'specialist',
  parents:i?['J1',h.id]:[h.id],title:'Method '+h.id,result:fit,code:'z',
  bundle:{eligible:false,reason:'No confirmation yet'},expected:i?'worse':'better'
 }))
 const j2={...first,id:'J2',evidence:'E2',trial:'D2',hypothesis:'H3',parents:['H3','D2','E2'],choice:'freeze',selected:'D1',
  auxiliary:true,audit:{baseline:45,candidate:44,interval:null,gain:-1,prediction_match:true},controls:[{reference:'D1',baseline:44,candidate:44,gain:0}]}
 const final={...first,id:'J3',evidence:'I1',trial:'I1',parents:['H1','D1','I1'],choice:'close',direction:1,next_hypothesis:undefined}
 const decisions=[{...first},j2,final]
 const evidence=decisions.map(d=>({id:d.evidence,direction_id:d.trial==='I1'?'D1':d.trial,kind:'performance',
  hypothesis:d.hypothesis,parents:d.parents.filter(id=>id!==d.evidence),summary:d.reason,validity:d.validity,level:d.level,direction:d.direction}))
 const event={at:'',role:'',summary:'done',node:'H1',detail:'{}\n\n[{"unit_id":"U1","method_id":"M1"}]'}
 return {id:'case',status:'completed',grounding:{observations:[{id:'O1',title:'Sample',finding:'Seen',sites:['layer']}]},
  hypotheses,hub:{status:'reported',decisions},evidence,route:[],active_hypothesis:'H1',prerequisites:[{id:'K1',hypothesis:'H1',method:'M1'}],
  events:['read_units','route_methods','measure_candidate','interpret_trial','hub_decision'].map(tool=>({...event,tool})),
  project:{id:'example',dataset:'Example'},evaluations:[{id:'I1',stage:'target',result:target}],
  directions:trials.map(d=>({id:d.id,status:'measured',hypothesis:d.hypothesis,site:'layer'})),
  study_results:{trials,selected:'D1',train_count:17,test_count:425,sample_count:425,metric:'accuracy',higher:true,unit:'%',final:target}
 } as unknown as Study
}
afterEach(()=>Object.assign(ui,defaults()))
describe('Evidence decisions in the workbench',()=>{
 it('retains both the audit and the subsequent choice without inventing a branch for a switch',()=>{
  const s=fixture(),g=researchGraph(s)
  const edges=g.edges.map(e=>e.from+'→'+e.to)
  for(const path of ['H1→C1','C1→D1','D1→E1','E1→J1','J1→H3','H3→C2','C2→D2','J1→D2','D2→E2','E2→J2','J2→I1','D1→I1','I1→J3'])expect(edges).toContain(path)
  expect(edges).not.toContain('D2→I1')
  expect(edges).not.toContain('C2→D1')
  expect(g.index.has('K1')).toBe(false)
  expect(g.index.get('C1')?.source?.checks[0].id).toBe('K1')
  expect(g.index.get('C2')?.source?.checks).toEqual([])
  expect(g.index.get('J3')?.lane).toBe('I')
  expect(chosenStep(s.hub!.decisions[1])).toContain('D1')
  expect(neighborhood(g,'J1',true).children.has('I1')).toBe(true)
  s.hub!.decisions[0].choice='switch'
  expect(researchGraph(s).edges).not.toContainEqual({from:'J1',to:'H3'})
  expect(researchGraph({...s,retired:true}).nodes).toEqual([])
 })
 it('keeps paired nodes within the board and retains navigation when focused',()=>{
  const g=researchGraph(fixture())
  for(const [w,h,focus] of [[970,355,false],[1310,560,true],[1770,750,false]] as const){
   const v=layout(g,w,'J1',focus,h)
   expect(v.columns.map(c=>c.lane)).toEqual(['O','H','K','D','E','I'])
   expect(v.width).toBeLessThanOrEqual(w)
   const lines=v.links.map(l=>l.id)
   expect(lines).toContain('J1→H3')
   expect(lines).not.toContain('D1→H3')
   expect(lines).not.toContain('H1→H3')
   expect(lines).toContain('D1→I1')
   expect(v.links.every(l=>!l.path.includes('NaN'))).toBe(true)
   expect(v.boxes.some(b=>b.n.id==='J1'&&b.paired)).toBe(true)
   for(const [i,a] of v.boxes.entries()){
    expect(a.x+a.w<=v.width&&a.y+a.h<=v.height).toBe(true)
    for(const b of v.boxes.slice(i+1)) expect(a.x+a.w<=b.x||b.x+b.w<=a.x||a.y+a.h<=b.y||b.y+b.h<=a.y).toBe(true)
   }
  }
 })
 it('preserves the selected candidate, test data and actual fit-only control',async()=>{
  const s=fixture()
  expect(resultNode(s)).toBe('I1')
  expect(decisionFor(s,'I1')?.id).toBe('J3')
  expect(trialFor(s,'E2')?.id).toBe('D2')
  expect(trialFor(s,'J3')?.id).toBe('D1')
  const html=await render(StudyFindings,{study:s,results:s.study_results,selection:'J2'})
  for(const label of ['目标集已测 · 干预未确认','22%','27%','45%','44%','D2 · Method H3','事前方向','未作独立确认','辅助方案','符合事前预测方向'])expect(html).toContain(label)
  const graph=await render(ResearchHub,{study:s})
  for(const label of ['审计与决策','J3','E2','+5 个百分点','修订假设'])expect(graph).toContain(label)
  const process=await render(ResearchProcess,{study:s,selection:'J2'})
  expect(process).toContain('H3 claim')
  expect(process).toContain('D2 → J2')
  expect(milestones(replayJournal(s)).map(e=>e.tool)).toContain('hub_decision')
 })
 it('never infers an actionable result from a score, a gate or an unrelated receipt',()=>{
  const s=fixture()
  const target=s.evidence!.at(-1)!
  s.hub!.status='validated'
  s.validated=['D1']
  Object.assign(target,{gate:true,validity:'V',direction:1})
  expect(validationLabel(s)).not.toContain('已验证')
  Object.assign(target,{kind:'intervention',level:'A',direction_id:'D2'})
  expect(validationLabel(s)).not.toContain('已验证')
  target.direction_id='D1'
  expect(validationLabel(s)).toContain('干预已验证')
  expect(verdictText({...first,validity:'U'})).toBe('证据待补')
  expect(verdictText({...first,validity:'X'})).toBe('协议需修复')
  expect(verdictText({...first,auxiliary:true,role:'control'})).toBe('对照方案退化')
  expect(verdictText({...first,auxiliary:true,role:'confirmation',direction:1})).toBe('复核方案改善')
  expect(chosenStep({...first,choice:undefined})).toBe('建议 · 收窄范围')
 })
 it('distinguishes early closure from an assessment in progress and never requests withheld samples',async()=>{
  const s=fixture(),r=s.study_results!
  delete r.final
  delete r.selected
  s.hub!.status='closed'
  s.hub!.reason='No discriminating test remains'
  s.evaluations=[]
  s.evidence!.pop()
  s.hub!.decisions.pop()
  expect(closureSummary(s)).toContain('未锁定候选')
  for(const [language,text] of [['zh','未开启目标集'],['fr','test non ouvert'],['en','target unopened']] as const){
   ui.primary=language
   const html=await render(StudyFindings,{study:s,results:r,selection:''})
   expect(html).toContain(text)
   expect(html).toContain(s.hub!.reason)
   expect(html).not.toContain('27%')
   expect(await render(ResearchSamples,{study:s,results:r})).not.toContain('research-samples/')
  }
 })
 it('separates missing readings from actual zero and never fabricates a pass',async()=>{
  const d={...first,audit:{scope:'fit',baseline:0,validity:'X',reason:'Lost receipt',stable:false},controls:[]}
  const html=await render(DecisionRecord,{decision:d,unit:'%'})
  expect(html).toContain('Lost receipt')
  expect(html).toContain('0%')
  expect(html).toContain('—')
  expect(html).not.toContain('NaN')
  expect(html).not.toContain('稳定性')
 })
 it('does not compute a gain against an absent measurement',async()=>{
  const s=fixture()
  Object.assign(s.study_results!.final!,{baseline:null,interval:null,wins:null,losses:0})
  const html=await render(RunScore,{study:s,results:s.study_results})
  expect(html).not.toContain('NaN')
  expect(html).not.toContain('+27')
  expect(html).toContain('—')
  expect(html).toContain('27%')
 })
 it('uses a later paired interval only for a matching measurement and shows every trial on closure',async()=>{
  const s=fixture(),r=s.study_results!
  const trial=r.trials[0],d=s.hub!.decisions[0]
  d.audit={scope:'cross_fit',baseline:45,candidate:44,n:17,interval:[-2,-.25]}
  expect(fitReading(trial,d).interval).toEqual([-2,-.25])
  expect(fitReading(trial,{...d,audit:{...d.audit,scope:'target'}}).interval).toBeNull()
  expect(fitReading(trial,{...d,audit:{...d.audit,candidate:40}}).interval).toBeNull()
  expect(fitReading(trial,{...d,hypothesis:'H3'}).interval).toBeNull()
  expect(trial.result.interval).toBeNull()
  delete r.selected
  delete r.final
  s.hub!.status='closed'
  const html=await render(RunScore,{study:s,results:r,compact:true})
  for(const text of ['D1','D2','[-2, -0.25]','未开启目标集'])expect(html).toContain(text)
 })
})
