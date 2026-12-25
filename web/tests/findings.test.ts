import {afterEach,describe,it,expect} from 'vitest'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {ui} from '../src/i18n'
import ResearchHub from '../src/lab/ResearchHub.vue'
import {layout,researchGraph} from '../src/lab/researchGraph'
import ControlRehearsals from '../src/projects/ControlRehearsals.vue'
import EvidenceOverview from '../src/projects/EvidenceOverview.vue'
import ProbeResults from '../src/projects/ProbeResults.vue'
import ProjectShelf from '../src/projects/ProjectShelf.vue'
import ResearchProcess from '../src/projects/ResearchProcess.vue'
import {rehearsals} from '../src/projects/actions'
import {mergeStudies} from '../src/projects/catalog'
import {resumeMessage,routeLabel,type Action,type Evidence,type Study} from '../src/projects/model'
import {panelReading,recordedPerformance} from '../src/projects/performance'

const probe:Evidence={id:'P2',hypothesis:'H1',route:'R1',site:'layer',parents:[],kind:'hypothesis',summary:'P2 · failed control',
 validity:'X',level:null,direction:null,gate:false,protocol:'matched pair',n:350,n_groups:350,
 means:{specialist:-3.5252,baseline:-3.7442},
 checks:[{name:'control_1_upper',low:-.341,high:-.0818,passed:false,margin:-.2099}],
 performance:{metric:'neg_mae',status:'supported',effect:.219,minimum:.12,low:.118,high:.321},
 design:{status:'repair',issues:['control_1_upper'],action:'Rebuild the paired null.'}}
const study={id:'s',project:{title:'Model',dataset:'Grid'},events:[],status:'completed',goal:'Improve accuracy',evaluations:[],
 performance:{status:'supported',panels:['P2'],target:'untested'},
 hypotheses:[{id:'H1',claim:'An explanation',status:'unresolved',site:'layer',parents:[],observations:[]}],evidence:[probe]} as unknown as Study
afterEach(()=>{ui.primary='zh';ui.secondary=''})

describe('performance is scoped to the measured contrast',()=>{
 it('keeps the latest of four readings on screen and preserves minimum node height',()=>{
  const g=researchGraph({...study,evidence:[1,2,3,4].map(i=>({...probe,id:'P'+i}))})
  expect(layout(g,1200,'',false,530).height).toBeLessThanOrEqual(530)
  expect(layout(g,1200,'P4',false,320).boxes.every(b=>b.h>=92)).toBe(true)
 })
 it('shows numeric support and preserves control and attribution issues in the graph',async()=>{
  const html=await renderToString(createSSRApp(ResearchHub,{study}))
  for(const term of ['性能获支持','机制待补证','对照需修订','独立留出','尚未测试','+0.219','MAE'])expect(html).toContain(term)
  for(const term of ['证据无效','干预已验证','机制获支持'])expect(html).not.toContain(term)
  expect(researchGraph(study).index.get('P2')?.status).toBe('X')
  expect(routeLabel('limited')).toBe('路线待调整')
  expect(recordedPerformance({...study,performance:undefined})).toEqual(study.performance)
  expect(recordedPerformance({...study,performance:undefined,evidence:[]})).toBeUndefined()
 })
 it('shows the adjusted interval and unshifted gain separately from the original margin',async()=>{
  const html=await renderToString(createSSRApp(ProbeResults,{study,probes:[probe]}))
  for(const term of ['3.5252','3.7442','+0.219','[0.118, 0.321]','0.12','下界还没有超过','原始判定 X','对照 1 · 上界','-0.2099','Rebuild the paired null.','P2 · failed control'])expect(html).toContain(term)
  for(const term of ['-3.5252','-3.7442','干预已验证'])expect(html).not.toContain(term)
 })
 it('does not promote a point estimate whose interval contains zero',async()=>{
  const weak={...probe,performance:{...probe.performance!,status:'promising' as const,low:-.15}}
  const html=await renderToString(createSSRApp(ProbeResults,{study,probes:[weak]}))
  expect(html).toContain('正向趋势')
  expect(html).toContain('区间包含零')
  expect(html).not.toContain('性能获支持')
  expect(panelReading({...probe,performance:{...probe.performance!,high:NaN}})).toBeUndefined()
  expect(panelReading({...probe,kind:'intervention'})).toBeUndefined()
 })
 it('keeps score signs, percentage points and loss units consistent',()=>{
  expect(panelReading({...probe,performance:{...probe.performance!,metric:'neg_log_loss'}})?.label).toBe('NLL ↓')
  expect(panelReading(probe)?.gainLabel).toBe('MAE 降幅')
  expect(panelReading({...probe,performance:{...probe.performance!,metric:'psnr'}})?.gainLabel).toBe('PSNR 增益')
  const accuracy=panelReading({...probe,means:{specialist:.712,baseline:.702},performance:{...probe.performance!,metric:'accuracy',effect:.01,low:.005,high:.015}})
  expect(accuracy).toMatchObject({effect:'+1',interval:'[0.5, 1.5]',unit:' 个百分点',method:'71.2%',rival:'70.2%'})
 })
 it('reports post-hoc top-1 gains and native loss separately from the registered NLL probe',async()=>{
  const scores={specialist:{accuracy:.732,balanced_accuracy:.64,log_loss:.918},baseline:{accuracy:.71,balanced_accuracy:.55,log_loss:1.052}}
  const classification={...probe,means:{specialist:-.918,baseline:-1.052},
   performance:{...probe.performance!,metric:'neg_log_loss',effect:.134},
   task_scores:{metric:'accuracy',scores,gains:{log_loss:.134,accuracy:.022},guard_declines:[]}}
  const html=await renderToString(createSSRApp(ProbeResults,{study,probes:[classification]}))
  for(const term of ['事后统计','同批已锁定预测','比较对象','不计入正式判定','Top-1 准确率','73.2%','71%','+2.2 个百分点','宏召回率','64%','55%','+9 个百分点','对数损失','NLL ↓'])expect(html).toContain(term)
  expect(html).not.toContain('未与原模型比较')
  expect(html.indexOf('Top-1 准确率')).toBeLessThan(html.indexOf('对数损失'))
  expect(html).not.toContain('干预已验证')
 })
 it('shows adverse guards without inventing missing measurements',async()=>{
  const scores={specialist:{mae:3.5252,peak_mae:4.38},baseline:{mae:3.7442,peak_mae:3.8}}
  const control_exposure=[{name:'control_1',mean_abs_change:.0000506,max_abs_change:.000449,exact_matches:{A:'specialist'}}]
  const forecast={...probe,task_scores:{metric:'mae',scores,gains:{mae:.219,peak_mae:-.58,missing:1},guard_declines:['peak_mae'],control_exposure}}
  const html=await renderToString(createSSRApp(ProbeResults,{study,probes:[forecast]}))
  for(const term of ['峰值 MAE','约束','-0.58','退化','性能获支持'])expect(html).toContain(term)
  expect(html).not.toContain('missing')
  expect(html).toContain('0.0000506')
  expect(html).toContain('A = 主方法')
  expect(await renderToString(createSSRApp(ProbeResults,{study,probes:[probe]}))).not.toContain('事后统计')
 })
 it('distinguishes target outcomes, translates UI labels and suppresses withdrawn findings',async()=>{
  const show=(item:Study)=>renderToString(createSSRApp(EvidenceOverview,{study:item}))
  expect(await show({...study,retired:true})).not.toContain('性能获支持')
  ui.primary='fr';ui.secondary='en'
  const html=await show({...study,performance:{...study.performance!,target:'tested'}})
  expect(html).toContain('Gain étayé (Performance supported)')
  expect(html).toContain('Testée sans confirmation (Tested without support)')
  expect(html).not.toContain('Intervention validated')
 })
 it('follows the current hypothesis across conflicting measurements and separates descriptive and functional support',async()=>{
  const formal={...probe,validity:'V',direction:1,level:'F'}
  const show=(status:string,items:Evidence[])=>renderToString(createSSRApp(EvidenceOverview,{study:{...study,evidence:items,hypotheses:[{...study.hypotheses![0],status}]}}))
  expect(await show('supported',[formal])).toContain('功能获支持')
  expect(await show('supported',[{...formal,level:'D'}])).toContain('描述获支持')
  const conflict=await show('unresolved',[{...formal,id:'P1',direction:-1},formal])
  expect(conflict).toContain('待补证')
  expect(conflict).not.toContain('功能获支持')
 })
 it('keeps the project list aligned with the workbench and supports the original goal on resume',async()=>{
  const items=mergeStudies([],[{...study,updated_at:'2026-01-01T00:00:00Z'}])
  const html=await renderToString(createSSRApp(ProjectShelf,{items,focus:0,showCases:false}))
  expect(html).toContain('性能获支持')
  expect(html).toContain('尚未测试')
  expect(resumeMessage(study,' ')).toBe(study.goal)
  expect(resumeMessage({...study,status:'paused'},'')).toBe('')
  expect(resumeMessage(study,' Refine the goal ')).toBe('Refine the goal')
 })
})

describe('fit diagnostics stay attached to the selected route',()=>{
 it('opens the active revision even after a formal decision, with separate evidence and context links',async()=>{
  const first={...study.hypotheses![0],prediction:'Current prediction',parents:['H2','P2'],context_ids:['K3','note']}
  const old={...first,id:'H2',parents:[],context_ids:[],status:'active',prediction:'Earlier prediction'}
  const previous={...probe,hypothesis:old.id}
  const revision={...study,route:[],active_hypothesis:first.id,hypotheses:[first,old],evidence:[previous]}
  const show=(selection?:string)=>renderToString(createSSRApp(ResearchProcess,{study:revision,selection}))
  const html=await show()
  for(const term of ['当前 · 机制待补证','历史分支','Current prediction','修订来源','仅作参考','K3','note'])expect(html).toContain(term)
  expect(html).not.toContain('Earlier prediction')
  expect(await show('P2')).toContain('Earlier prediction')
  const graph=researchGraph(revision)
  expect(graph.index.get('H2')?.status).toBe('历史分支')
  expect(graph.index.get('H1')?.status).toBe('当前 · 机制待补证')
  expect(graph.index.get('H1')?.references).toEqual(['H2','P2'])
 })
 const result={route:'R1',hypothesis:'H1',control_review:{decision:'reroute',pairs:[{name:'control_1',fit_pattern:'offset_beyond_noise',difference:.64,tolerance:.08,repair:'Check for an ablation.'}]},
  task_preview:{gains:{mae:.05,peak_mae:-.579},guard_declines:['peak_mae']}}
 const event=(value:unknown,fit=true)=>({tool:'test_hypothesis',summary:'Fit rehearsal · check',detail:JSON.stringify({rehearsal:fit})+'\n\n'+JSON.stringify(value)}) as Action
 it('shows the matched issue, fit-only scope and guard trade-off, with no formal verdict',async()=>{
  const events=[event(result),event(result,false),event({...result,route:'R2'}),event({...result,hypothesis:'H2'}),event('truncated')]
  expect(rehearsals(events,'H1','R1')).toEqual([result])
  const html=await renderToString(createSSRApp(ControlRehearsals,{study:{...study,events},hypothesis:'H1',route:'R1'}))
  for(const term of ['仅拟合数据','建议重设对照','超出噪声范围','+0.64','±0.08','Check for an ablation.','-0.579','约束指标下降'])expect(html).toContain(term)
  expect(html).not.toContain('性能获支持')
 })
})
