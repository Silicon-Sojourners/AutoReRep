import {afterEach,describe,expect,it} from 'vitest'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {defaults,ui} from '../src/i18n'
import type {Summary} from '../src/api'
import {autonomousRequest,execution,materialRequest,normalize,setup,unresolvedSettings,type Draft} from '../src/intake/client'
import {protocolEdit,trainingScope,type SourceProtocol} from '../src/projects/protocol'
import {mergeStudies,projectTitle} from '../src/projects/catalog'
import StudyCompute from '../src/intake/StudyCompute.vue'
import ProtocolReview from '../src/projects/ProtocolReview.vue'
import EntryTrace from '../src/lab/EntryTrace.vue'
import {nativeCoverage,type NativeTrace} from '../src/lab/model'

const source:SourceProtocol={
 revision:1,status:'pending',origin:'project',assisted:true,warnings:[],
 inputs:{split_origin:'provided',rows:{fit:32,target:137},metric:'accuracy',reference_interface:true},
 fields:[{key:'evaluation',label:'Evaluation',status:'candidate',evidence:[],value:'accuracy'}],
}
const draft:Draft={
 id:'study',dataset:'npz',seed:null,task:'classification',summary:'',materials:[],metric:'accuracy',
 directions:[{id:'a',kind:'analyze',title:'Check',success:'',scope:'',objective:''},{id:'i',kind:'intervene',title:'Improve',success:'',scope:'',objective:''}],
 messages:[],run_id:null,source_protocol:source
}
afterEach(()=>Object.assign(ui,defaults()))

describe('Imported experiments preserve source settings',()=>{
 it('separates training input, unique observed rows and repeated passes',async()=>{
  const trace:NativeTrace={calls:[],loaders:[],steps:4,backward:4,batches:4,learning_rates:[0],epochs:2,fit_rows:16,validation_rows:0}
  expect(nativeCoverage(trace)).toContain('训练覆盖未核实')
  const measured={...trace,fit_input_rows:24,validation_input_rows:0,fit_coverage:'partial' as const,forward_rows:32}
  const html=await renderToString(createSSRApp(EntryTrace,{trace:measured}))
  for(const text of ['传入训练 24','传入验证 0','训练前向累计去重 16 / 24','前向含重复 32'])expect(html).toContain(text)
  expect(nativeCoverage({...measured,fit_rows:0})).toContain('0 / 24')
  expect(nativeCoverage({...measured,fit_coverage:'unverified'})).not.toContain('16 / 24')
 })
 it('does not fill the seed or epoch count at either hand-off',()=>{
  const input=setup(),plan=execution()
  expect(setup({lab_kind:'autonomous',seed:17} as Summary).seed).toBeUndefined()
  expect(input.dataset).toBe('npz')
  expect(materialRequest(input).has('seed')).toBe(false)
  expect(materialRequest({...input,seed:0}).get('seed')).toBe('0')
  expect(plan.resources).not.toHaveProperty('epochs')
  plan.resources.epochs=77
  expect(normalize(plan.resources)).not.toHaveProperty('epochs')
  plan.resources.torch=true
  expect(normalize(plan.resources).epochs).toBe(77)
  expect(autonomousRequest(draft,'i',plan).resources).not.toHaveProperty('epochs')
 })
 it('submits the source population separately and omits stale manifests',()=>{
  const input=setup(),files=new FormData()
  for(const kind of ['population','manifest'] as const){
   files.set(kind,new Blob([kind]),kind+'.json')
   input.files[kind]=files.get(kind) as File
  }
  for(const kind of ['population','manifest'] as const){
   expect(materialRequest(input).get(kind)).toBe(input.files[kind])
   expect(materialRequest(input,false).has(kind)).toBe(false)
   expect(materialRequest({...input,dataset:'wine'}).has(kind)).toBe(false)
  }
 })
 it('does not infer an optimization metric from the task or an uncited draft',()=>{
  expect(autonomousRequest(draft,'i',execution())).not.toHaveProperty('metric')
  expect(protocolEdit(source).values.evaluation).toBe('')
  expect(unresolvedSettings(draft,draft.directions[1])).toEqual(['实验协议','测试批大小','随机种子','主指标'])
  expect(unresolvedSettings(draft,draft.directions[0])).toEqual([])
  const checked={...draft,source_protocol:{...source,status:'confirmed' as const,constraints:{seed:0,metric:'MAE'}}}
  expect(unresolvedSettings(checked,draft.directions[1])).toEqual(['测试批大小'])
  expect(unresolvedSettings({...checked,source_protocol:{...checked.source_protocol,constraints:{...checked.source_protocol.constraints,test_batch_size:13}}},draft.directions[1])).toEqual([])
  expect(autonomousRequest(checked,'i',execution()).metric).toBe('mae')
  expect(unresolvedSettings({...draft,seed:0},draft.directions[1],'mse')).toContain('实验协议')
  expect(unresolvedSettings({...checked,seed:2},draft.directions[1],'mse')).toEqual(['测试批大小','种子冲突','原评测指标'])
 })
 it('keeps a supplied partition distinct from the verified source population',async()=>{
  const p={...source,status:'confirmed' as const,constraints:{shots:16}}
  expect(trainingScope(p)).toBe('训练样本 32 · 每类 16 例 · 训练集覆盖范围待核对')
  const info={kind:'transfer' as const,train_rows:32,source_rows:200,note:''}
  const partial={...p,coverage:{...info,status:'unverified' as const}}
  const html=await renderToString(createSSRApp(ProtocolReview,{source:partial}))
  expect(html).toContain('迁移评测 · 训练样本 32 / 200 · 每类 16 例 · 训练集覆盖范围待核对')
  expect(html).not.toContain('原训练集已核齐')
  const screen=await renderToString(createSSRApp(StudyCompute,{plan:execution(),goal:'intervene',protocol:partial}))
  expect(screen).toContain('原评测指标待核对')
  expect(screen).not.toContain('原测试集')
  expect(trainingScope({...p,coverage:{...info,kind:'source',status:'paper_few_shot'}})).toContain('论文明定少样本')
  expect(trainingScope({...p,coverage:{...info,source_rows:32,status:'full'}})).toContain('原训练集已核齐')
  ui.primary='en'
  expect(trainingScope(p)).toContain('Training coverage unverified')
  ui.primary='fr'
  expect(trainingScope(p)).toContain('Couverture à vérifier')
 })
 it('hides obsolete shot counts from probe titles without rewriting historical records',()=>{
  const item={title:'BiomedCoOp · DermaMNIST 16-shot',lab_kind:'autonomous',project_result:{basis:'probe',status:'positive'}} as Summary
  expect(projectTitle(item)).toBe('BiomedCoOp · DermaMNIST')
  const entry=mergeStudies([item],[])[0]
  expect(entry.title).toBe('BiomedCoOp · DermaMNIST')
  expect(entry.hint).not.toContain('16-shot')
  expect(item.title).toContain('16-shot')
  expect(projectTitle({...item,project_result:{basis:'test',status:'supported'}})).toBe(item.title)
 })
})

