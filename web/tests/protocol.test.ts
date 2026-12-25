import {afterEach,describe,expect,it} from 'vitest'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {defaults,ui} from '../src/i18n'
import {autonomousRequest,execution,materialRequest,setup,type Draft} from '../src/intake/client'
import {comparisonRows,pairedInterval,scoredResult,type Benchmark} from '../src/projects/benchmark'
import {confirmation,incompleteFields,protocolEdit,splitRows,unresolvedChoices,type SourceProtocol} from '../src/projects/protocol'
import {galleryBatches} from '../src/projects/samples'
import StudyComparison from '../src/projects/StudyComparison.vue'
import StudyCompute from '../src/intake/StudyCompute.vue'
import ProtocolReview from '../src/projects/ProtocolReview.vue'
import type {Study} from '../src/projects/model'
import {researchGraph} from '../src/lab/researchGraph'

const source:SourceProtocol={
 revision:3,status:'pending',origin:'paper',assisted:false,warnings:[],
 inputs:{metric:'mse',split_origin:'provided',rows:{fit:20,target:10},groups:{fit:20,target:10}},
 constraints:{seed:0,metric:'mae'},
 fields:[
  {key:'training',label:'Training',status:'conflict',value:'20 epochs',evidence:[{kind:'paper',path:'p.pdf',page:6,line:12,quote:'20 epochs'}]},
  {key:'split',label:'Split',status:'missing',value:'',evidence:[]}
 ]
}
const benchmark:Benchmark={
 name:'Example',status:'scored',policy:'Use train only.',train_count:20,test_count:10,validation_count:0,metric:'accuracy',seed:0,limitations:[],
 result:{n:10,metric:'accuracy',baseline:{accuracy:.9,balanced_accuracy:.9,macro_f1:.89,log_loss:.24},candidate:{accuracy:.8,balanced_accuracy:.8,macro_f1:.8,log_loss:.37},delta:-.1,low:-.4,high:.2,improved:1,harmed:2,p_value:1,
  per_class:[{name:'First',n:5,baseline_correct:5,candidate_correct:3}],seconds:3,peak_mb:1024},
 review:'Separate assessment'
}
const study={id:'example',project:{metric:'accuracy'},evaluations:[],source_protocol:{...source,status:'confirmed',comparison:{status:'unverified',missing:['selection'],mismatches:[]}},benchmark} as unknown as Study
afterEach(()=>Object.assign(ui,defaults()))
describe('source review',()=>{
 it('keeps an optional paper and private manifest out of compatibility mode and drops stale manifests',()=>{
  const input=setup()
  const temp=new FormData()
  for(const key of ['manifest','paper','data'] as const){
   temp.set(key,new Blob(['text']),key)
   input.files[key]=temp.get(key) as File
  }
  input.dataset='digits'
  expect(materialRequest(input).has('manifest')).toBe(false)
  input.dataset='npz'
  expect(materialRequest(input).get('manifest')).toBe(input.files.manifest)
  expect(materialRequest(input).get('paper')).toBe(input.files.paper)
  expect(materialRequest(input,false).has('manifest')).toBe(false)
  expect(materialRequest(input,false).has('paper')).toBe(false)
 })
 it('requires a conflict reason, keeps seed zero, and sends only edits against this revision',()=>{
  const edit=protocolEdit(source)
  expect(incompleteFields(source,edit)).toHaveLength(2)
  edit.values.split=' original test '
  expect(()=>confirmation(source,edit)).toThrow()
  expect(edit.values.training).toBe('')
  edit.values.training='20 epochs'
  edit.reasons.training=' Paper p. 6 '
  edit.constraints.epochs=20
  expect(confirmation(source,edit)).toEqual({confirmed:true,revision:3,values:{training:'20 epochs',split:'original test'},reasons:{training:'Paper p. 6'},constraints:{seed:0,metric:'mae',epochs:20}})
  expect(source.constraints).not.toHaveProperty('epochs')
  edit.constraints.shots=0
  expect(()=>confirmation(source,edit)).toThrow()
  delete edit.constraints.shots
  edit.constraints.batch_size=0
  expect(()=>confirmation(source,edit)).toThrow()
  expect(splitRows(source).map(r=>r.n)).toEqual([20,10])
 })
 it('uses train / validation / test names for original partitions without a pilot',()=>{
  const data={...source.inputs!,rows:{fit:112,pilot:0,diagnosis:28,target:2005}}
  expect(splitRows({...source,inputs:data}).map(r=>r.label)).toEqual(['训练','验证','测试'])
  expect(splitRows({...source,inputs:{...data,rows:{...data.rows,pilot:5}}}).map(r=>r.label)).toEqual(['训练','预试','诊断','留出'])
 })
 it('distinguishes source comparison from training-only work before launch',async()=>{
  const ready:SourceProtocol={...source,status:'confirmed',constraints:{...source.constraints,test_batch_size:8},inputs:{...source.inputs!,reference_interface:true}}
  const screen=(protocol:SourceProtocol,metric?:'mae'|'mse')=>renderToString(createSSRApp(StudyCompute,{plan:execution(),goal:'optimize',protocol,metric}))
  const output=await screen(ready)
  expect(output).toContain('指定测试分区 · 一次对比')
  expect(output).not.toContain('诊断批次上限')
  expect(await screen(ready,'mse')).toContain('选择的指标与原评测不一致')
  expect(await screen({...ready,status:'pending'})).toContain('评测配置待核对')
  expect(await screen(source)).toContain('pretrained.py')
 })
 it('preserves a registered metric across stale local selections',()=>{
  const draft={source_protocol:source,directions:[{id:'a',kind:'analyze',title:'A'},{id:'i',kind:'intervene',title:'I'}]} as Draft
  expect(autonomousRequest(draft,'i',execution())).not.toHaveProperty('metric')
  draft.source_protocol={...source,status:'confirmed'}
  expect(autonomousRequest(draft,'a',execution())).not.toHaveProperty('metric')
  expect(autonomousRequest(draft,'i',execution()).metric).toBe('mae')
  expect(autonomousRequest(draft,'i',execution(),'mse').metric).toBe('mae')
 })
 it('marks generated splits exploratory before launch',async()=>{
  ui.primary='fr'
  const html=await renderToString(createSSRApp(ProtocolReview,{draftId:'x',source:{...source,inputs:{metric:'mse',split_origin:'generated'}}}))
  expect(html).toContain('exploration uniquement')
  expect(html).toContain('role')
  expect(html).toContain('groups')
  const draft={dataset:'npz',source_protocol:{...source,inputs:{metric:'mse',split_origin:'generated'}},materials:[{kind:'code'}],directions:[{id:'i',kind:'intervene',title:'Trial'}]} as Draft
  expect(autonomousRequest(draft,'i',execution())).toHaveProperty('exploration_only',true)
  expect(autonomousRequest({...draft,source_protocol:source},'i',execution())).not.toHaveProperty('exploration_only')
 })
})
describe('source training settings',()=>{
 const paper:SourceProtocol={...source,constraints:{seed:0,metric:'accuracy'},fields:[
  {key:'samples',label:'Samples',value:'Use the original partition.',status:'candidate',evidence:[{kind:'paper',path:'p.pdf',page:8,line:12,quote:'4 shots per class.'}]}
 ]}
 it('keeps unknown settings out of requests and accepts scientific notation without rounding',()=>{
  const edit=protocolEdit(paper)
  expect(confirmation(paper,edit).constraints).toEqual({seed:0,metric:'accuracy'})
  Object.assign(edit.constraints,{optimizer:'  AdamW ',scheduler:'CosineAnnealingLR',learning_rate:' 2.5E-07 ',weight_decay:'0'})
  expect(confirmation(paper,edit).constraints).toEqual({seed:0,metric:'accuracy',optimizer:'AdamW',scheduler:'CosineAnnealingLR',learning_rate:2.5e-7,weight_decay:0})
  edit.constraints.learning_rate=' '
  edit.constraints.weight_decay='.05'
  expect(confirmation(paper,edit).constraints).toMatchObject({weight_decay:0.05})
  expect(confirmation(paper,edit).constraints).not.toHaveProperty('learning_rate')
 })
 it('rejects invalid values instead of coercing them into a usable rate',()=>{
  for(const value of ['-1e-7','1e999','1e-999','1,200','3e','0x20',NaN,Infinity]){
   const edit=protocolEdit(paper)
   edit.constraints.learning_rate=value
   expect(()=>confirmation(paper,edit)).toThrow('学习率')
  }
  const edit=protocolEdit(paper)
  edit.constraints.optimizer='x'.repeat(80)
  expect(confirmation(paper,edit).constraints.optimizer).toHaveLength(80)
  edit.constraints.scheduler='x'.repeat(81)
  expect(()=>confirmation(paper,edit)).toThrow('学习率调度器')
 })
 it('keeps documented values locked, including zero and a supplied seed under conflicting code',()=>{
  const p={...paper,constraints:{...paper.constraints,learning_rate:0,optimizer:'SGD',weight_decay:1e-9,scheduler:'StepLR'},choices:{seed:[0,7]}}
  const edit=protocolEdit(p)
  expect(confirmation(p,edit).constraints).toEqual(p.constraints)
  edit.constraints.seed=7
  expect(()=>confirmation(p,edit)).toThrow('随机种子')
  edit.constraints.seed=0
  edit.constraints.learning_rate='1e-4'
  expect(()=>confirmation(p,edit)).toThrow('学习率')
 })
 it('requires a metric and resolves conflicts exclusively from documented options',()=>{
  const p={...paper,constraints:{},choices:{optimizer:['Adam','SGD'],learning_rate:[0,.01]}}
  const edit=protocolEdit(p)
  expect(unresolvedChoices(p,edit)).toEqual(['metric','optimizer','learning_rate'])
  expect(()=>confirmation(p,edit)).toThrow('原评测指标')
  Object.assign(edit.constraints,{metric:'accuracy',optimizer:'AdamW',learning_rate:0})
  expect(()=>confirmation(p,edit)).toThrow('优化器')
  edit.constraints.optimizer='Adam'
  expect(confirmation(p,edit).constraints).toEqual({metric:'accuracy',optimizer:'Adam',learning_rate:0})
 })
 it('never applies a paper quota without an explicit selection and task-specific citation',()=>{
  const p={...paper,choices:{shots:[4]}}
  const edit=protocolEdit(p)
  expect(confirmation(p,edit).constraints).not.toHaveProperty('shots')
  edit.constraints.shots=4
  expect(incompleteFields(p,edit).map(f=>f.key)).toEqual(['samples'])
  expect(()=>confirmation(p,edit)).toThrow()
  edit.reasons.samples='The dataset and target match the four-shot experiment in Table 2.'
  expect(confirmation(p,edit)).toMatchObject({constraints:{shots:4},reasons:edit.reasons})
  expect(()=>confirmation(paper,edit)).toThrow('每类样本数')
  edit.constraints.shots=5
  expect(()=>confirmation(p,edit)).toThrow('每类样本数')
 })
})
describe('independent comparison',()=>{
 it('renders measurements and review separately without claiming intervention validation',async()=>{
  ui.secondary='en'
  const html=await renderToString(createSSRApp(StudyComparison,{study,full:true}))
  for(const text of ['-10','90%','80%','McNemar','Separate assessment','Macro F1','Comparability unverified','独立审阅','First'])expect(html).toContain(text)
  expect(html).not.toContain('干预已验证')
  expect(comparisonRows(benchmark.result!).map(row=>row.delta)).toEqual(['-10 个百分点 (pp)','-10 个百分点 (pp)','-9 个百分点 (pp)','-0.13'])
 })
 it.each([
  ['mse',.3,.2,'+0.1','[-0.1, +0.2]'],
  ['mae',.3,.2,'+0.1','[-0.1, +0.2]'],
  ['miou',.6,.7,'+0.1','[-0.1, +0.2]'],
  ['psnr',30,30.1,'+0.1 dB','[-0.1, +0.2] dB']
 ] as const)('uses native units and oriented gain for %s',async(metric,a,b,delta,interval)=>{
  const r={...benchmark.result!,metric,baseline:{[metric]:a,rmse:.7},candidate:{[metric]:b,rmse:.6},delta:.1,low:-.1,high:.2,p_value:null,per_class:[],groups:4}
  const item={...study,benchmark:{...benchmark,metric,result:r}}
  expect(comparisonRows(r).map(row=>row.delta)).toEqual([delta,'+0.1'])
  expect(pairedInterval(r)).toBe(interval)
  expect(galleryBatches(item)).toContainEqual({stage:'benchmark',id:'F1',metric,n:10})
  const html=await renderToString(createSSRApp(StudyComparison,{study:item,full:true}))
  expect(html).toContain('改善样本')
  expect(html).not.toContain('McNemar')
  expect(html).not.toContain('按类别核对正确数')
 })
 it('exposes only complete test rows as F1, separately from intervention holdouts',()=>{
  expect(galleryBatches(study)).toEqual([{stage:'benchmark',id:'F1',metric:'accuracy',n:10}])
  for(const status of ['exploring','frozen','failed'] as const)expect(galleryBatches({...study,benchmark:{...benchmark,status}})).toEqual([])
  expect(galleryBatches({...study,retired:true})).toEqual([])
  expect(scoredResult({...benchmark,test_count:11})).toBeUndefined()
  expect(scoredResult({...benchmark,metric:'mae'})).toBeUndefined()
 })
 it('connects a scored comparison to its stated hypothesis without adding a mechanism verdict',async()=>{
  const design={hypothesis:'H1',cards:['U1/M3'],derivation:'Fit-only estimate',rival:'Baseline',falsifier:'Failed check'}
  const item={...study,benchmark:{...benchmark,design},hypotheses:[{id:'H1',claim:'Example',status:'open'}]} as Study
  const graph=researchGraph(item)
  expect(graph.edges).toContainEqual({from:'H1',to:'F1'})
  expect(graph.index.get('F1')?.evidence).toBeUndefined()
  expect(graph.index.get('F1')?.intervention).toBeUndefined()
  expect(researchGraph({...item,benchmark:{...benchmark,design,status:'frozen'}}).index.has('F1')).toBe(false)
  const html=await renderToString(createSSRApp(StudyComparison,{study:item,full:true}))
  expect(html).toContain('Fit-only estimate')
  expect(html).toContain('M3')
 })
 it('does not show protocol data on older or withdrawn studies',async()=>{
  for(const item of [{...study,retired:true},{...study,source_protocol:undefined,benchmark:undefined}]){
   const html=await renderToString(createSSRApp(StudyComparison,{study:item,full:true}))
   expect(html).not.toContain('实验协议与来源')
   expect(html).not.toContain('Separate assessment')
  }
 })
})
