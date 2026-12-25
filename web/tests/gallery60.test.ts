import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {describe,it,expect,afterEach,vi} from 'vitest'
import {api,type Run,type Summary} from '../src/api'
import {defaults,ui} from '../src/i18n'
import {verifiedDemo} from '../src/lab/views'
import {classChange,curatorText,lossChange,mediaUrl,outcome,splitName,traces,validBox,visiblePanels,type Gallery,type Panel} from '../src/gallery/model'
import {richText} from '../src/components/richText'
import Records from '../src/components/Records.vue'
import SampleGallery from '../src/gallery/SampleGallery.vue'
import GalleryAsset from '../src/gallery/GalleryAsset.vue'
import GalleryPreview from '../src/gallery/GalleryPreview.vue'
import CalibrationScores from '../src/lab/CalibrationScores.vue'
import FitDecision from '../src/lab/FitDecision.vue'
import {accuracy,percentagePoints} from '../src/lab/calibration'
import type {LabAudit,Notebook} from '../src/lab/model'

const run={id:'paper',title:'Example',dataset:'npz',engine:'openlab',engine_version:'6.0',status:'completed',lab:{kind:'pretrained',trials:[],target:null}} as unknown as Run
const example:Gallery={
 title:'Out-of-sample panel',split:'holdout',source:'Example classifier',n:800,selection:'First records',
 components:[
  {id:'sample',kind:'image',title:'Input'},
  {id:'map',kind:'heatmap',title:'Response'},
  {id:'before',kind:'bars',title:'Top 3',domain:[0,1]},
  {id:'after',kind:'bars',title:'Adjusted',domain:[0,1]},
 ],
 samples:[
  {id:'a',truth:'X',baseline:'Y',candidate:'X',before:1.4,after:.8,views:{
   sample:{url:'/api/runs/paper/files/sample.jpg'},
   map:{url:'/api/runs/paper/files/response.jpg'},
   before:{values:[.4,.32,.2],labels:['Y','X','Z']},after:{values:[.55,.3,.1],labels:['X','Y','Z']},
  }},
  {id:'b',truth:'Z',baseline:'Z',candidate:'Y',before:.2,after:1.2,views:{}}
 ]
}
afterEach(()=>{Object.assign(ui,defaults());vi.unstubAllGlobals()})
describe('research results · 6.0',()=>{
 it('shows curator keys as column names while preserving formulae for KaTeX',()=>{
  const source='留出集 $n=4000$ 的 log loss，参见 true_probability 与 loss 视图。status 为 supported。'
  const html=richText(curatorText(source))
  expect(html).toContain('katex')
  expect(html).toContain('真值类别概率')
  expect(html).toContain('逐例损失')
  expect(html).not.toMatch(/true_probability|log loss|status|supported/)
  expect(curatorText('$log_loss$')).toBe('$log_loss$')
 })
 it('retains sub-tenth percentage point changes against the same two views',()=>{
  expect(accuracy(.62925)).toBe('62.925%')
  expect(percentagePoints({baseline:.61,control:.62925,candidate:.629})).toBe('-0.025 个百分点')
  expect(percentagePoints({baseline:.61,control:.629,candidate:.629})).toBe('0 个百分点')
  expect(percentagePoints(undefined)).toBeUndefined()
 })
 it('displays log loss and top-1 separately and keeps intervals attached to loss only',async()=>{
  const audit={scores:{baseline:1.9,control:1.6,candidate:1.55,reference:6.8},top1:{baseline:.5,control:.51,candidate:.51},comparisons:[{against:'control',delta:.05,low:-.011,high:.09}]} as LabAudit
  const html=await renderToString(createSSRApp(CalibrationScores,{audit,full:true}))
  for(const text of ['单视图','双视图 · 未校准','双视图 · 干预','50.00%','51.00%','0 个百分点','[-0.011, 0.09]','判定采用对数损失'])expect(html).toContain(text)
 })
 it('distinguishes fit-only selection from evaluation and shows weaker alternatives',async()=>{
  const discovery={fit:{fit_split:[10,10]},selection:{choice:'scale',weights:[1.25],extra_se:.02,failed_examples:2,holdback:{original:1.22,control:1.12,scale:1.01,proposed:1}}} as NonNullable<Notebook['discovery']>
  const html=await renderToString(createSSRApp(FitDecision,{discovery}))
  expect(html).toContain('全局温度校正')
  expect(html).toContain('+0.01')
  expect(html).toContain('0.02')
  expect(html).toContain('10 / 10')
 })
 it('shows the diagnosis when no holdout exists and never counts it as independent support',async()=>{
  const item={...run,lab_kind:'pretrained',holdout:null,diagnosis:{n:3000,validity:'U',direction:null,level:null,metric:'log_loss',scores:{baseline:1.1,control:1.09,candidate:1.08},top1:{baseline:.8,control:.81,candidate:.81}}} as unknown as Summary
  const html=await renderToString(createSSRApp(Records,{papers:true,items:[item]}))
  for(const text of ['诊断','Top-1','3000','1.09'])expect(html).toContain(text)
  expect(verifiedDemo(item)).toBe(false)
 })
 it('keeps optional curation separate from the read-only request',async()=>{
  const fetch=vi.fn().mockImplementation(()=>Promise.resolve(new Response(JSON.stringify(example))))
  vi.stubGlobal('fetch',fetch)
  await api.gallery('paper')
  expect(fetch).toHaveBeenCalledTimes(1)
  expect(fetch).toHaveBeenCalledWith('/api/runs/paper/gallery',expect.objectContaining({method:'GET'}))
  await api.gallery('paper',true)
  expect(fetch).toHaveBeenLastCalledWith('/api/runs/paper/gallery',expect.objectContaining({method:'POST',body:undefined}))
 })
 it('uses local images from this run without accepting remote or executable input',()=>{
  for(const path of ['https://domain/a','//domain/a','javascript:x','data:image/svg+xml;base64,YQ==','/api/runs/other/img','/api/runs/paper/%2e%2e/other/image.png']){
   expect(mediaUrl('paper',path)).toBeUndefined()
  }
  for(const path of ['/api/runs/paper/gallery/a.png','data:image/jpeg;base64,YQ=='])expect(mediaUrl('paper',path)).toEqual(path)
 })
 it('rejects unsupported panel kinds and does not synthesize absent columns',()=>{
  const unsupported=[{id:'sample',kind:'script',title:'Payload'},{id:'absent',kind:'image',title:'None'}] as Panel[]
  expect(visiblePanels({...example,components:unsupported})).toEqual([])
  expect(visiblePanels(example)).toHaveLength(4)
 })
 it('keeps tied, worsened, unknown and improved rows separate',()=>{
  expect(example.samples.map(s=>outcome(s))).toEqual(['better','worse'])
  expect(lossChange(example.samples[1])).toBeCloseTo(1)
  expect(outcome({id:'s',before:0,after:0,views:{}})).toEqual('flat')
  expect(outcome({id:'s',before:0,views:{}})).toEqual('unknown')
  expect(outcome({id:'s',before:0,after:NaN,views:{}})).toEqual('unknown')
  expect(splitName('diagnostic')).not.toEqual(splitName('holdout'))
  expect(splitName(undefined)).not.toEqual(splitName('test'))
 })
 it('uses explicit ranges for comparable scores and keeps actual outliers visible',()=>{
  expect(traces([.4,.3],[0,1])).toMatchObject({lo:0,hi:1})
  expect(traces([.4,1.25],[0,1])).toMatchObject({lo:.4,hi:1.25})
  expect(traces([[-5,-2],[0,2]])).toMatchObject({lo:-5,hi:2})
  expect(traces([NaN])).toBeUndefined()
  expect(traces([[]])).toBeUndefined()
 })
 it('distinguishes class correction from a change in confidence, even if two classes share a name',()=>{
  const row={...example.samples[0],truth:'X',baseline:'X',candidate:'X',truth_index:2,baseline_index:1,candidate_index:2}
  expect(classChange(row)).toBe('纠正误判')
  expect(classChange({...row,candidate_index:3})).toBe('仍然误判')
  expect(classChange({...row,baseline_index:2,candidate_index:4})).toBe('新增误判')
  expect(classChange({...row,baseline_index:2})).toBe('均正确')
  expect(classChange(example.samples[0])).toBeUndefined()
 })
 it('renders both improved and adverse samples, distinguishes selection and split sizes',async()=>{
  const html=await renderToString(createSSRApp(SampleGallery,{run,gallery:example}))
  for(const text of ['独立留出','Example classifier','n = 800','展示 2','First records','-0.6','+1','损失降低','损失升高','sample.jpg','response.jpg','40.0%','55.0%','未记录'])expect(html).toContain(text)
  expect(html).not.toMatch(/NaN|undefined|Infinity/)
 })
 it('renders the original sample pair without adding generated images to the study page',async()=>{
  const html=await renderToString(createSSRApp(GalleryPreview,{run:'paper',gallery:example}))
  expect(html).toContain('Example classifier')
  expect(html.match(/<img /g)).toHaveLength(2)
  expect(html).toContain('a · Input')
  expect(html).toContain('a · Response')
 })
 it('appends an agent-selected focus panel without discarding input or control displays',async()=>{
  const gallery={...example,components:[...example.components!,{id:'focus',kind:'bars',title:'True label'}],samples:example.samples.map(s=>({...s,views:{...s.views,focus:{values:[.345,.825],labels:['baseline','candidate']}}}))} as Gallery
  const html=await renderToString(createSSRApp(SampleGallery,{run,gallery}))
  expect(html).toContain('True label')
  expect(html).toContain('sample.jpg')
  expect(html).toContain('0.825')
 })
 it('renders a useful empty state without pretending diagnostic scores are test data',async()=>{
  const html=await renderToString(createSSRApp(SampleGallery,{run,gallery:{samples:[],summary:'No samples recorded'}}))
  expect(html).toContain('No samples recorded')
  expect(html).not.toContain('独立留出')
  expect(html).not.toContain('损失变化')
 })
 it('uses only normalized annotations and includes a matching overlay',async()=>{
  const b={x:.1,y:.2,w:.8,h:.6,label:'name'}
  expect(validBox(b)).toBe(true)
  expect(validBox({...b,x:.5})).toBe(false)
  expect(validBox({...b,h:-.2})).toBe(false)
  const html=await renderToString(createSSRApp(GalleryAsset,{run:run.id,panel:{title:'Boxes',id:'b',kind:'boxes'},asset:{url:'/api/runs/paper/x.png',boxes:[b]}}))
  expect(html).toContain('<rect')
  expect(html).toContain('name')
 })
 it('supports interactive points, isotropic projections, sampled traces and measured heatmaps',async()=>{
  for(const kind of ['cloud','gaussian','series','heatmap'] as const){
   const html=await renderToString(createSSRApp(GalleryAsset,{run:run.id,large:true,panel:{title:'Data',id:'s',kind},asset:{values:[[0,1],[1,0]],points:[[1,2,3,32,64,128,1,.75]]}}))
   expect(html).toContain(kind==='series'?'<polyline':'<canvas')
   if(kind==='gaussian')expect(html).toContain('各向同性高斯投影')
  }
 })
 it('displays bilingual controls and correctly labels diagnostic samples',async()=>{
  ui.primary='fr';ui.secondary='en'
  const html=await renderToString(createSSRApp(SampleGallery,{run,gallery:{...example,split:'diagnostic'}}))
  expect(html).toContain('Jeu de diagnostic (Diagnostic set)')
  expect(html).toContain('Résultats (Results)')
 })
 it('uses the current release first and retains prior positive studies with version filtering',async()=>{
  const s={...run,title:'Study 6',holdout:{reviewed:false,n:172,validity:'V',level:'A',direction:1,scores:{baseline:.8,candidate:.4,control:.7}}} as Summary
  const old={...s,title:'Study 5',id:'old',engine_version:'5.9'}
  expect(verifiedDemo(old)).toBe(true)
  expect(verifiedDemo(s)).toBe(true)
  expect(verifiedDemo({...s,holdout:{...s.holdout!,reviewed:true}})).toBe(false)
  const html=await renderToString(createSSRApp(Records,{demo:true,items:[old,s]}))
  expect(html).toContain('Study 6')
  expect(html).not.toContain('Study 5')
  expect(html).toContain('v5.9')
 })
 it('retains failed and unscored papers without promoting them to positive demonstrations',async()=>{
  const good={...run,lab_kind:'pretrained',title:'Test model',holdout:{reviewed:false,n:160,validity:'V',level:'A',direction:1,metric:'log_loss',scores:{baseline:1,candidate:.85,control:.98}}} as Summary
  const blank={...good,id:'missing',title:'No score',holdout:null}
  const review={...good,id:'reviewed',title:'Follow up',holdout:{...good.holdout!,reviewed:true}}
  const html=await renderToString(createSSRApp(Records,{papers:true,items:[good,blank,review,{...run,id:'old'}]}))
  for(const text of ['Test model','No score','Follow up','未进入留出','见复核','-15.00%','#run/paper/gallery','#run/missing/evidence'])expect(html).toContain(text)
  expect(html).not.toContain('#run/old')
  expect(html.match(/state supported/g)).toHaveLength(1)
 })
})

