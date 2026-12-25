import {describe,expect,it,vi,afterEach} from 'vitest'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {hasData,scope,validLimits,httpLink,score,domain,gain,closestControl,latestEvidence,projects,type Source,type Study,type RouteNode,type Evaluation} from '../src/projects/model'
import {roadmap} from '../src/projects/roadmap'
import {activity,activityKind,toolMeta,sections} from '../src/projects/actions'
import {ui} from '../src/i18n'
import {fileTree,splitDiff,visibleFile} from '../src/projects/files'
import Assessment from '../src/projects/Assessment.vue'
import ProjectDesk from '../src/projects/ProjectDesk.vue'
import ProjectShelf from '../src/projects/ProjectShelf.vue'
import PretrainedBaseline from '../src/projects/PretrainedBaseline.vue'
import Activity from '../src/projects/Activity.vue'
import {mergeStudies,searchStudies,searchSources} from '../src/projects/catalog'

const source:Source={
 id:'alpha',title:'Forecast',goal:'降低未见数据误差',files:5,venue:'ICLR',metric:'mae',dataset:'ETT',
 data_note:'不同时间段独立评分',holdout_used:false,repo_url:'https://github.com/project/repo',commit:'1234567890'
}
const node=(id:string,...parents:string[]):RouteNode=>({id,title:'节点 '+id,parents,status:'active',note:'观测'})
const result:Evaluation={
 id:'E1',node:'step',claim:'先验推导',alternative:'不同解释',control:'主动对照',prediction:'可区分预测',
 metric:'mae',stage:'diagnosis',n:80,scores:{baseline:.12,candidate:.11,control:.115,reference:.14},
 comparisons:[{against:'baseline',delta:.01,low:-.01,high:.03}],
 verdict:'unresolved',reason:'区间跨零',units:['U-01'],reviewed:true,mechanism:'contradicted',
 guards:{peak_mae:0},by_arm:{candidate:{peak_mae:.07}},prediction_test:{state:'contradicted',summary:'与预测冲突'}
}
const limits={gpu:true,cpus:4,minutes:30,rounds:3,memory_mb:6144}
const study:Study={
 ...limits,id:'study',model:'gpt-6.3-astra',created_at:'2026-01-14T14:16Z',updated_at:'2026-01-15T13:10Z',project:source,goal:'改进模型',status:'completed',
 summary:'两项结果',conclusion:'保留不确定性',usage:{requests:7,tokens:100},files:['main.py'],route:[node('step')],
 events:[{node:'step',at:'2026-01-15T11:00Z',role:'负责人',tool:'read_file',summary:'读取',detail:'main.py'},
 {node:'alt',at:'2026-01-15T13:00Z',role:'工程研究员',tool:'shell',summary:'先导运行',detail:'No errors'}],
 evaluations:[result]
}
afterEach(()=>{vi.unstubAllGlobals();ui.primary='zh';ui.secondary=''})
describe('repository research',()=>{
 it('distinguishes source-only exploration from available and previously used data',()=>{
  expect(hasData({...source,dataset:'',has_data:false})).toBe(false)
  expect(scope({...source,dataset:''})).toBe('自由探索')
  expect(scope(source)).toBe('留出可用')
  expect(scope({...source,holdout_used:true})).toBe('留出已使用')
  expect(scope({...source,assessment_id:'abc'})).toBe('评测分区已分配')
  expect(scope({...source,assessment_id:'abc'},'abc')).toBe('留出可用')
 })
 it('keeps run goals searchable apart from project defaults',()=>{
  const items=mergeStudies([],[study])
  expect(searchStudies(items,'改进模型','all',false)).toEqual(items)
  expect(searchStudies(items,'ett','all',false)).toEqual(items)
  expect(searchStudies(items,source.goal,'all',false)).toEqual([])
  expect(searchSources([source],'forecast ETT mae')).toEqual([source])
  expect(searchSources([source],source.goal)).toEqual([])
  expect(searchSources([source],'alpha')).toEqual([source])
 })
 it('does not leave a filtered-out or deleted file open in the workspace',()=>{
  expect(visibleFile(['notes','main.py'],'deleted.txt')).toBe('main.py')
  expect(visibleFile(['notes','main.py','README.md'],'main.py')).toBe('main.py')
  expect(visibleFile(['notes','main.py','README.md'],'')).toBe('README.md')
  expect(visibleFile([],'main.py')).toBe('')
 })
 it('allows superseded file and diff reads to be cancelled',async()=>{
  const fetch=vi.fn().mockResolvedValue({ok:true,json:async()=>({text:'x'})})
  vi.stubGlobal('fetch',fetch)
  const {signal}=new AbortController()
  await projects.read('a','folder/input.py',signal)
  await projects.diff('a',signal)
  expect(fetch.mock.calls.map(([,init])=>init.signal)).toEqual([signal,signal])
 })
 it('accepts only web links without embedded credentials',()=>{
  expect(httpLink('javascript:alert(1)')).toBeUndefined()
  expect(httpLink('file:///D:/x')).toBeUndefined()
  expect(httpLink('https://name:pw@host.test')).toBeUndefined()
  expect(httpLink(source.repo_url)).toBe(source.repo_url)
 })
 it('rejects missing resource controls without changing a user budget',()=>{
  expect(validLimits(limits)).toBe(true)
  for(const [key,n] of Object.entries({cpus:33,minutes:0,rounds:-1,memory_mb:1535})){
    expect(validLimits({...limits,[key]:n})).toBe(false)
  }
  expect(validLimits({...limits,rounds:2.2})).toBe(false)
 })
 it('sends only the chosen goal and budget when starting a project',async()=>{
  const call=vi.fn(async()=>new Response(JSON.stringify(study)))
  vi.stubGlobal('fetch',call)
  await projects.launch(source.id,' '+study.goal+' ',limits)
  expect(call).toHaveBeenCalledWith('/api/projects/alpha/start',expect.objectContaining({
   method:'POST',body:JSON.stringify({goal:study.goal,...limits})
  }))
 })
 it('escapes paths and preserves follow-up instructions for the same run',async()=>{
  const call=vi.fn(async()=>new Response(JSON.stringify({})))
  vi.stubGlobal('fetch',call)
  await projects.read('A','files/model + 3.py')
  await projects.resume('B','调整目标',45)
  expect(call).toHaveBeenCalledWith('/api/projects/runs/A/file?path=files%2Fmodel+%2B+3.py',expect.anything())
  expect(call).toHaveBeenCalledWith('/api/projects/runs/B/resume',expect.objectContaining({body:JSON.stringify({message:'调整目标',minutes:45})}))
 })
 it('retains both parent dependencies and distinct layers without reordering the scientific record',()=>{
  const nodes=[node('merge','B','C'),node('B','A'),node('C','A'),node('A')]
  const view=roadmap(nodes,'merge',600)
  expect(view.links.filter(l=>l.active).map(l=>l.id)).toEqual(['B→merge','C→merge'])
  expect(view.links).toHaveLength(4)
  for(const b of view.boxes)for(const parent of b.node.parents){
    const previous=view.boxes.find(n=>n.node.id===parent)!
    expect(previous.y+previous.h).toBeLessThan(b.y)
  }
  expect(nodes[0].id).toBe('merge')
  expect(view.boxes.every(box=>box.x>=0&&box.x+box.w<=view.width)).toBe(true)
 })
 it('does not synthesize parents when a prior node is missing',()=>{
  const view=roadmap([node('A','missing')],'A',250)
  expect(view.links).toEqual([])
  expect(view.boxes[0].node.id).toBe('A')
 })
 it('retains nested folders and files with the same base name',()=>{
  const tree=fileTree(['main.py','a/b/main.py','c/main.py','a/cfg.yaml'])
  expect(tree.folders).toEqual(['a/','a/b/','c/'])
  expect(tree.roots.map(r=>r.title)).toEqual(['a','c','main.py'])
  expect(tree.roots[0].children?.[0].children?.[0].key).toBe('a/b/main.py')
 })
 it('partitions unified patches, including added/deleted files and code resembling patch headers',()=>{
  const patch=splitDiff('--- a/a b.py\n+++ b/a b.py\n@@ -1 +1 @@\n--- a/note\n+++ b/note\n--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+ok\n--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-bye\n')
  expect(patch.map(x=>[x.path,x.kind,x.add,x.remove])).toEqual([['a b.py','edit',1,1],['new.py','add',1,0],['gone.py','delete',0,1]])
  expect(splitDiff('')).toEqual([])
 })
 it('shows newest activity first and scopes tools to the selected node',()=>{
  expect(activity(study.events).map(e=>e.tool)).toEqual(['shell','read_file'])
  expect(activity(study.events,'alt','shell','errors')[0].index).toBe(1)
  expect(activity(study.events,'step','shell')).toHaveLength(0)
  expect(toolMeta('unknown')[1]).toBe('unknown')
  expect(toolMeta('changes')[1]).toBe('查看变更')
 })
 it('preserves commands, readable multiline output and device telemetry separately',()=>{
  const result=JSON.stringify({output:'line1\nline2',device:'cpu',returncode:0})
  const detail=JSON.stringify({command:'python main.py'})+'\n\n'+result
  const data=sections({...study.events[1],detail})
  expect(data.input).toBe('python main.py')
  expect(data.output).toBe('line1\nline2')
  expect(data.metadata).toContain('cpu')
  expect(sections({...study.events[0],tool:'review',detail:'**独立分析**'}).markdown).toBe(true)
  expect(sections({...study.events[0],detail:'{redacted...'}).output).toBe('{redacted...')
 })
 it('shows the original fit measurement and weight provenance apart from intervention scores',async()=>{
  const pretrained={weights:['vision/model.bin','head.pt'],bytes:1572864,weight_url:'https://example.org/weights',
    baseline:{metric:'accuracy',value:.875,n:640,parameters:123456,device:'RTX 3060',peak_mb:1346,
     scores:{accuracy:.875,log_loss:.453}}}
  const html=await renderToString(createSSRApp(ProjectDesk,{study:{...study,project:{...source,pretrained},evaluations:[]},path:'run/study'}))
  for(const term of ['原模型基线','权重已加载','87.5%','仅拟合集','n = 640','123,456','RTX 3060','1346 MiB','0.453','1.5 MiB','vision/model.bin','head.pt','https://example.org/weights'])expect(html).toContain(term)
  expect(html.match(/87\.5%/g)).toHaveLength(1)
  expect(html).not.toContain('干预已验证')
  ui.primary='en';ui.secondary='fr'
  const translated=await renderToString(createSSRApp(PretrainedBaseline,{model:pretrained}))
  expect(translated).toContain('Weights loaded (Poids chargés)')
  expect(translated).toContain('Fit split only (Jeu d’ajustement uniquement)')
 })
 it('does not infer successful loading from files alone or link unsafe weight sources',async()=>{
  const model={weights:['m.pth'],bytes:1024,weight_url:'javascript:alert(1)'}
  const html=await renderToString(createSSRApp(PretrainedBaseline,{model}))
  expect(html).toContain('尚无基线测量记录')
  for(const text of ['权重已加载','javascript:','仅拟合集','未决'])expect(html).not.toContain(text)
  const old=await renderToString(createSSRApp(ProjectDesk,{study,path:'run/study'}))
  expect(old).not.toContain('原模型基线')
 })
 it('labels fit rehearsals separately in both activity filters and compact history',async()=>{
  const event=(tool:string,flag:boolean)=>({...study.events[0],tool,summary:'Formal panel',detail:JSON.stringify({rehearsal:flag})+'\n\n'+JSON.stringify({rehearsal:true})})
  const events=[event('evaluate',false),event('test_hypothesis',true),event('evaluate',true)]
  expect(events.map(activityKind)).toEqual(['evaluate','fit_hypothesis','fit_candidate'])
  expect(activity(events,'','evaluate').map(e=>e.index)).toEqual([0])
  expect(activity(events,'','fit_hypothesis').map(e=>e.index)).toEqual([1])
  expect(activity(events,'','','预演')).toHaveLength(2)
  expect(activityKind({...events[1],detail:'{"command":"rehearsal=true"}\n\n{"rehearsal":true}'})).toBe('test_hypothesis')
  const html=await renderToString(createSSRApp(Activity,{study:{...study,events},limit:2}))
  for(const term of ['干预预演','假设预演','不计入正式批次','evaluate','test_hypothesis'])expect(html).toContain(term)
  for(const term of ['评估候选方案','检验假设','Formal panel'])expect(html).not.toContain(term)
 })
 it('includes observations, reviewer notes and runtime paths without replacing the verdict',async()=>{
  const e={...result,analysis:'**独立判读**',rationale:'理论边界',reference:'独立设计',review:'复核已完成',
   telemetry:[{stage:'diagnosis',device:'GPU',peak_mb:180,seconds:10,returncode:0,executed_files:['model.py']}],
   guard_checks:[{against:'baseline',metric:'peak_mae',passed:true,delta:.06,low:.01,high:.11}]}
  const html=await renderToString(createSSRApp(Assessment,{study:{...study,evaluations:[e]}}))
  for(const x of ['未决','复核已完成','独立判读','理论边界','独立设计','model.py','180 MiB','查看约束区间'])expect(html).toContain(x)
 })
 it('plots estimates on a single scale that always contains zero',()=>{
  const scale=domain(result.comparisons)
  expect(scale(0)).toBeGreaterThan(scale(-.01))
  expect(scale(0)).toBeLessThan(scale(.03))
  expect(domain([])(0)).toBe(50)
  expect(score('accuracy',0)).toBe('0%')
  expect(score('psnr',.15)).toBe('0.15 dB')
  expect(score('mae',undefined)).toBe('—')
 })
 it('selects the independent result even when another diagnosis came later',()=>{
  const target={...result,id:'T1',stage:'target' as const}
  expect(latestEvidence([target,result])).toBe(target)
 })
 it('shows group counts and per-variable changes separately from the formal verdict',async()=>{
  const group={benefited:12,tied:4,worsened:0,group_mean_gain:.013,group_median_gain:.01,mae_reduction:{HUFL:.2,OT:-.05}}
  const descriptive={baseline:group,control:{...group,benefited:0,worsened:12},reference:group}
  const evaluated={...result,n_groups:16,descriptive}
  const render=(evaluation:Evaluation,compact=false)=>renderToString(createSSRApp(Assessment,{study:{...study,evaluations:[evaluation]},compact}))
  const html=await render(evaluated)
  for(const value of ['按独立组查看改善与退化','不改变评测结论','区间跨零','未决','flex-grow:12','flex-grow:0','+0.013','HUFL','+0.2','-0.05'])expect(html).toContain(value)
  expect(html.match(/class="split"/g)).toHaveLength(3)
  expect(html).not.toContain('由错转对')
  for(const e of [result,{...evaluated,reviewed:false},{...evaluated,verdict:'invalid'}])expect(await render(e)).not.toContain('描述性分解')
  expect(await render(evaluated,true)).not.toContain('描述性分解')
 })
 it('distinguishes classification changes per sample from accuracy gains per independent group',async()=>{
  const group={benefited:5,tied:4,worsened:1,group_mean_gain:.04,group_median_gain:0,rescued:9,lost:3,prediction_changed:15}
  const e={...result,metric:'accuracy',descriptive:{baseline:group,control:group,reference:group}}
  const html=await renderToString(createSSRApp(Assessment,{study:{...study,evaluations:[e]}}))
  for(const x of ['分类变化（按样本）','由错转对','由对转错','预测类别改变','+4 个百分点','0 个百分点'])expect(html).toContain(x)
  expect(html).not.toContain('各变量 MAE 降幅')
 })
 it('uses the smallest host-signed gain for the strongest comparator and requires all three comparisons',()=>{
  const row=result.comparisons[0]
  const complete={...result,comparisons:[row,{...row,against:'reference',delta:-.02},{...row,against:'control',delta:.002}]}
  expect(closestControl(result)).toBeUndefined()
  expect(closestControl(complete)?.against).toBe('reference')
  expect(closestControl({...complete,verdict:'invalid'})).toBeUndefined()
  expect(gain('accuracy',-.02)).toBe('-2 个百分点')
  expect(gain('psnr',.54)).toBe('+0.54 dB')
 })
 it('keeps diagnostic uncertainty separate from direction and review status',async()=>{
  const html=await renderToString(createSSRApp(Assessment,{study}))
  for(const label of ['区间跨零','已独立复算','与预测相悖','U-01','竞争对照','主动对照','0.07'])expect(html).toContain(label)
  expect(html).not.toContain('独立留出')
 })
 it('offers local replay only for recomputed evaluations and waits for an explicit click',async()=>{
  const fetch=vi.fn()
  vi.stubGlobal('fetch',fetch)
  for(const [evaluation,visible] of [[result,true],[{...result,stage:'target',id:'T1'},true],
   [{...result,reviewed:false},false],[{...result,verdict:'invalid'},false],[{...result,scores:{candidate:1}},false]] as const){
   const html=await renderToString(createSSRApp(Assessment,{study:{...study,evaluations:[evaluation]}}))
   expect(html.includes('样本对照')).toBe(visible)
  }
  expect(fetch).not.toHaveBeenCalled()
  fetch.mockResolvedValue(new Response('{}'))
  await projects.sample('A','E2',5)
  expect(fetch).toHaveBeenCalledExactlyOnceWith('/api/projects/runs/A/samples/E2?index=5',expect.objectContaining({method:'GET',body:undefined}))
 })
 it('renders invalid evaluations without invented scores',async()=>{
  const invalid={...result,verdict:'invalid',scores:{},comparisons:[],reviewed:false,reason:'运行失败',guards:undefined}
  const html=await renderToString(createSSRApp(Assessment,{study:{...study,evaluations:[invalid]}}))
  expect(html).toContain('运行失败')
  expect(html).not.toContain('已独立复算')
  expect(html).not.toContain('与预测相悖')
 })
 it('keeps archive and continuation controls available after a completed run',async()=>{
  const html=await renderToString(createSSRApp(ProjectDesk,{study,path:'projects/study'}))
  for(const value of ['继续研究','/api/projects/runs/study/bundle.zip','保留不确定性','最近操作','运行配置','Astra 6.3'])expect(html).toContain(value)
 })
 it('keeps withdrawn projects traceable while excluding resumption and formal claims',async()=>{
  const retired={...study,retired:true,summary:'重复目标跨区'}
  const list=await renderToString(createSSRApp(ProjectShelf,{items:mergeStudies([],[retired]),focus:0,showCases:false}))
  expect(list).toContain('已撤回')
  expect(list).toContain('无正式证据')
  expect(list).toContain('#run/study')
  for(const path of ['projects/study','projects/study/results']){
   const html=await renderToString(createSSRApp(ProjectDesk,{study:retired,path}))
   for(const value of ['已撤回','无正式证据','重复目标跨区','/api/projects/runs/study/bundle.zip'])expect(html).toContain(value)
   for(const value of ['继续研究','已独立复算','保留不确定性','留出可用','样本对照'])expect(html).not.toContain(value)
  }
 })
 it('renders the goal, live history and source links without preselecting methods',async()=>{
  const html=await renderToString(createSSRApp(ProjectShelf,{items:mergeStudies([],[study]),focus:0,showCases:false}))
  expect(html).toContain(study.goal)
  expect(html).toContain('#run/study')
  expect(html).not.toContain('导入工程')
  expect(html).toContain('https://github.com/project/repo')
 })
})
