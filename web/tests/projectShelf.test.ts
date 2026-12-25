import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {afterEach,describe,expect,it} from 'vitest'
import type {Summary} from '../src/api'
import {defaults,ui} from '../src/i18n'
import {mergeStudies} from '../src/projects/catalog'
import {defaultTab,projectRow,scoreText,shelfResult,shelfTabs,visibleProjects,type ShelfLocation,type ProjectResult} from '../src/projects/shelf'
import ProjectShelf from '../src/projects/ProjectShelf.vue'
import Records from '../src/components/Records.vue'

const study=(id:string,extra:Partial<Summary>={})=>({
  id,title:'Study '+id,question:'Improve accuracy',dataset:'kmnist',status:'completed',model:'model',
  lab_kind:'autonomous',updated_at:'2026-12-20T02:00:00Z',summary:'Measured',...extra
} as Summary)
const results:ProjectResult={basis:'replication',status:'positive',metric:'accuracy',baseline:.743,candidate:.743532,
  delta:.000532,low:-.000887,high:.002128,n_seeds:3,positive_seeds:3}
const scored={status:'scored',name:'Primary test',metric:'accuracy',test_count:100,
  outcome:{baseline:.71,candidate:.85,seed:17,development:true,replication_mean:-.012}} as const
const row=(extra:Partial<Summary>)=>mergeStudies([study('a',extra)],[])[0]
const filter:ShelfLocation={tab:'all',selected:'',query:'',state:'all',basis:'all',result:'all',source:'all',order:'name',top:0}
const render=(items:Summary[],resume?:ShelfLocation)=>renderToString(createSSRApp(ProjectShelf,{items:mergeStudies(items,[]),focus:0,showCases:false,resume}))
afterEach(()=>Object.assign(ui,defaults()))
describe('project result browsing',()=>{
  it('keeps the source coverage visible beside gains, even for a legacy subset',async()=>{
    const source_protocol={status:'confirmed' as const,constraints:{shots:16},inputs:{rows:{fit:32}}}
    const html=await render([study('a',{benchmark:scored,project_result:results,source_protocol})])
    expect(html).toContain('训练样本 32 · 每类 16 例 · 训练集覆盖范围待核对')
    expect(html).not.toContain('原训练集已核齐')
  })
  it('uses independent replication, never falls back to a favorable development difference',()=>{
    expect(shelfResult(row({benchmark:scored}))).toMatchObject({status:'negative',delta:-.012,basis:'replication'})
    const incomplete={...scored,outcome:{...scored.outcome,replication_mean:undefined}}
    expect(shelfResult(row({benchmark:incomplete})).status).toBe('unknown')
    expect(shelfResult(row({benchmark:{...scored,status:'frozen'}})).status).toBe('unknown')
    expect(shelfResult(row({benchmark:scored,project_result:results}))).toEqual(results)
    expect(shelfResult(row({retired:true,project_result:results})).status).toBe('unknown')
    expect(shelfResult(row({status:'paused',project_result:results})).status).toBe('unknown')
    expect(shelfResult(row({benchmark:scored,project_result:{basis:'none',status:'unknown'}})).status).toBe('unknown')
  })
  it('does not infer independent support on old or fit-only studies',()=>{
    expect(projectRow(row({performance:{status:'supported',panels:['P1'],target:'untested'}}))).toMatchObject({positive:true,label:'诊断信号'})
    expect(projectRow(row({project_result:{basis:'probe',status:'supported'}})).label).toBe('诊断信号')
    const test={...scored,outcome:{baseline:.71,candidate:.85}}
    expect(projectRow(row({benchmark:test}))).toMatchObject({positive:true,label:'正向信号'})
    expect(projectRow(row({benchmark:{...test,metric:'log_loss'}}))).toMatchObject({positive:false,label:'回落'})
    expect(projectRow(row({project_result:{basis:'test',status:'supported'}})).label).toBe('独立支持')
  })
  it('shows units, intervals, and seed count only where valid',()=>{
    expect(scoreText(results)).toMatchObject({gain:'+0.0532',unit:'pp',interval:'[-0.0887, +0.2128]',seeds:'3 / 3',pair:{a:'74.3%',b:'74.35%'}})
    expect(scoreText({...results,metric:'psnr',delta:.12,low:2,high:1,positive_seeds:4})).toMatchObject({gain:'+0.12',unit:'dB',interval:'',seeds:''})
    expect(scoreText({...results,basis:'test',delta:NaN,candidate:Infinity})).toMatchObject({gain:'',pair:undefined,seeds:''})
  })
  it('keeps all filters composable, separates archived records, and prioritizes pins',()=>{
    const items=mergeStudies([
      study('10',{project_result:results}),study('2',{project_result:results}),
      study('3',{project_result:results,archived:true}),study('7',{status:'running'}),
      study('9',{project_result:{status:'flat',basis:'test'}}),study('4',{status:'queued'})
    ],[]).map(projectRow)
    const pins=new Set(['3','9']),groups=shelfTabs(items,pins)
    expect(defaultTab(groups)).toBe('positive')
    expect(groups.positive.map(r=>r.id)).toEqual(['10','2'])
    expect(groups.archived.map(r=>r.id)).toEqual(['3'])
    expect(groups.pinned.map(r=>r.id)).toEqual(['9'])
    expect(groups.live.map(r=>r.id)).toEqual(['7','4'])
    expect(defaultTab(shelfTabs(groups.live,pins))).toBe('live')
    expect(defaultTab(shelfTabs(groups.archived,pins))).toBe('archived')
    expect(visibleProjects(groups.all,pins,filter).map(r=>r.id)).toEqual(['9','2','4','7','10'])
    expect(visibleProjects(groups.all,pins,{...filter,basis:'replication',query:'kmnist improve',state:'completed',source:'current'}).map(r=>r.id)).toEqual(['2','10'])
    expect(visibleProjects(groups.all,pins,{...filter,state:'paused'})).toEqual([])
    expect(visibleProjects(groups.all,pins,{...filter,result:'flat'}).map(r=>r.id)).toEqual(['9'])
  })
  it('renders every matching project, the selection, and evidence links without paging',async()=>{
    const projects=Array.from({length:31},(_,i)=>study(String(i),{benchmark:scored,project_result:results}))
    const html=await render([...projects,study('paused',{status:'paused'})],{...filter,tab:'positive',selected:'27'})
    expect(html.match(/class="pick"/g)).toHaveLength(31)
    for(const term of ['#run/27/evidence/F1','#run/27/hub','+0.0532','[-0.0887, +0.2128]','3 / 3','正向信号'])expect(html).toContain(term)
    for(const term of ['ant-pagination','#run/paused','独立支持','71%','85%'])expect(html).not.toContain(term)
    const all=await render([study('paused',{status:'paused'}),...projects],{...filter,selected:'paused'})
    expect(all).toContain('#run/paused')
  })
  it('uses the selected interface language across navigation and results',async()=>{
    ui.primary='en'
    const items=[study('a',{project_result:{...results,status:'supported'}})]
    const html=await render(items)
    for(const term of ['Positive','Compact list','Replication mean','Supported','View results'])expect(html).toContain(term)
    expect(html).not.toContain('正向结果')
    ui.primary='fr';ui.secondary='en'
    expect(await render(items)).toContain('Étayé (Supported)')
  })
  it('removes paging from previous case collections too',async()=>{
    const items=Array.from({length:20},(_,i)=>study(String(i),{lab_kind:'pretrained',engine:'openlab'}))
    const html=await renderToString(createSSRApp(Records,{items,papers:true}))
    expect(html).toContain('#run/19/evidence')
    expect(html).not.toContain('ant-pagination')
  })
})
