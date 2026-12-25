import { describe,it,expect,afterEach,vi } from 'vitest'
import { api,type Run,type Network,type Summary,type Audit } from '../src/api'
import {richText} from '../src/components/richText'
import { elapsed,judgment,methodLabel,paths,series } from '../src/format'
import { neighborhood,layout } from '../src/network'

describe('Connecting diagnostic evidence to the intervention',()=>{
 function scenario(){
   return {
     hypotheses:[{id:'H1',evidence:'E1'},{id:'H2',evidence:'E2'}],
     routes:[
      {hypothesis_id:'H1',candidates:[{id:'PCA',title:'主成分分析'}]},
      {hypothesis_id:'H2',candidates:[{id:'MI',title:'互信息'}]}
     ],
     directions:[{id:'D1',hypothesis_id:'H1',source:'E1',protocol:'E2A',status:'validated'}],
     validated:['D1'],
     experiments:[
      {id:'P1',hypothesis_id:'H1',kind:'prerequisite'},
      {id:'E1',hypothesis_id:'H1',kind:'hypothesis'},
      {id:'E2',hypothesis_id:'H2',kind:'hypothesis'},
      {id:'E2A',hypothesis_id:'H1',kind:'intervention',protocol:{methods:{specialist:'PCA'}}}
     ]
   } as unknown as Run
 }
 it('attributes the leave-out test to the selected hypothesis, not the last round',()=>{
   const run=scenario()
   const [one,two]=paths(run)
   expect(one.diagnostic?.id).toBe('E1')
   expect(one.test?.id).toBe('E2A')
   expect(methodLabel(run,one.test!)).toBe('主成分分析')
   expect(one.validated).toBe(true)
   expect(two.direction).toBeUndefined()
   expect(two.test).toBeUndefined()
   expect(two.diagnostic?.id).toBe('E2')
 })
 it('keeps unsuccessful, pending or unselected branches out of I',()=>{
   const run=scenario()
   run.directions[0].status='pending'
   expect(paths(run)[0].validated).toBe(false)
   run.directions[0].status='rejected'
   expect(paths(run)[0].validated).toBe(false)
   run.directions=[]
   expect(paths(run)[0].test).toBeUndefined()
 })
 it('only marks the validated subset',()=>{
   const run=scenario()
   run.validated=[]
   expect(paths(run)[0].validated).toBe(false)
 })
 it('does not turn unresolved evidence into rejection',()=>{
   expect(judgment({validity:'U',direction:null} as Audit)).toBe('证据不足')
   expect(judgment({validity:'X',direction:null} as Audit)).toBe('无效')
   expect(judgment({validity:'V',direction:1} as Audit)).toBe('支持')
 })
})
describe('Data visualisation',()=>{
 it('does not multiply reported accuracy percentages twice',()=>{
   const input=[{name:'主方法准确率',value:92.5,unit:'%'},{name:'主方法交叉熵',value:.15,unit:'nat'},{name:'基线交叉熵',value:.3,unit:'nat'}]
   expect(series(input,true)).toEqual([{label:'主方法',width:92.5,value:'92.50%'}])
   expect(series(input,false).map(d=>d.width)).toEqual([50,100])
 })
 it('retains true zero values in plots',()=>{
   expect(series([{name:'主方法交叉熵',value:0,unit:'nat'}],false)[0]).toEqual({width:0,label:'主方法',value:'0.0000'})
 })
 it('avoids reporting zero duration on short runs',()=>{
   expect(elapsed({status:'completed',created_at:'2026-12-13T00:00:00.00Z',updated_at:'2026-12-13T00:00:00.44Z'} as Summary)).toBe('< 1 秒')
 })
})
describe('Local knowledge graph',()=>{
 const graph:Network={
  nodes:[{id:'P',kind:'paper',title:'来源',group:'G'},{id:'U',kind:'unit',title:'来源',group:'G'},{id:'M',kind:'method',title:'方法',group:'F'}],
  edges:[{source:'P',target:'U',type:'provenance'},{source:'U',target:'M',type:'applies'}],
  stats:{units:1,papers:1,methods:1,relations:1}
 }
 it('keeps the selected node and its first-order connections',()=>{
  const near=neighborhood(graph,[graph.nodes[2]])
  expect(near.nodes.map(n=>n.id)).toEqual(['U','M'])
  expect(near.edges).toHaveLength(1)
  expect(neighborhood(graph,[]).nodes).toEqual([])
 })
 it('does not merge papers and units with identical names',()=>{
  expect(new Set(layout(graph).map(n=>n.id)).size).toBe(3)
 })
 it('strips frontmatter and retrieval annotations but retains equations',()=>{
   const rendered=richText('---\nid: test\n---\n<!-- chunk -->\n$X$')
   expect(rendered).not.toContain('chunk')
   expect(rendered).not.toContain('id: test')
   expect(rendered).toContain('class="katex"')
   expect(richText('~~~html\n<!-- chunk -->\n~~~')).toContain('chunk')
 })
})
describe('Local API',()=>{
 afterEach(()=>vi.unstubAllGlobals())
 it('encodes query and typed knowledge paths',async()=>{
   const fetch=vi.fn().mockResolvedValue({ok:true,json:async()=>[]})
   vi.stubGlobal('fetch',fetch)
   await api.search('A+B','method')
   expect(fetch.mock.calls[0][0]).toBe('/api/knowledge/search?q=A%2BB&kind=method')
   await api.entry('A/B')
   expect(fetch.mock.calls[1][0]).toBe('/api/knowledge/A%2FB')
 })
 it('shows server validation details',async()=>{
   vi.stubGlobal('fetch',async()=>({ok:false,json:async()=>({detail:[{msg:'缺少数据'}]})}))
   await expect(api.run('x')).rejects.toThrow('缺少数据')
 })
 it('checks the current credential without saving or sending a blank replacement',async()=>{
   const fetch=vi.fn().mockResolvedValue({ok:true,json:async()=>({ok:true,message:'ok'})})
   vi.stubGlobal('fetch',fetch)
   await api.checkSettings(' deepseek-flash ',' ')
   expect(fetch.mock.calls[0][0]).toBe('/api/settings/check')
   expect(JSON.parse(fetch.mock.calls[0][1].body)).toEqual({model:'deepseek-flash'})
   await api.checkSettings('deepseek-flash',' test ')
   expect(JSON.parse(fetch.mock.calls[1][1].body)).toEqual({model:'deepseek-flash',api_key:'test'})
 })
})
