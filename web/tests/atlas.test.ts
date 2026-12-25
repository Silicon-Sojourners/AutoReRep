import { describe,it,expect } from 'vitest'
import { project,descend,ribbons } from '../src/network'
import { names,roles } from '../src/atlas/titles'
import { methodDisplay } from '../src/atlas/inlineMath'
import { richText } from '../src/components/richText'
import type { Network } from '../src/api'

describe('Legacy method display',()=>{
 it('renders balanced command expressions including nested delimiters',()=>{
  const source='操作 (\\Psi_L,\\Psi_H) 与 (I\\in\\mathrm{Domain}(\\omega))'
  const value=methodDisplay(source)
  expect(value).toBe('操作 \\((\\Psi_L,\\Psi_H)\\) 与 \\((I\\in\\mathrm{Domain}(\\omega))\\)')
  expect(richText(value).match(/class="katex"/g)).toHaveLength(2)
 })
 it('preserves plain text, unmatched brackets, links, code and existing math',()=>{
  for(const source of [
   '文本 (X,Y) (V_L,V_H)', '未配对 (\\Psi_L', '((\\Psi_H)', '(\\Psi_L))',
   '[source](file\\alpha)', '路径 (C:\\Users\\test)', '    (\\Psi_L)',
   '\x60(\\alpha)\x60','\x60\x60\x60py\n(\\alpha)\n\x60\x60\x60',
   '\\((\\alpha)\\)', '$(\\alpha)$', '$$\n(\\alpha)\n$$', '\\[\n(\\alpha)\n\\]',
   '\\begin{aligned}\n(\\alpha)\n\\end{aligned}'
  ])expect(methodDisplay(source)).toBe(source)
 })
})

const net:Network={
 domains:[{id:'D03',title:'试验领域'},{id:'D11',title:'新领域'}],
 families:[{id:'F18',title:'新方法族'}],
 nodes:[
  {kind:'paper',id:'P',title:'匹配题目',group:'D03'},
  {kind:'unit',id:'U',title:'匹配题目',group:'D03',evidence_role:'analysis_diagnostic'},
  {kind:'unit',id:'V',title:'其他',group:'D03',evidence_role:'core_method'},
  {kind:'unit',id:'X',title:'新增',group:'D11'},
  {kind:'method',id:'M',title:'实际方法',group:'F03',executable:true},
  {kind:'method',id:'N',title:'补充方法',group:'F03',companion:'新诊断'},
  {kind:'method',id:'Q',title:'仅阅读',group:'F18'},
 ],
 edges:[
  {source:'P',target:'U',type:'provenance'},
  {source:'U',target:'M',type:'applies'},
  {source:'U',target:'N',type:'contrasts'},
  {source:'V',target:'M',type:'defines'},
  {source:'X',target:'Q',type:'diagnoses'}
 ],
 stats:{units:3,papers:1,methods:3,relations:4}
}
describe('Knowledge atlas',()=>{
 it('makes rare relations legible without assigning them extra records',()=>{
  const {flow}=project(net,{})
  flow.cells[0].count=1200
  flow.rows[0].links=1200
  flow.cols[0].links=1200
  const {paths,rows}=ribbons(flow,440)
  expect(paths[1].cell.count).toBe(1)
  expect(paths[1].h).toBe(3)
  expect(rows[1].width).toBe(3)
  expect(paths[0].h).toBeGreaterThan(80)
 })
 it('separates original sources and venue filters while retaining the linked method',()=>{
  const graph={...net,nodes:net.nodes.map(n=>n.id==='X'?{...n,collection:'frontiers26',venue:'ICML'}:n)}
  expect(project(graph,{collection:'base'}).flow.total).toBe(3)
  expect(project(graph,{collection:'ICML'}).items.map(n=>n.id)).toEqual(['X','Q'])
  expect(project(graph,{collection:'frontiers26',mode:'primary'}).flow.total).toBe(0)
 })
 it('counts each typed method link once and keeps unique unit counts separate',()=>{
  const {flow,items}=project(net,{})
  expect(flow.total).toBe(4)
  expect(items).toHaveLength(7)
  expect(flow.rows[0]).toMatchObject({id:'D03',level:'domain',count:2,links:3})
  expect(flow.cells[0].units.size).toBe(2)
  expect(flow.cells[0].types).toEqual({applies:1,contrasts:1,defines:1})
 })
 it('follows a new taxonomy without hardcoding seven domains or overwriting renamed ones',()=>{
  const label=names(net)
  expect(label('D03')).toBe('试验领域')
  expect(label('D11')).toBe('新领域')
  expect(label('F18')).toBe('新方法族')
  expect(project(net,{domain:'D11'}).flow.rows[0].id).toBe('X')
 })
 it('drills into a domain, its evidence role and then the individual units',()=>{
  const domain=descend({},project(net,{}).flow.rows[0])
  const bucket=project(net,domain).flow.rows.find(g=>g.id==='analysis_diagnostic')!
  expect(bucket.level).toBe('role')
  expect(names(net)(bucket.id)).toBe(roles()[bucket.id])
  const {flow}=project(net,descend(domain,bucket))
  expect(flow.rows[0]).toMatchObject({level:'unit',id:'U'})
  expect(flow.total).toBe(2)
 })
 it('intersects family and relation filters and follows only the correct sources',()=>{
  const {flow,items}=project(net,{domain:'D03',family:'F03',relation:'applies'})
  expect(flow.cols[0]).toMatchObject({id:'M',level:'method'})
  expect(flow.total).toBe(1)
  expect(items.map(n=>n.id)).toEqual(['P','U','M'])
  expect(project(net,{domain:'D11',family:'F03'}).items).toHaveLength(0)
 })
 it('separates experimental methods, companion diagnostics, and the rest',()=>{
  expect(project(net,{mode:'primary'}).flow.total).toBe(2)
  expect(project(net,{mode:'companion'}).methods.map(m=>m.id)).toEqual(['N'])
  expect(project(net,{mode:'primary',relation:'contrasts'}).items).toHaveLength(0)
 })
 it('context from matching papers or methods does not create search results',()=>{
  const matches=[net.nodes[0]]
  const {items,flow}=project(net,{},matches)
  expect(items.map(n=>n.id)).toEqual(['P'])
  expect(flow.total).toBe(2)
  expect(project(net,{},[net.nodes[4]]).units.map(n=>n.id)).toEqual(['U','V'])
  expect(project(net,{},[]).items).toHaveLength(0)
 })
 it('retains unlinked records and can represent an empty relation table',()=>{
  const detached={...net,edges:[]}
  expect(project(detached,{}).items.length).toBe(7)
  expect(project(detached,{domain:'D03'}).units).toHaveLength(2)
  expect(project(detached,{}).flow.total).toBe(0)
 })
 it('uses identical weight units at both ends and never allows a path to escape its group',()=>{
  const {flow}=project(net,{})
  const {paths,rows,cols}=ribbons(flow,440)
  expect(paths[0].h/paths[1].h).toBeCloseTo(3)
  for(const p of paths){
   const a=rows[p.cell.row],b=cols[p.cell.col]
   expect(p.left+p.h).toBeLessThanOrEqual(a.y+a.width+.0001)
   expect(p.right+p.h).toBeLessThanOrEqual(b.y+b.width+.0001)
   expect(p.left).toBeGreaterThanOrEqual(a.y)
   expect(p.right).toBeGreaterThanOrEqual(b.y)
  }
 })
})
