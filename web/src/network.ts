import type { Entry, Network } from './api'

export interface Scope {collection?:string,domain?:string,role?:string,family?:string,relation?:string,mode?:'primary'|'companion'}
export interface Group {
  id:string
  level:'domain'|'role'|'family'|'method'|'unit'
  count:number
  links:number
}
export interface Cell {row:number,col:number,count:number,units:Set<string>,types:Record<string,number>}
export interface Flow {rows:Group[],cols:Group[],cells:Cell[],total:number}
type Edge=Network['edges'][number]
export function neighborhood(graph:Network, hits?:Entry[]) {
  if(!hits) return graph
  const selected=new Set(hits.map(n=>n.id))
  const visible=new Set(selected)
  const edges=graph.edges.filter(e=>selected.has(e.source)||selected.has(e.target))
  edges.forEach(e=>{visible.add(e.source);visible.add(e.target)})
  return {...graph,nodes:graph.nodes.filter(n=>visible.has(n.id)), edges}
}

export function layout(graph:Network) {
  const byId=new Map(graph.nodes.map(n=>[n.id,{...n,links:0}]))
  for(const e of graph.edges){
    if(e.type==='provenance')continue
    const a=byId.get(e.source),b=byId.get(e.target)
    if(a&&b){a.links++;b.links++}
  }
  return Array.from(byId.values())
}

// Scope the unit → method table first. A source paper follows the unit only through its provenance edge.
// A hit may be a paper, unit or method. Its neighbours supply context, never extra search hits.
export function project(graph:Network,s:Scope,hits?:Entry[]){
  const nodes=layout(graph),index=new Map(nodes.map(n=>[n.id,n]))
  const hitsById=hits&&new Set(hits.map(h=>h.id))
  const matched=(id:string)=>!hitsById||hitsById.has(id)
  const byPaper=new Set(graph.edges.filter(e=>e.type==='provenance'&&matched(e.source)).map(e=>e.target))
  const inCollection=(n:Entry)=>!s.collection||(s.collection==='base'?!n.collection:n.venue===s.collection||n.collection===s.collection)
  const acceptsUnit=(n:Entry)=>inCollection(n)&&(!s.domain||s.domain===n.group)&&(s.role===undefined||(n.evidence_role||'')===s.role)
  const acceptsMethod=(n:Entry)=>(!s.family||s.family===n.group)&&(!s.mode||(s.mode==='primary'?n.executable:n.companion))
  const ids=new Set<string>()
  const edges:Edge[]=[]
  for(const e of graph.edges){
    const u=index.get(e.source),m=index.get(e.target)
    if(u?.kind!=='unit'||m?.kind!=='method'||!acceptsUnit(u)||!acceptsMethod(m))continue
    if(s.relation&&e.type!==s.relation)continue
    if(!matched(u.id)&&!matched(m.id)&&!byPaper.has(u.id))continue
    ids.add(u.id);ids.add(m.id);edges.push(e)
  }
  // Include isolated records, even if a new import has no links yet.
  if(!s.relation){
    for(const n of nodes){
      if(n.kind==='unit'&&!s.family&&!s.mode&&acceptsUnit(n)&&(matched(n.id)||byPaper.has(n.id)))ids.add(n.id)
      if(n.kind==='method'&&!s.domain&&!s.collection&&!s.role&&acceptsMethod(n)&&matched(n.id))ids.add(n.id)
      if(n.kind==='paper'&&!s.role&&inCollection(n)&&!s.domain&&!s.family&&!s.mode&&matched(n.id))ids.add(n.id)
    }
  }
  for(const e of graph.edges) if(e.type==='provenance'&&ids.has(e.target))ids.add(e.source)
  const visible=nodes.filter(n=>ids.has(n.id))
  const items:Entry[]=hits?hits.filter(n=>ids.has(n.id)).map(n=>({...index.get(n.id),...n})):visible
  const units=visible.filter(n=>n.kind==='unit'),methods=visible.filter(n=>n.kind==='method')
  const showRoles=s.domain&&s.role===undefined&&units.some(n=>n.evidence_role)
  const rowId=(u:Entry)=>!s.domain?u.group:showRoles?u.evidence_role||'':u.id
  const colId=(m:Entry)=>s.family?m.id:m.group
  function groups(entries:Entry[],key:(e:Entry)=>string,level:Group['level']){
    const groups=new Map<string,Group>()
    for(const entry of entries){
      const id=key(entry)
      if(!groups.has(id))groups.set(id,{id,level,count:0,links:0})
      const group=groups.get(id)!
      group.count++
    }
    const roles=['foundational_definition','core_method','analysis_diagnostic','benchmark_failure']
    const rank=(id:string)=>level==='role'&&roles.includes(id)?roles.indexOf(id):roles.length
    return Array.from(groups.values()).sort((a,b)=>rank(a.id)-rank(b.id)||a.id.localeCompare(b.id,'zh-CN',{numeric:true}))
  }
  const rows=groups(units,rowId,!s.domain?'domain':showRoles?'role':'unit')
  const cols=groups(methods,colId,s.family?'method':'family')
  const rowIndex=new Map(rows.map((g,i)=>[g.id,i])),colIndex=new Map(cols.map((g,i)=>[g.id,i]))
  const table=new Map<number,Cell>()
  for(const e of edges){
    const row=rowIndex.get(rowId(index.get(e.source)!))!
    const col=colIndex.get(colId(index.get(e.target)!))!
    const key=row*cols.length+col
    if(!table.has(key))table.set(key,{row,col,count:0,units:new Set(),types:Object.create(null)})
    const cell=table.get(key)!
    cell.count++;cell.units.add(e.source)
    cell.types[e.type]=(cell.types[e.type]??0)+1
    rows[row].links++;cols[col].links++
  }
  const cells=Array.from(table.values()).sort((a,b)=>a.row-b.row||a.col-b.col)
  return {items,flow:{rows,cols,cells,total:edges.length},units,methods}
}

export function descend(scope:Scope,group:Group):Scope{
  if(group.level==='domain')return {...scope,domain:group.id,role:undefined}
  if(group.level==='role')return {...scope,role:group.id}
  if(group.level==='family')return {...scope,family:group.id}
  return scope
}

// Use the same relation scale at both endpoints. Keep rare topics visible and clickable.
export function ribbons(flow:Flow,height:number){
  const width=(count:number,scale:number)=>Math.max(3,count*scale)
  // Preserve ribbon widths and minimum text targets on short desktop viewports.
  const gap=height<528?4:8
  const slot=(v:number,min:number)=>Math.max(min,v+gap)
  function layout(scale:number){
    const rows=flow.rows.map(()=>0),cols=flow.cols.map(()=>0)
    for(const cell of flow.cells){
      const w=width(cell.count,scale)
      rows[cell.row]+=w
      cols[cell.col]+=w
    }
    const required=(axis:number[],min:number)=>axis.reduce((sum,v)=>sum+slot(v,min),0)
    return {rows,cols,required:Math.max(required(rows,44),required(cols,26))}
  }
  const minHeight=layout(0).required
  height=Math.max(minHeight,height)
  let scale=0,hi=84/Math.max(1,...flow.rows.map(g=>g.links),...flow.cols.map(g=>g.links))
  for(let i=0;i<24;i++){
    const k=(scale+hi)/2
    if(layout(k).required<=height)scale=k
    else hi=k
  }
  function slots(widths:number[],min:number){
    const used=widths.reduce((sum,v)=>sum+slot(v,min),0)
    const excess=(height-used)/Math.max(1,widths.length)
    let start=0
    return widths.map(w=>{
      const size=slot(w,min)+excess
      const mid=start+size/2
      start+=size
      return {mid,size,y:mid-w/2,width:w}
    })
  }
  const sizes=layout(scale)
  const rows=slots(sizes.rows,44),cols=slots(sizes.cols,26)
  const y=rows.map(r=>r.y),z=cols.map(c=>c.y)
  const paths=flow.cells.map(cell=>{
    const {row,col,count}=cell
    const h=width(count,scale),left=y[row],right=z[col]
    y[row]+=h;z[col]+=h
    return {cell,h,left,right}
  })
  return {rows,cols,paths,minHeight}
}
