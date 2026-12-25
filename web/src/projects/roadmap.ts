import type {RouteNode} from './model'
import type {FlowLink} from '../components/FlowLinks.vue'

const height=98,gutter=24,step=140
export function roadmap(nodes:RouteNode[],focus:string,width:number){
  const index=new Map(nodes.map(item=>[item.id,item]))
  const levels=new Map<string,number>()
  const visiting=new Set<string>()
  function depth(item:RouteNode):number{
    if(levels.has(item.id))return levels.get(item.id)!
    visiting.add(item.id)
    const parents=item.parents.filter(id=>index.has(id)&&!visiting.has(id))
    const n=parents.length?1+Math.max(...parents.map(id=>depth(index.get(id)!))):0
    levels.set(item.id,n)
    visiting.delete(item.id)
    return n
  }
  const rows:RouteNode[][]=[]
  for(const node of nodes)(rows[depth(node)]??=[]).push(node)
  const columns=Math.max(1,...rows.map(row=>row.length))
  const cell=Math.max(198,Math.min(320,(width-2*gutter)/columns-gutter))
  const span=cell+gutter
  const canvas=Math.max(width,columns*span+gutter)
  const boxes=rows.flatMap((row,i)=>row.map((node,j)=>({
    node,x:(canvas-row.length*span+gutter)/2+j*span,y:gutter+i*step,w:cell,h:height
  })))
  const links:FlowLink[]=[]
  const related=new Set([focus])
  for(const box of boxes){
    for(const from of box.node.parents){
      const a=boxes.find(v=>v.node.id===from)
      if(!a||a.y>=box.y)continue
      const active=focus===from||focus===box.node.id
      if(active){related.add(from);related.add(box.node.id)}
      const x1=a.x+a.w/2,x2=box.x+box.w/2,y1=a.y+height,y2=box.y-4
      // Direct parents enter on a smooth curve. Long edges use the outer channel.
      const path=box.y-a.y>step?
       'M'+x1+' '+y1+' v8 Q'+x1+' '+(y1+18)+' '+(x1+10)+' '+(y1+18)+' H'+(canvas-20)+' q10 0 10 10 V'+(y2-30)+' q0 10 -10 10 H'+(x2+10)+' q-10 0 -10 10 V'+y2:
       'M'+x1+' '+y1+' C'+x1+' '+(y1+25)+','+x2+' '+(y2-25)+','+x2+' '+y2
      links.push({id:from+'→'+box.node.id,path,active,color:active?'var(--accent)':'#b9c8da'})
    }
  }
  return {boxes,links,related,width:canvas,height:rows.length*step+gutter*2-(step-height)}
}
