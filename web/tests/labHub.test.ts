import {describe,expect,it} from 'vitest'
import {graphOf} from '../src/lab/hub'
import {moduleTree} from '../src/lab/model'
import {difference,directory,folderName,listing,lossPath,sourceUrl,type Workspace} from '../src/lab/sandbox'
import type {Run} from '../src/api'

function study(count=2,withTarget=false) {
 const trial=(id:string,direction:number)=>{
  const plan={title:id+' plan',unit_id:'U-'+id,unit_title:'Paper '+id,method_title:'Method '+id,
   method_id:'M-'+id,metric:'log_loss'}
  return {id,plan,state:'done',attempts:[{version:1},{version:2}],files:[id+'.protocol.json'],
    audit:{validity:'V',level:'F',direction,scores:{candidate:.123},checks:[]}}
 }
 return {title:'Test',dataset:'digits',brief:{title:'Confirmed objective'},
  lab:{trials:Array.from({length:count},(_,i)=>trial('E'+(i+1),i===0?1:-1)),selected:count?'E1':null,
       target:withTarget?{...trial('T1',0),from:'E1'}:null}} as unknown as Run
}
describe('OpenLab Evidence Hub',()=>{
 it('preserves observed names, parent return order and unmeasured containers',()=>{
   const rows=['body.0.conv','body.0','body.1.conv','fc'].map(name=>({name,type:'Block',shape:[3],parameters:2}))
   const [body,fc]=moduleTree(rows)
   expect(body.selectable).toBe(false)
   expect(body.children[0]).toMatchObject({row:1,key:'body.0',title:'0',selectable:true})
   expect(body.children[0].children[0].row).toBe(0)
   expect(body.children[1].children[0].row).toBe(2)
   expect(fc.row).toBe(3)
 })
 it('shows only the confirmed goal until the first trial exists',()=>{
   const {nodes,links}=graphOf(study(0))
   expect(nodes.map(n=>n.title)).toEqual(['Confirmed objective'])
   expect(links).toHaveLength(0)
 })
 it('shows each measured module name without changing its audit verdict',()=>{
   const r=study(3)
   const modes=['activation','objective','gradient'] as const
   r.lab!.trials.forEach((trial,i)=>{
    trial.plan.mode=modes[i];trial.plan.site='block.'+i+'.out'
   })
   const {nodes}=graphOf(r)
   const interventions=nodes.filter(n=>n.kind==='experiment')
   expect(interventions.map(n=>n.title)).toEqual(['block.0.out','block.1.out','block.2.out'])
   expect(new Set(interventions.map(n=>n.caption)).size).toEqual(3)
   expect(nodes.filter(n=>n.kind==='audit').map(n=>n.tone)).toEqual(['green','red','red'])
 })
 it('keeps trial-specific source and audit paths, including revisions in chronological order',()=>{
   const {nodes,links}=graphOf(study())
   const edges=links.map(e=>e.from+'>'+e.to)
   expect(edges).toContain('task>hypothesis-E2')
   expect(edges).toContain('audit-E1>revision-E2')
   expect(edges).toContain('revision-E2>hypothesis-E2')
   expect(edges).toContain('unit-E2>method-E2')
   expect(edges).toContain('experiment-E1>audit-E1')
   expect(nodes.find(n=>n.id==='method-E2')?.title).toBe('Method E2')
   expect(nodes.find(n=>n.id==='experiment-E1')?.title).toContain('v2')
   expect(nodes.some(n=>n.kind==='result')).toBe(false)
 })
 it('uses the selected source instead of the last round, never conflates neutral and negative results',()=>{
   const {nodes,links}=graphOf(study(2,true))
   const get=(id:string)=>nodes.find(n=>n.id===id)!
   expect(get('direction-T1').title).toBe('E1')
   expect(get('audit-E2').tone).toBe('red')
   expect(get('result-T1').tone).toBe('amber')
   expect(links.filter(e=>e.to==='hub')).toHaveLength(2)
 })
 it('does not invent scores or verdicts in missing or invalid rounds',()=>{
   const r=study(3)
   const [first,second,third]=r.lab!.trials
   first.audit=null
   second.audit!.validity='U'
   third.audit!.validity='X'
   const {nodes}=graphOf(r)
   expect(nodes.filter(n=>n.kind==='audit').map(n=>n.tone)).toEqual(['gray','amber','red'])
   expect(nodes.find(n=>n.id==='hub')?.title).toContain('2 / 3')
 })
 it('keeps 32 rows distinct, readable and connected when scrolling',()=>{
   const {nodes,links,width,height}=graphOf(study(32,true),{top:2800,bottom:3300})
   const ids=new Set(nodes.map(n=>n.id))
   expect(ids.size).toEqual(nodes.length)
   expect(links.every(e=>ids.has(e.from)&&ids.has(e.to)&&!e.path.includes('NaN'))).toBe(true)
   expect(nodes.every(n=>n.x>=0&&n.y>=0&&n.x+n.width<=width&&n.y+n.height<=height)).toBe(true)
   expect(nodes.find(n=>n.id==='hub')!.y).toBeGreaterThan(2800)
   for(const [i,n] of nodes.entries()){
     expect(nodes.slice(0,i).some(m=>n.x<m.x+m.width&&m.x<n.x+n.width&&m.y<n.y+n.height&&n.y<m.y+m.height)).toBe(false)
   }
 })
})
describe('per-study sandbox',()=>{
 const ws:Workspace={root:'dir',resources:{},detail:'',folders:['projects','projects/E1','environment'],
  files:['projects/E1/main.py','environment/README.md','task-v1.json'].map(path=>({path,size:0,modified:''}))}
 it('navigates direct children and supports whole-project search',()=>{
   expect(listing(ws,'','').folders).toEqual(['projects','environment'])
   expect(listing(ws,'projects','').folders).toEqual(['projects/E1'])
   expect(listing(ws,'environment','main.PY').files).toEqual([ws.files[0]])
   expect(sourceUrl('run','projects/path #1/main.py')).toBe('/api/runs/run/sandbox/files/projects/path%20%231/main.py')
 })
 it('does not offer user folders under system paths',()=>{
   expect(directory('environment')).toBe('projects')
   expect(directory('projects/E1')).toBe('projects')
   expect(directory('projects/notes')).toBe('projects/notes')
   expect(folderName('分析 01')).toBe(true)
   expect(folderName('../other')).toBe(false)
   expect(folderName('a/r')).toBe(false)
 })
 it('shows measured training histories only',()=>{
   expect(difference([1,.25],[1,.5])).toEqual([0,-.25])
   expect(difference([1],[1,.5])).toEqual([])
   expect(lossPath([1,.5],{hi:1,lo:0})).toBe('M0.00 4.00 L300.00 24.00')
   expect(lossPath()).toBe('')
   expect(lossPath([1])).toBe('')
   expect(lossPath([1,NaN])).toBe('')
   expect(lossPath([.6,.5,.4])).toBe('M0.00 4.00 L150.00 24.00 L300.00 44.00')
 })
})
