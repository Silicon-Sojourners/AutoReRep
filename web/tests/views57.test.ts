import {describe,expect,it} from 'vitest'
import {execution,launchRequest,researchSpace,type Draft} from '../src/intake/client'
import {alignedCurves} from '../src/lab/sandbox'
import {layerSeries,mechanismChoice,notebookSection,probabilityPairs,projectionCloud,visualTrial} from '../src/lab/views'
import type {Notebook,Trial} from '../src/lab/model'

describe('open study navigation and actual observations',()=>{
 const pages=['overview','design','project','visual','hub'].map(key=>({key}))
 it('lands on a study home and resolves 5.6 design deep links',()=>{
   expect(notebookSection('run/x',pages)).toBe('overview')
   expect(notebookSection('run/x/overview',pages)).toBe('overview')
   expect(notebookSection('run/x/overview/E1',pages)).toBe('design')
   expect(notebookSection('run/x/visual/T1',pages)).toBe('visual')
   expect(notebookSection('run/x/hub/E2',pages)).toBe('hub')
   expect(notebookSection('run/x/invalid',pages)).toBe('overview')
 })
 it('offers the latest scored trial, never sorting by effect size or hiding a live trial',()=>{
   const trial=(id:string,candidate?:number)=>({id,audit:candidate!=null?{scores:{candidate},comparisons:[{}],n:5}:null}) as Trial
   const lab={trials:[trial('E1',.1),trial('E2',.9),trial('E3')]} as Notebook
   expect(visualTrial({status:'completed',lab})?.id).toBe('E2')
   expect(visualTrial({status:'running',lab})?.id).toBe('E3')
   lab.target=trial('T1',.7)
   expect(visualTrial({status:'completed',lab})?.id).toBe('T1')
 })
 it('calculates element counts from real shapes in return order',()=>{
   const a={type:'op',name:'nested.leaf',parameters:0,shape:[3,5,2],std:.02}
   const rows=layerSeries([a,{...a,name:'nested',shape:[7],std:.05},{...a,name:'scalar',shape:[]}])
   expect(rows.map(r=>r.volume)).toEqual([30,7,1])
   expect(rows.map(r=>r.ordinal)).toEqual([1,2,3])
   expect(rows[0].height).toBe(1)
   expect(rows[0].scale).toBeCloseTo(.4)
 })
 it('maps PCA rows to the original batch, without inventing a third direction',()=>{
   const data={layer:'s',points:[[1,2,3],[4,5,6]],variance:[.5,.3,.2],labels:[9,7]}
   expect(projectionCloud(data)).toMatchObject({classified:true,points:[[1,2,9,1],[4,5,7,2]],space:{depth:[3,6]}})
   expect(projectionCloud({...data,variance:[.7,.3,0],labels:[]})).toMatchObject({classified:false,space:{depth:undefined}})
   expect(projectionCloud({...data,points:[[1,Number.NaN]]})).toBeUndefined()
 })
 it('reconstructs clipped true-class probabilities only from paired finite losses',()=>{
   const data=probabilityPairs([-Math.log(.2),0,50],[-Math.log(.3),.8,60])!
   expect(data.pairs[0].candidate).toBeCloseTo(.2)
   expect(data.pairs[2].candidate).toBe(1e-15)
   expect(data.better).toBe(1)
   expect(data.worse).toBe(1)
   expect(probabilityPairs([0],[.3,.2])).toBeUndefined()
   expect(probabilityPairs([NaN],[0])).toBeUndefined()
 })
 it('respects early stopping and computes only overlapping deltas',()=>{
   const curves={candidate:[4,3,1],baseline:[4,5],control:[4,3,2,1]}
   expect(alignedCurves(curves,false).map(r=>r.values.length)).toEqual([3,2,4])
   expect(alignedCurves(curves,true).map(r=>r.values)).toEqual([[0,-2],[0,0],[0,-2]])
 })
})
describe('native project selection',()=>{
 it('shows the correct pre-registration choice on holdout and does not reuse a superseded draft',()=>{
   const selection={observation:'probe',first:'x',rival:'y',choice:'x',failure:'flat'}
   const interactions=[{role:'design',round:1,tools:[],selection}]
   expect(mechanismChoice({interactions},{id:'T1',from:'E1'})).toEqual(selection)
   expect(mechanismChoice({interactions},{id:'E2'})).toBeUndefined()
   expect(mechanismChoice({interactions:[...interactions,{role:'design',round:1,tools:[]}]},{id:'E1'})).toBeUndefined()
 })
 const d={facts:{project:{files:1}},directions:[{id:'test',kind:'intervene',title:'x'}]} as Draft
 it('requires explicit local project takeover and passes only the requested hint',()=>{
   const p=execution()
   p.native_entry='  mytrain.fit  '
   expect(launchRequest(d,'test',p)).not.toHaveProperty('native_entry')
   p.use_project=true
   expect(()=>launchRequest(d,'test',p)).toThrow()
   p.resources.torch=true
   expect(launchRequest(d,'test',p)).toMatchObject({use_project:true,use_native:true,native_entry:'mytrain.fit',use_model:false,use_code:false})
   expect(researchSpace(d,d.directions[0],p).detail).toBe('mytrain.fit')
   p.resources.location='ssh'
   expect(()=>launchRequest(d,'test',p)).toThrow()
 })
 it('permits auto-detection and accepts hints up to 600 characters',()=>{
   const p=execution()
   p.use_project=p.resources.torch=true
   expect(launchRequest(d,'test',p).native_entry).toBe('')
   p.native_entry='x'.repeat(600)
   expect(launchRequest(d,'test',p).native_entry).toHaveLength(600)
   p.native_entry+='z'
   expect(()=>launchRequest(d,'test',p)).toThrow()
 })
})
