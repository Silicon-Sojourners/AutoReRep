import {describe,it,expect} from 'vitest'
import {barsFor,orderSamples,matrixFill,pointBounds,isView,experiments,impactType,nextView,actionTitle,type VisualData,type Sample} from '../src/visual/model'
import type {Run} from '../src/api'

const samples: Sample[]=[
 {id:0,actual:0,predicted:1,probabilities:[.05,.8,.15],after:[.6,.3,.1]},
 {id:1,actual:1,predicted:1,probabilities:[.1,.55,.35],after:[.1,.6,.3]},
 {id:2,actual:0,predicted:0,probabilities:[.8,.05,.15],after:[.04,.03,.93]}
]
describe('Visual lab',()=>{
 it('filters changed labels independently of initial mistakes',()=>{
  expect(orderSamples(samples,'error').map(x=>x.id)).toEqual([0])
  expect(orderSamples(samples,'changed').map(x=>x.id)).toEqual([0,2])
  expect(orderSamples(samples.map(s=>({...s,after:undefined})),'changed')).toEqual([])
 })
 it('keeps probability rows aligned to class ids after ranking',()=>{
  expect(barsFor(samples[2])[0]).toEqual({index:2,value:.15,after:.93})
  expect(barsFor(samples[0]).map(b=>b.index)).toEqual([1,0,2])
 })
 it('shares the extent between the original and transformed projections',()=>{
  expect(pointBounds([[-4,3,0,0]],[[6,1,0,0]])).toEqual({cx:1,cy:1.5,w:10,h:3})
  expect(pointBounds([[0,0,0,0]])).toEqual({cx:0,cy:0,w:1,h:1})
 })
 it('encodes signed loadings using separate hues; zero has no ink',()=>{
  expect(matrixFill(.5,1)).not.toBe(matrixFill(-.5,1))
  expect(matrixFill(0,0)).toContain('0.000')
 })
 it('offers only available diagnostic experiments and never the held-out trial',()=>{
  const rec={kind:'hypothesis',result:{},audit:{validity:'V'}}
  const run={experiments:[{...rec,id:'E1'},{...rec,id:'E2',audit:{validity:'U'}},{...rec,id:'X',audit:{validity:'X'}},
    {...rec,id:'A',kind:'intervention'},{...rec,id:'P1',kind:'prerequisite'},{...rec,id:'E3',result:null}]} as unknown as Run
  expect(experiments(run).map(e=>e.id)).toEqual(['E1','E2'])
  expect(experiments()).toEqual([])
 })
 it('restricts guide links to known local views',()=>{
  expect(['method','constructor','points','probability'].filter(isView)).toEqual(['method','probability'])
 })
})

describe('linked visual guide',()=>{
 const data={layers:[{id:'hidden.relu',title:'隐藏表征'}],probabilities:{samples},method:{impact:{tv:[.55,.05,.78]}}} as unknown as VisualData
 it('locates actual samples by direction, without trusting model-provided ids',()=>{
   expect(nextView({kind:'max_shift'},data)).toMatchObject({view:'probability',id:2})
   expect(nextView({kind:'errors'},data)?.id).toBe(0)
   expect(nextView({kind:'uncertain'},data)?.id).toBe(1)
   expect(nextView({kind:'flips'},data)?.id).toBe(2)
   expect(samples.map(x=>x.id)).toEqual([0,1,2])
 })
 it('links the selected layer and method subview',()=>{
   expect(actionTitle({kind:'layer',layer:'hidden.relu'},data)).toBe('隐藏表征')
   expect(nextView({kind:'layer',layer:'hidden.relu'},data)).toMatchObject({view:'representation',layer:'hidden.relu'})
   expect(nextView({kind:'impact'},data)).toMatchObject({view:'method',panel:'impact'})
   expect(nextView({kind:'neighbors'},data).view).toBe('trace')
 })
 it('separates newly wrong, fixed and wrong-to-wrong flips',()=>{
   expect(samples.map(impactType)).toEqual(['fixed','stable','worse'])
   expect(impactType({...samples[0],after:[0,0,1]})).toBe('swapped')
 })
})
