import {describe,expect,it} from 'vitest'
import {activation,available3d,channels,home,matchedMethod,orbit,screen,volume,type XYZ} from '../src/visual/space'
import {actionTitle,nextView,type Layer,type VisualData} from '../src/visual/model'

const layer:Layer={
 id:'Z',title:'Z',operation:'Z',dim:3,input_dim:3,parameters:0,variance:[.56,.25],
 mean:0,std:1,zero_rate:0,points:[[-2,1,0,4],[3,1,0,12]],
 space:{pc3:.14,depth:[1,-2],channels:[0,1,2],values:[[4,1,3],[2,1,-1]]}
}
const method={
 id:'MI',width:3,after:[[1,0,0,4],[-1,0,0,12]],after_space:{depth:[5,0],values:[[2,1,0],[2,1,0]]}
} as NonNullable<VisualData['method']>

describe('Linked layer inspector',()=>{
 it('routes a generated tour to a specific layer and suppresses unavailable views',()=>{
  const data={layers:[layer],probabilities:{samples:[]}} as unknown as VisualData
  expect(actionTitle({kind:'orbit',layer:'Z'},data)).toContain('3D')
  expect(actionTitle({kind:'channels',layer:'Z'},data)).toContain('通道')
  expect(nextView({kind:'orbit',layer:'Z'},data)).toMatchObject({view:'representation',layer:'Z'})
  expect(nextView({kind:'channels',layer:'Z'},data)).toMatchObject({view:'representation',layer:'Z'})
  expect(actionTitle({kind:'orbit',layer:'other'},data)).toBeUndefined()
 })
 it('requires a meaningful third axis and a depth for each sample',()=>{
  expect(available3d(layer)).toBe(true)
  expect(available3d({...layer,space:undefined})).toBe(false)
  expect(available3d({...layer,space:{...layer.space!,pc3:0}})).toBe(false)
  expect(available3d({...layer,space:{...layer.space!,depth:[3]}})).toBe(false)
 })
 it('does not pair projections from different sample panels',()=>{
  expect(matchedMethod(layer,method)).toBe(method)
  expect(matchedMethod(layer,{...method,after:[...method.after].reverse()})).toBeUndefined()
  expect(matchedMethod(layer,{...method,after_space:undefined})).toBeUndefined()
 })
 it('preserves a common center and distance scale across projected states',()=>{
  const {positions:[a,b]}=volume(layer,method)
  expect(a.alt).toEqual([1,0,5])
  expect(a.before[0]-b.before[0]).toBeCloseTo(-10/7)
  expect(a.before[2]-b.before[2]).toBeCloseTo(6/7)
  expect(a.after[2]-b.after[2]).toBeCloseTo(10/7)
 })
 it('rotates in three dimensions and changes only projected magnification when zoomed',()=>{
  const v:XYZ=[1,2,3],origin:XYZ=[0,0,0]
  const c=home()
  expect(Math.hypot(...orbit(v,c))).toBeCloseTo(Math.hypot(...v))
  expect(orbit(v,{...c,azimuth:0,elevation:-Math.PI/2})[1]).toBeCloseTo(3)
  const normal=screen([1,1,1],800,420,c),large=screen([1,1,1],800,420,{...c,zoom:2})
  expect(normal(origin)).toEqual(large(origin))
  expect(normal(v).z).toEqual(large(v).z)
  expect((normal(v).x-400)*2).toBeCloseTo(large(v).x-400)
 })
 it('uses the range of both states, centering constant channels',()=>{
  const columns=channels(layer,method)
  expect(columns[1].fraction(1)).toBe(.5)
  expect(columns[0].paired).toEqual([2,2])
  expect(columns[2].fraction(0)).toBe(.25)
  expect(activation(-2,2)).not.toEqual(activation(2,2))
  expect(activation(0,0)).not.toContain('NaN')
 })
})
