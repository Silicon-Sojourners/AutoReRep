import {afterEach,describe,expect,it} from 'vitest'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {ui} from '../src/i18n'
import {columns,displayedSample,galleryBatches,historyMatches,isImage,line,maskDifference,psnr,rgba,viewKind,winner,type SampleRow} from '../src/projects/samples'
import type {Study} from '../src/projects/model'
import SampleSeries from '../src/projects/SampleSeries.vue'
import SampleValues from '../src/projects/SampleValues.vue'

const arms=(values:number[])=>({candidate:values,baseline:values,control:values,reference:values})
const series:SampleRow={
 metric:'mae',index:2,total:3,shape:[3,2],truth:[1,-1,2,-2,3,-3],
 input_shape:[2,2],input:[7,1,8,2],names:['Sensor','Right'],
 arms:arms([1,3,2,7,4,8])
}
const classes:SampleRow={
 ...series,metric:'accuracy',shape:[],truth:[1],names:['A','B'],
 arms:{...arms([.7,.3]),candidate:[.05,.95]}
}
afterEach(()=>{ui.secondary=''})
describe('replay of recomputed rows',()=>{
 it('separates original fit-only samples and distinguishes missed pixels from extra pixels',()=>{
  const s={project:{pretrained:{baseline:{samples:true,metric:'miou',n:8}}},evaluations:[]} as unknown as Study
  expect(galleryBatches(s)).toEqual([{id:'B0',metric:'miou',n:8,stage:'fit'}])
  const row={...series,metric:'miou',shape:[2,2],truth:[1,1,0,0],arms:{baseline:[.5,.3,.8,0]}}
  expect(viewKind(row)).toBe('images')
  expect(maskDifference(row)).toMatchObject({tp:1,fp:1,fn:1,dice:.5})
  expect(maskDifference({...row,truth:[0,0,0,0],arms:{baseline:[0,0,0,0]}})?.dice).toBeNull()
 })
 it('includes scored probes before any intervention, skips sealed or retired data',()=>{
  const item={id:'P2',kind:'hypothesis',scoring:'psnr',n:140,hypothesis:'H1',performance:{status:'supported'},task_scores:{metric:'psnr'}}
  const s={evidence:[item,{...item,id:'P3',task_scores:undefined},{...item,id:'P4',performance:undefined}],evaluations:[]} as unknown as Study
  expect(galleryBatches(s)).toEqual([{id:'P2',stage:'probe',metric:'psnr',n:140,hypothesis:'H1'}])
  expect(galleryBatches({...s,retired:true})).toEqual([])
 })
 it('does not present a P rival as the original model or concatenate control pairs',()=>{
  const raw={...classes,metric:'neg_log_loss',control_count:2,arm_shape:[2],input_dtype:'uint8',input_shape:[3,1,1],input:[0,1,0],
   arms:{specialist:[.1,.9],baseline:[.5,.5],confirmation:[.2,.8],control:[.15,.85,.7,.3],control_reference:[.8,.2,.6,.4]}}
  const sample=displayedSample(raw,1)
  expect(viewKind(sample)).toBe('classes')
  expect(columns(sample).map(c=>c.label)).toEqual(['真值','主方法','竞争方法','确认方法','对照 A','对照 B'])
  expect(sample.arms.control).toEqual([.7,.3])
  expect(sample.arms.control_reference).toEqual([.6,.4])
  expect(sample.input[1]).toBe(1/255)
  expect(raw.arms.control).toHaveLength(4)
  expect(()=>displayedSample(raw,2)).toThrow()
 })
 it('shows 1D forecast history on its own time axis and PSNR in absolute units',()=>{
  const s=displayedSample({...series,metric:'neg_mae',input_shape:[4],shape:[6],arms:{specialist:series.truth,baseline:series.truth}})
  expect(viewKind(s)).toBe('series')
  expect(historyMatches(s)).toBe(true)
  expect(s.shape).toEqual([6,1])
  expect(psnr([.1],[0])).toBeCloseTo(20)
  expect(psnr([.1],[.1])).toBe(120)
 })
 it('uses the last axis as variable stride and never splices unrelated history',async()=>{
  expect(viewKind(series)).toBe('series')
  expect(viewKind({...series,metric:'mse'})).toBe('series')
  const fields=columns(series)
  expect(fields.map(f=>f.key)).toEqual(['truth','baseline','candidate','control','reference'])
  expect(line(fields[0],2,1).values).toEqual([-1,-2,-3])
  expect(line(fields[2],2,1).values).toEqual([3,7,8])
  expect(historyMatches(series)).toBe(true)
  expect(historyMatches({...series,input_shape:[4,1]})).toBe(false)
  const html=await renderToString(createSSRApp(SampleSeries,{row:series}))
  expect(html.match(/<polyline/g)).toHaveLength(5)
  for(const value of ['Sensor','Right','显示历史输入','真值','候选方案','竞争对照','独立参照'])expect(html).toContain(value)
 })
 it('uses class indices, reports all probabilities unchanged and supports bilingual labels',async()=>{
  expect(viewKind(classes)).toBe('classes')
  expect(winner([.5,.5])).toBe(0)
  ui.secondary='fr'
  const html=await renderToString(createSSRApp(SampleValues,{row:classes,mode:'classes'}))
  for(const value of ['真值 (Cible)','候选方案 (Candidat)','竞争对照','95%','30%','70%','5%'])expect(html).toContain(value)
  expect(viewKind({...classes,truth:[2]})).toBe('table')
  expect(viewKind({...classes,arms:arms([.1,.5])})).toBe('table')
 })
 it('maps channel-first normalized images and grayscale directly to canvas pixels',()=>{
  const rgb=[1,0,0,1,.5,0]
  expect(viewKind({...series,metric:'psnr',shape:[3,1,2],truth:rgb,arms:arms(rgb)})).toBe('images')
  expect(Array.from(rgba([3,1,2],rgb,'image'))).toEqual([255,0,128,255,0,255,0,255])
  expect(Array.from(rgba([1,2],[0,1],'image'))).toEqual([0,0,0,255,255,255,255,255])
  expect(isImage([3,1,2],rgb.slice(1))).toBe(false)
  expect(isImage([3,1,2],[...rgb.slice(1),1.001])).toBe(false)
  expect(isImage([1,1,2],[1,NaN])).toBe(false)
 })
 it('keeps continuous foreground probabilities distinct from masks at the exact scoring threshold',()=>{
  const values=[.49,.5]
  for(const shape of [[1,2],[1,1,2]]){
   expect(viewKind({...series,metric:'miou',shape,truth:[0,1],arms:arms(values)})).toBe('images')
   expect(Array.from(rgba(shape,values,'mask'))).toEqual([20,40,66,255,56,223,197,255])
   expect(rgba(shape,values,'probability')[1]).toBeLessThan(rgba(shape,values,'probability')[5])
  }
 })
 it('preserves plain numbers where a display convention is unknown or tensors differ',async()=>{
  const other={...series,metric:'new',shape:[6]}
  expect(viewKind(other)).toBe('table')
  expect(viewKind({...series,arms:arms([1,2,3])})).toBe('table')
  expect(viewKind({...series,truth:[0,1,NaN,2,3,4]})).toBe('table')
  const html=await renderToString(createSSRApp(SampleValues,{row:other,mode:'raw'}))
  for(const value of ['展平索引','#5','-3','独立参照'])expect(html).toContain(value)
 })
})
