import {afterEach,describe,expect,it} from 'vitest'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {defaults,ui} from '../src/i18n'
import SampleClasses from '../src/projects/SampleClasses.vue'
import SamplePixels from '../src/projects/SamplePixels.vue'
import {displayedSample,type SampleRow} from '../src/projects/samples'

const sample:SampleRow={
 index:0,total:2,metric:'accuracy',shape:[],truth:[1],names:['apple','clock','ship'],
 input_shape:[3,1,2],input:[128,0,0,64,0,192],
 arms:{baseline:[.65,.1,.25],candidate:[.05,.95,0],control:[.2,.35,.45],reference:[0,1,0]}
}
async function render(changes:Partial<SampleRow>={}){
 const app=createSSRApp(SampleClasses,{row:{...sample,...changes}})
 let pixels:number[]|undefined
 app.mixin({created(){
  if(this.$.type===SamplePixels)pixels=this.$props.values
 }})
 const html=await renderToString(app)
 return {html,pixels,rows:html.match(/<tr\b.*?<\/tr>/g)?.slice(1)??[]}
}
afterEach(()=>{Object.assign(ui,defaults())})

describe('classification sample comparison',()=>{
 it('links vector inputs only to the matching source thumbnail',async()=>{
  const row={input_shape:[4],input:[.1,.2,.3,.4],thumbnails:[{index:1,shape:[1,2,2],pixels:[0,0,255,255]}]}
  expect((await render(row)).pixels).toBeUndefined()
  const {pixels,html}=await render({...row,index:1})
  expect(pixels).toEqual([0,0,1,1])
  expect(html).toContain('原始样本缩略图')
  expect(html).not.toContain('输入图像')
 })
 it('shows the input and separates Top-1 confidence from the probability of the true class',async()=>{
  const {html,rows,pixels}=await render()
  expect(html).toContain('aria-label="输入图像"')
  expect(pixels).toEqual(sample.input.map(v=>v/255))
  expect(html).toMatch(/<figcaption.*数据集标注.*clock.*#1.*<\/figcaption>/)
  expect(rows).toHaveLength(4)
  expect(rows[0]).toMatch(/原始基线.*apple.*#0.*错误.*65%.*10%/)
  expect(rows[1]).toMatch(/候选方案.*clock.*#1.*正确.*95%.*95%/)
  expect(rows[2]).toMatch(/竞争对照.*ship.*#2.*错误.*45%.*35%/)
  expect(rows[3]).toMatch(/独立参照.*clock.*正确.*100%.*100%/)
 })
 it('compares the selected probe pair without changing the role of its baseline',async()=>{
  const {pixels,rows}=await render(displayedSample({
   ...sample,metric:'neg_log_loss',input_dtype:'uint8',control_count:2,arm_shape:[3],
   arms:{
    specialist:[.7,.2,.1],baseline:[.05,.9,.05],confirmation:[0,.5,.5],
    control:[1,0,0,.1,.25,.65],control_reference:[1,0,0,.1,.8,.1]
   }
  },1))
  expect(pixels).toEqual(sample.input.map(v=>v/255))
  expect(rows).toHaveLength(5)
  expect(rows[0]).toMatch(/主方法.*apple.*错误.*70%.*20%/)
  expect(rows[1]).toMatch(/竞争方法.*clock.*正确.*90%.*90%/)
  expect(rows[2]).toMatch(/确认方法.*clock.*正确/)
  expect(rows[3]).toMatch(/对照 A.*ship.*错误.*65%.*25%/)
  expect(rows[4]).toMatch(/对照 B.*clock.*正确.*80%.*80%/)
 })
 it('preserves normalized CHW pixels and omits malformed images without losing predictions',async()=>{
  const input=[.4,0,.7,.8,0,.25]
  expect((await render({input})).pixels).toEqual(input)
  for(const changes of [
   {input:[],input_shape:[]},{input:[1,2,3]},{input_shape:[2,3]},
   {input:[256,0,0,0,0,0]},{input:[-.1,.2,1,1,0,0]},{input:[0,.1,0,1,1,1.1]}
  ]){
   const {html,rows}=await render(changes)
   expect(html).not.toContain('<canvas')
   expect(rows).toHaveLength(4)
  }
 })
 it('uses class IDs when labels are missing and matches the scorer on ties',async()=>{
  ui.primary='en'
  ui.secondary='fr'
  const {html,rows}=await render({names:[],arms:{baseline:[.5,.5,0]}})
  expect(html).toMatch(/Dataset label \(Annotation du jeu\).*#1/)
  expect(html).toContain('Top-1 probability (Probabilité top-1)')
  expect(html).toContain('Ties are resolved by the lowest class ID.')
  expect(rows).toHaveLength(1)
  expect(rows[0]).toMatch(/Baseline \(Modèle initial\).*#0.*Incorrect.*50%.*50%/)
 })
 it('distinguishes near-certainty from exact certainty and keeps raw probabilities available',async()=>{
  const {rows}=await render({arms:{baseline:[.99999999,1e-8,0]}})
  expect(rows[0]).toContain('title="0.99999999"')
  expect(rows[0]).toContain('&gt;99.999%')
  expect(rows[0]).toContain('1.000e-6%')
  expect(rows[0]).not.toContain('100%')
 })
})
