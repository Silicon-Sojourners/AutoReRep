import {describe,it,expect} from 'vitest'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {briefText} from '../src/projects/brief'
import {richText} from '../src/components/richText'
import GainInterval from '../src/projects/GainInterval.vue'
import StudyFormulas from '../src/projects/StudyFormulas.vue'
import type {StudyTrial} from '../src/projects/studyResults'

describe('Research overview',()=>{
 it('adds paragraph breaks to prose while retaining actual formulas and precision',()=>{
  const body='实际运行：冻结特征，s=0.375，特征值下限 1e-3·tr(C)/D。'+'配对评估按相同的测试样本逐例比较。'.repeat(6)+'局限：不能外推。'
  const formatted=briefText(body)
  expect(formatted.replace(/\s|\*/g,'')).toBe(body.replace(/\s/g,''))
  expect(formatted).toContain('\n\n**局限：**')
  const html=richText(formatted)
  expect(html).toContain('class="katex"')
  expect(html).toContain('0.375')
 })
 it('does not insert line breaks in formulas or formatted paragraphs',()=>{
  for(const content of ['Data. '.repeat(40)+'$x_i^2$','研究。'.repeat(60)+'\n\n## Conclusion','**注意** '+ '结论。'.repeat(55)]){
   expect(briefText(content)).toBe(content)
  }
 })
 it('preserves trial order and the literal source next to automatic typesetting',async()=>{
  const trials=[{id:'D1',title:'D1: Readout',formula:'x^T C^-1 M_c^T'},{id:'D2',title:'Other',formula:'p^gamma'}] as StudyTrial[]
  const html=await renderToString(createSSRApp(StudyFormulas,{trials}))
  expect(html.indexOf('Readout')).toBeLessThan(html.indexOf('Other'))
  for(const trial of trials)expect(html).toContain(trial.formula)
  expect(html.match(/class="katex"/g)).toHaveLength(2)
 })
 it('uses the same scale for comparable rows and skips missing or reversed intervals',async()=>{
  const show=(limits:[number,number]|null,gain:number)=>renderToString(createSSRApp(GainInterval,{limits,gain,extent:2}))
  expect(await show([-.5,1.5],1)).toContain('left:73%')
  expect(await show([-1.5,.5],-1)).toContain('left:27%')
  for(const limits of [null,[3,1]] as const)expect(await show(limits?[...limits]:null,1)).not.toContain('interval-plot')
  expect(await show([-1,1],NaN)).not.toContain('interval-plot')
 })
})
