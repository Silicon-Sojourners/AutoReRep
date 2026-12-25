import {afterEach,describe,expect,it,vi} from 'vitest'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import StoryText from '../src/projects/StoryText.vue'
import {ui,useSingleLanguage} from '../src/i18n'
import {request} from '../src/api'
import {publication,supportsStory,type Story} from '../src/projects/researchStory'
import type {Study} from '../src/projects/model'

vi.mock('../src/api',()=>({request:vi.fn()}))
const passage=(zh:string,en:string,...refs:string[])=>({zh,en,fr:'Exemple',refs})
const story:Story={
 title:{zh:'结果',en:'Findings',fr:'Analyse'},model:'model',at:'date',usage:{tokens:60,requests:2},
 observation:passage('误差随时长改变。','Errors vary with lead time.','O2'),
 hypothesis:passage('可能低估峰值。','Peaks may be underestimated.','H1'),
 design:passage('混合 $y=w f+(1-w)a$。','Blend $y=w f+(1-w)a$.','D4'),
 lesson:passage('未在目标集验证。','Training only.','E4','J4')
}
const render=()=>renderToString(createSSRApp(StoryText,{story}))
afterEach(()=>{useSingleLanguage('zh');vi.clearAllMocks()})
describe('Agent research brief',()=>{
 it('reads as four cited paragraphs, with no English copy leaking into Chinese',async()=>{
  useSingleLanguage('zh')
  const html=await render()
  for(const title of ['关键现象','研究假设','设计动机','研究启发'])expect(html).toContain(title)
  expect(html).not.toContain('Training only.')
  expect(html).toContain('未在目标集验证。')
  expect(html).toContain('class="katex"')
  for(const ref of ['O2','H1','D4','E4','J4'])expect(html).toContain('查看证据 '+ref)
 })
 it('switches to English and pairs each translation in bilingual mode without repeating the citations',async()=>{
  useSingleLanguage('en')
  const english=await render()
  expect(english).toContain('Rationale')
  expect(english).toContain('Training only.')
  expect(english).not.toContain('未在目标集验证')
  expect(english).toContain('Inspect evidence D4')
  ui.secondary='zh'
  const dual=await render()
  expect(dual.indexOf('Training only.')).toBeLessThan(dual.indexOf('未在目标集验证。'))
  expect(dual.match(/class="katex"/g)).toHaveLength(2)
  expect(dual.match(/title="Evidence Hub · /g)).toHaveLength(5)
 })
 it('requires measurements, observations and a hypothesis to offer a completed brief',()=>{
  const study={status:'completed',hypotheses:[{}],grounding:{observations:[{}]},study_results:{trials:[{}]}} as unknown as Study
  expect(supportsStory(study)).toBe(true)
  for(const change of [{hypotheses:[]},{grounding:{}},{retired:true},{status:'running'},{study_results:{trials:[]}}]){
    expect(supportsStory({...study,...change} as Study)).toBe(false)
  }
 })
 it('reads without generating and only posts an editorial focus on request',async()=>{
  const sig=new AbortController().signal
  await publication('ab',sig)
  expect(request).toHaveBeenCalledWith('runs/ab/research-story','GET',undefined,sig)
  await publication('ab',sig,'rewrite','Explain peak errors')
  expect(request).toHaveBeenLastCalledWith('runs/ab/research-story?rewrite=true','POST',{focus:'Explain peak errors'},sig)
 })
})
