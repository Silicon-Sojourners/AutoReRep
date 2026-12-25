import {afterEach,describe,expect,it} from 'vitest'
import {computed} from 'vue'
import {defaults,t,ui,useSingleLanguage} from '../src/i18n'
import {localized,outcome} from '../src/projects/catalog'
import type {BenchmarkSummary} from '../src/projects/benchmark'
import {entryTitle} from '../src/atlas/titles'

const benchmark:BenchmarkSummary={
 status:'scored',name:'Original test',metric:'accuracy',test_count:100,
 outcome:{baseline:.79,candidate:.82,seed:8,development:true,replication_mean:-.012}
}
const study={status:'completed' as const,benchmark,summary:'Original result',
 executive_summary:{zh:'验证种子平均增益为负。',en:'Mean replication gain was negative.'}}
afterEach(()=>Object.assign(ui,defaults()))
describe('display language',()=>{
 it('switches the same summary and library card, preserving source records',()=>{
  const item={id:'M1',title:'主成分分析',title_en:'Principal component analysis'}
  const header=computed(()=>entryTitle(item))
  const brief=computed(()=>localized(study))
  ui.secondary='en'
  expect(brief.value).toBe(study.executive_summary.zh)
  expect(header.value).toBe(item.title)
  useSingleLanguage('en')
  expect(t('中文','English','Français')).toBe('English')
  expect(brief.value).toBe(study.executive_summary.en)
  expect(header.value).toBe(item.title_en)
  useSingleLanguage('zh')
  expect(brief.value).toBe(study.executive_summary.zh)
  expect(study.summary).toBe('Original result')
  expect(item.title).toBe('主成分分析')
 })
 it('uses measured pairs if an older study lacks the selected language',()=>{
  const old={...study,executive_summary:{en:study.executive_summary.en}}
  expect(localized(old)).toContain('独立测试')
  expect(localized(old)).toContain('开发种子 8')
  expect(localized(old)).toContain('79% → 82%')
  expect(localized({...old,benchmark:undefined})).not.toContain('Original')
  useSingleLanguage('en')
  expect(localized({...old,summary:'旧项目',executive_summary:{en:'错误语言'}})).not.toMatch(/\p{Script=Han}/u)
  expect(outcome(study)).toMatchObject({spread:'-1.2 pp',n:100})
 })
 it('does not infer test results from invalid, premature or retired records',()=>{
  expect(outcome({...study,retired:true})).toBeUndefined()
  expect(outcome({...study,status:'running'})).toBeUndefined()
  expect(outcome({...study,benchmark:{...benchmark,status:'frozen'}})).toBeUndefined()
  expect(outcome({...study,benchmark:{...benchmark,outcome:{baseline:0,candidate:NaN}}})).toBeUndefined()
 })
})
