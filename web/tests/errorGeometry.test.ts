import {afterEach,describe,expect,it} from 'vitest'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {defaults,ui} from '../src/i18n'
import FitProfile from '../src/projects/FitProfile.vue'
import type {ErrorGeometry,RepresentationProfile} from '../src/projects/benchmark'

const profile:RepresentationProfile={
 accuracy:.8,rank:4,between_ratio:null,neighbor_accuracy:null,permutation_p:null,warnings:[],site:'features',n:20
}
const record:ErrorGeometry={
 n:20,groups:20,seeds:[17,41],representation:'fixed',
 common_errors:4,stable_correct:13,unstable:3,same_rival:2,runner_up_all:1,top_tie_any:0,
 pairs:[{truth:0,rival:1,errors:2,groups:2,protected:7,folds:2,comparable_folds:2,aligned_folds:1,opposed_folds:1,median_cosine:0}],
 transport:{global:{resolved_all:20,shared_fixes:2,stable_at_risk:1,assessed_errors:4,assessed_correct:13},
  local:{resolved_all:17,shared_fixes:1,stable_at_risk:2,assessed_errors:3,assessed_correct:12},both_fix:0,opposed:2}
}
function render(data?:ErrorGeometry){
 return renderToString(createSSRApp(FitProfile,{profile:{...profile,error_geometry:data},classes:['Bicycle','Car']}))
}
afterEach(()=>Object.assign(ui,defaults()))
describe('training-fold error structure',()=>{
 it('keeps full readout errors separate from out-of-fold error geometry',async()=>{
  const full_training={n:20,shared_errors:1,rows:[17,41].map(seed=>({seed,baseline:.95,loss_before:.11,margin_before:.72})),
   error_overlap:{shared:{full_only:0,fold_only:3,both_wrong:1,both_correct:13,same_rival:1,unstable:3}}}
  const html=await renderToString(createSSRApp(FitProfile,{profile:{...profile,full_training,error_geometry:record}}))
  expect(html).toContain('拟合内共同错误 1')
  expect(html).toContain('折外共同错误 4')
  for(const label of ['仅拟合内错','仅折外错','两者都错','两者都对','随种子变化','始终错到同一类'])expect(html).toContain(label)
  expect(html.indexOf('95%')).toBeLessThan(html.indexOf('训练折外预测'))
  expect(html).toContain('0.72')
  expect(html).toContain('0.11')
 })
 it('keeps the collapsed readout concise, showing cue and harm denominators separately on expansion',async()=>{
  const html=await render(record)
  const summary=html.split('</summary>')[0]
  expect(summary).toContain('共同错误 4')
  expect(summary).toContain('稳定正确 13')
  expect(summary).not.toContain('最近类别中心')
  expect(html).toContain('1 / 3')
  expect(html).toContain('2 / 12')
  expect(html).toContain('1 / 1 / 2')
  expect(html).toContain('干预收益仍需独立验证')
  expect(html).toContain('Bicycle → Car')
 })
 it('has no untranslated UI text in English, and no effect verdict',async()=>{
  ui.primary='en'
  const html=await render(record)
  expect(html).toContain('Out-of-fold training predictions')
  expect(html).toContain('17 · 41')
  expect(html).toContain('Gains need independent testing')
  expect(html).not.toMatch(/[\u3400-\u9fff]|Supported|positive gain/)
 })
 it('does not invent directions for descriptive-only and historical studies',async()=>{
  const html=await render({...record,representation:'descriptive',transport:null})
  expect(html).toContain('只展示误差分组')
  expect(html).not.toContain('同向 / 反向')
  const old=await render()
  expect(old).not.toContain('共同错误')
  expect(old).toContain('训练集神经表征')
 })
 it('leaves estimates undefined when no valid geometry can be resolved',async()=>{
  const probe={resolved_all:0,shared_fixes:0,stable_at_risk:0,assessed_errors:0,assessed_correct:0}
  const html=await render({...record,pairs:[],transport:{global:probe,local:probe,both_fix:0,opposed:0}})
  expect(html.match(/<td[^>]*>—<\/td>/g)).toHaveLength(4)
  expect(html).not.toMatch(/NaN|0 \/ 0|常见混淆方向/)
 })
})
