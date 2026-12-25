import {afterEach,describe,it,expect,vi} from 'vitest'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {ui,defaults} from '../src/i18n'
import type {Study} from '../src/projects/model'
import {researchStep,type ResearchStep,type FitContrast} from '../src/projects/researchTrail'
import InquiryStep from '../src/projects/InquiryStep.vue'
import ResearchHub from '../src/lab/ResearchHub.vue'
import ProjectDesk from '../src/projects/ProjectDesk.vue'

const contrast:FitContrast={
 id:'Q1', hypothesis:'H1', rival:'H2', status:'measured', question:'A $\\Delta x$?', unit:'m',
 left:'projected', right:'identity', margin:0.05, primary_prediction:'higher',rival_prediction:'lower',
 consequence:'Local prediction',justification:'Paired design',
 result:{readout:'absolute_error',groups:6, difference:-0.15, deletion_range:[-0.32,-0.10],observed:'lower',consistent_with:'H2',interpretation:'Matched H2'},
 decision:{action:'redirect_inquiry',active:'H2',reason:'Revisit the original claim.'}
}
const view:ResearchStep={
 kernel:2, step:5,steps:5, next_question:'Which observable can distinguish them?',
 capabilities:{mode:'registered',requested:'A',ceiling:'D',functional_left:0,intervention_left:0,target:'reserved',
  gaps:['No independent functional panels. Performance and fit observations remain descriptive.']},
 nodes:[{kind:'hypothesis',id:'H1',claim:'First explanation'},{kind:'hypothesis',id:'H2',claim:'Another explanation'}],
 comparisons:[contrast],changes:[],insights:[{id:'L1',sources:['Q1'],question:'When does it work?',idea:'Try a different distance.',
 limitation:'Fit sensitivity only. No independent mechanism claim.',next_test:'Repeat with paired measurements.'}]
}
const study={
 id:'demo',model:'test',status:'completed',summary:'',conclusion:'',goal:'Study',
 created_at:'2026-01-14T14:16Z',updated_at:'2026-01-15T13:10Z',project:{id:'demo',title:'Demo',metric:'accuracy',goal:'Study',dataset:'Dataset',data_note:'',files:1,holdout_used:false},
 events:[],evaluations:[],route:[],files:[],gpu:false,minutes:10,memory_mb:2048,rounds:2,cpus:2,usage:{requests:0,tokens:0}
} as Study
afterEach(()=>{Object.assign(ui,defaults());vi.unstubAllGlobals()})

describe('research decision trail',()=>{
 it('keeps cosine measurements visible without extrapolating either form of an indirect probe',async()=>{
  const show=(indirect:string,scope:'fit'|'fit_implication')=>renderToString(createSSRApp(InquiryStep,{view:{...view,comparisons:[{
   ...contrast,readout:'cosine_distance',indirect,result:{...contrast.result!,readout:'cosine_distance',scope,
    discrimination:{status:'mechanism_only'},development_projection:{state:'consistent',aligned_gain:.125}}
  }]}}))
  for(const html of [await show('unobserved confounder','fit'),await show('','fit_implication')]){
   for(const key of ['余弦距离（越小越好）','仅检验中间推论','不能据此外推','-0.15'])expect(html).toContain(key)
   expect(html).not.toMatch(/符合预测|区分机制|留组收益|同向估计/)
  }
  const direct=await show('','fit')
  expect(direct).toContain('符合预测')
  expect(direct).not.toContain('仅检验中间推论')
  ui.primary='en'
  const en=await show('unobserved confounder','fit')
  for(const key of ['Cosine distance (lower is better)','Do not extrapolate','unobserved confounder'])expect(en).toContain(key)
  ui.primary='fr'
  expect(await show('','fit_implication')).toContain('Aucune extrapolation possible')
 })
 it('keeps an explicit abstention separate from zero and from a pooled development gain',async()=>{
  const forecast={metric:'aurc',gain:null,reference:'fixed estimator',basis:'insufficient data',risk:'shift'}
  const record:ResearchStep={...view,benefit_forecast:forecast,outlooks:[
   {path:'trial.py',aggregation:'pooled',reference:'estimator',environment:'fold',metric:'aurc',
    estimate:{reference:.75,candidate:.25,gain:.5,groups:3,rows:6,reverse:{reference:.25,candidate:.75,gain:-.5},
      changed_predictions:0,ties:{reference:true,candidate:false}}},
   {path:'score.py',aggregation:'provided',reference:'model',environment:'subjects',metric:'accuracy',
    estimate:{environments:4,mean_gain:.1,exploratory_gain:null,zero_mae:.25,held_environment_mae:.35}}
  ]}
  const show=(v:ResearchStep)=>renderToString(createSSRApp(InquiryStep,{view:v}))
  const zh=await show(record)
  for(const key of ['目标预判','主动留空','开发集复算','风险逆序','同风险取平均','+0.5','-0.5','分组平均收益','训练隔离仍需核对'])expect(zh).toContain(key)
  expect(await show({...record,benefit_forecast:{...forecast,gain:0}})).not.toContain('主动留空')
  expect(await show(view)).not.toContain('目标预判')
  ui.primary='en'
  for(const key of ['Abstained','Development rescore','Ties averaged'])expect(await show(record)).toContain(key)
  ui.secondary='fr'
  expect(await show(record)).toContain('Abstained (Abstention)')
 })
 it('separates natural and mean-filled rankings and actual operator calls from a formula',async()=>{
  const natural={rows:6,comparable_pairs:15,reversed:5,ties_created:2,spearman:.339}
  const filled={...natural,spearman:1,reversed:0,ties_created:0}
  const record:ResearchStep={...view,stress_tests:[
   {id:'X1',path:'op.py',status:'unmeasured',operator_calls:[],calibration:{state:'invalid_instrument',literal_controls:['good']}},
   {id:'X2',path:'op.py',status:'no_violation_observed',operator_calls:['score'],
    restriction:{observed:natural,restricted:filled,sensitivity:filled},
    proxy_audit:{n:6,risk:[],rank_vs_radius:0,rank_vs_extreme:.2,reference_agreement:null,global_response:0,
      stratum_response:[.5,.25,1,1],blind_strata:[],completion:{omitted:5,mean_fill_mse:1,linear_fill_mse:.5}}}
  ],operator_rivals:{id:'X2',status:'measured',assumption:'fixed support',disagreement:'conditional order',arms:['a < b','b > c'],
    development:{current:natural,arms:[{reference:filled,same_order:false},{reference:natural,same_order:true}]},
    fit_group_splits:[{current:filled,arms:[{error:'no covariance'},{reference:filled,same_order:true}]}]}}
  const show=()=>renderToString(createSSRApp(InquiryStep,{view:record}))
  const zh=await show()
  for(const key of ['未检测到算子调用','score','发现硬编码参照值','自然样本','均值填补','5 / 15','0 / 15','同特征算子对照','训练内留组','no covariance','a &lt; b'])expect(zh).toContain(key)
  ui.primary='fr'
  expect(await show()).toContain('Aucun appel détecté')
 })
 it('matches a predicted sign reversal without claiming a transferable gain',async()=>{
  const record:ResearchStep={...view,comparisons:[{...contrast,result:{...contrast.result!,consistent_with:null,
   fingerprint:{observed:['lower','higher'],predictions:{H1:['lower','higher'],H2:['lower','lower']},
    separating_contexts:[2],status:'matched',numerical_lead:'H1'},
   transfer:{context:'nuisance shift',status:'reversal',difference:.3},discrimination:{status:'mechanism_only'},
   development_projection:{state:'unresolved',primary:{mean_gain:.15},alternate:{mean_gain:-.3}}
  }}]}
  const show=()=>renderToString(createSSRApp(InquiryStep,{view:record}))
  const zh=await show()
  for(const key of ['条件 1','条件 2','预登记方向','实测','尚不能推断目标收益','未建立跨条件收益','+0.15','-0.3'])expect(zh).toContain(key)
  expect(zh).not.toContain('两个条件不足以共同选出解释')
  ui.primary='en'
  const en=await show()
  expect(en).toContain('Both readings match the registered pattern')
  expect(en).not.toMatch(/条件|判定|增益/)
 })
 it('distinguishes invalid tests, missing controls, proxy warnings and reversed contrasts',async()=>{
  const record:ResearchStep={...view,stress_tests:[
    {id:'X1',path:'probe.py',status:'unmeasured',calibration:{state:'invalid_instrument',good_violations:2,broken_violations:1},failure:'Spurious inference',violations:2},
    {id:'X2',path:'probe.py',status:'uncalibrated_witness',calibration:{state:'uncalibrated'},repair_of:'X1',
     proxy_audit:{n:14,risk:['blind_strata'],rank_vs_radius:0,rank_vs_extreme:null,reference_agreement:0.6,global_response:0.83,stratum_response:[0.5,0.75,0.65,1],blind_strata:[0]}}
   ],comparisons:[{...contrast,repair_of:'Q0',result:{...contrast.result!,transfer:{context:'Rotate background',status:'reversal',difference:0.45}}}]}
  const show=()=>renderToString(createSSRApp(InquiryStep,{view:record}))
  const zh=await show()
  for(const text of ['未校准的异常','校准失败','正常参照误报','部分区域无响应','75%','变换条件后方向反转','Rotate background','暂不外推'])expect(zh).toContain(text)
  expect(zh).not.toMatch(/Spurious inference|符合预测 H2/)
  ui.primary='en'
  const en=await show()
  for(const text of ['Repaired instrument','Unresponsive strata','Direction reversed','target gain is unknown'])expect(en).toContain(text)
  ui.primary='fr'
  expect(await show()).toContain('Inversion du sens')
 })
 it('separates sampled reachability from conditional mathematical exclusions',async()=>{
  const record:ResearchStep={...view,stress_tests:[{id:'X2',path:'op.py',status:'unmeasured',replay_of:'X1',
   score_geometry:{classes:6,failed_dominant_inputs:[1,2,3],conditional_exclusions:[1,2]}}]}
  const html=await renderToString(createSSRApp(InquiryStep,{view:record}))
  expect(html).toContain('X2')
  expect(html).toContain('← X1')
  expect(html).toContain('1, 2, 3')
  expect(html).toContain('若观测半径是全局上界')
  expect(html).toContain('未测得')
 })
 it('shows the drawer launch on V2 only and hides it on retired runs',async()=>{
  for(const component of [ProjectDesk,ResearchHub]){
   const render=(s:Study)=>renderToString(createSSRApp(component,{study:s,path:'run/demo'}))
   for(const record of [study,{...study,research:{...view,kernel:1 as const}},{...study,research:view,retired:true}]){
    expect(await render(record)).not.toContain('class="trail')
   }
   const html=await render({...study,research:view})
   expect(html).toContain('科研决策')
   expect(html).toContain('When does it work?')
  }
 })
 it('keeps protocol ceiling separate from evidence and reports the measured fit direction, sensitivity and actual action',async()=>{
  const render=()=>renderToString(createSSRApp(InquiryStep,{view}))
  const zh=await render()
  for(const text of ['协议上限','D · 描述性','左减右','-0.15','逐组删除范围','符合预测 H2','Revisit the original claim.','First explanation','Another explanation','katex','仅反映拟合敏感性','缺少独立功能检验分组','Try a different distance.'])expect(zh).toContain(text)
  expect(zh).not.toMatch(/置信区间|支持 H2|已获得 A/)
  ui.primary='en'
  const en=await render()
  expect(en).toContain('Leave-one-group-out range')
  expect(en).not.toMatch(/拟合|置信|区间/)
  ui.primary='fr'
  expect(await render()).toContain('Limite du protocole')
 })
 it('never projects recorded outcomes when the selected step is earlier or failed',async()=>{
  const early={...view,step:1,comparisons:[],insights:[],changes:[],nodes:[]}
  const pending={...view,step:2,comparisons:[{...contrast,status:'error',error:'Wrong alignment',decision:undefined}],insights:[]}
  for(const record of [early,pending]){
   const html=await renderToString(createSSRApp(InquiryStep,{view:record}))
   expect(html).not.toMatch(/符合预测|逐组删除|Revisit the original|Try a different distance/)
  }
 })
 it('distinguishes custom and historical readouts from recomputed agreement and quotes source safely',async()=>{
  const advisory={observation:'Mismatch',expression:'a < b',counterexample:'Two scales',remedy:'Align units'}
  for(const readout of ['custom',undefined] as const){
   const result={...contrast.result!,readout,numerical_match:'H2'}
   const row={...view,next_question:result.interpretation+' Local prediction',comparisons:[{...contrast,result,advisory}]}
   const html=await renderToString(createSSRApp(InquiryStep,{view:row}))
   expect(html).not.toContain('符合预测 H2')
   for(const text of ['Mismatch','a &lt; b','Two scales','Align units'])expect(html).toContain(text)
   if(readout)expect(html).toContain('数值方向吻合 H2')
   else expect(html).not.toMatch(/数值方向吻合|Matched H2/)
  }
 })
 it('requests a research step, independent of the number of events, refusing other steps',async()=>{
  const fetch=vi.fn().mockResolvedValue({ok:true,json:async()=>view})
  vi.stubGlobal('fetch',fetch)
  const signal=new AbortController().signal
  expect(await researchStep('x y',5,signal)).toEqual(view)
  expect(fetch).toHaveBeenCalledWith('/api/runs/x%20y/research?step=5',expect.objectContaining({signal}))
  await expect(researchStep('x y',3,signal)).rejects.toThrow('未返回选定步骤')
 })
 it('explains the actual target receipt only from its committed step and removes future prompts when closed',async()=>{
  const render=(v:ResearchStep)=>renderToString(createSSRApp(InquiryStep,{view:v}))
  const locked:ResearchStep={...view,capabilities:{...view.capabilities!,target:'sealed'}}
  const scored={...locked,nodes:[{kind:'evaluation',id:'I1',stage:'target',reviewed:false}]}
  const done={...scored,status:'completed',nodes:[{...scored.nodes[0],reviewed:true},{kind:'decision',id:'J3',choice:'close',rationale:'End after the agreed target.'}]}
  expect(await render(view)).toContain('保留待测')
  expect(await render(locked)).toContain('已锁定 · 不可再用')
  expect(await render(locked)).not.toContain('已评测')
  expect(await render(scored)).toContain('评测进度')
  expect(await render(scored)).not.toContain('已审阅目标集')
  const final=await render(done)
  for(const label of ['本轮结论','已评测 · 不再复测','已审阅目标集','End after the agreed target.'])expect(final).toContain(label)
  expect(final).not.toMatch(/保留待测|下一步要回答什么|已封存/)
  const unused=await render({...view,status:'completed'})
  expect(unused).toContain('本轮未使用')
  expect(unused).not.toContain('下一步要回答什么')
  ui.primary='en'
  expect(await render(done)).toContain('Scored · no retest')
  ui.primary='fr'
  expect(await render(done)).toContain('Évalué · sans nouvel essai')
 })
 it('retains full long text without forcing experiment details open',async()=>{
  const q={...contrast,left:'x'.repeat(720),decision:{action:'route_methods',reason:'y'.repeat(720)}}
  const html=await renderToString(createSSRApp(InquiryStep,{view:{...view,comparisons:[q]}}))
  expect(html).toContain('完整决策依据')
  expect(html).toContain(q.left)
  expect(html).toContain(q.decision.reason)
  expect(html.indexOf('左减右')).toBeLessThan(html.indexOf(q.left))
 })
})
