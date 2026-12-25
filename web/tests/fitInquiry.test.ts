import {afterEach,describe,expect,it,vi} from 'vitest'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {defaults,ui} from '../src/i18n'
import {projects,type Study} from '../src/projects/model'
import {fitInterval,predictionLabel,trialProfile,trialValue,type Benchmark,type DiagnosticTrial,type OperatorTrial} from '../src/projects/benchmark'
import {layout,neighborhood,researchGraph} from '../src/lab/researchGraph'
import {galleryBatches} from '../src/projects/samples'
import ResearchHub from '../src/lab/ResearchHub.vue'
import StudyComparison from '../src/projects/StudyComparison.vue'
import TrialDetail from '../src/projects/TrialDetail.vue'
import FitProfile from '../src/projects/FitProfile.vue'

const first:DiagnosticTrial={
 id:'D1',title:'First fit',hypothesis:'H1',parent:'',diagnosis:'Weak margin',prediction:'Improve gain',rival:'Sampling bias',
 metric:'delta',direction:'increase',threshold:0,observed:.02,supported:true,site:'encoder',layer_id:1,
 interpretation:'Small gain',revision:'Revisit stability',cards:['U1/M9'],
 stats:{baseline:.68,candidate:.7,delta:.02,low:-.03,high:.08,stress_low:-.01,stress_high:.04,
  improved:4,harmed:2,loss_delta:.013,class_delta:[-.02,.06],fold_delta:[.05,-.01],warnings:['Sign reversal.'],neighborhood_gap:-.04}
}
const second:DiagnosticTrial={
 ...first,id:'D2',title:'Second fit',hypothesis:'H2',parent:'D1',metric:'loss_delta',direction:'decrease',threshold:-.01,
 observed:-.017,site:'classifier',layer_id:2,interpretation:'Reduced loss',revision:'Retain this choice',
 stats:{...first.stats,loss_delta:-.017,delta:0,candidate:.68}
}
const profile={accuracy:.68,rank:18,between_ratio:.4,neighbor_accuracy:.77,permutation_p:null,warnings:[],site:'encoder',n:100,layer_id:1}
const operator:OperatorTrial={
 site:'encoder.final',equation:'$$z = a + b$$',assumptions:'Separation',expectation:'Change in margin',unit_links:{'U1/M9':'Align residuals'},
 prediction:{min_fixes:3,max_harms:1,min_specificity:.015},checks:{fixes:true,harms:false,specificity:true},specificity:.03,
 effect:{
  n:100,resolved:98,epsilon:.1,direction_n:90,matched_changes:3,
  displacement_ratio:.14,score_ratio:1.44,predicted_score_ratio:1.13,cosine:.89,relative_error:.23,
  first_crossing:.53,harm_gap:1.83,harm_push:3.23,
  predicted:{changed:4,improved:3,harmed:1,delta:2/98},observed:{changed:5,improved:3,harmed:2,delta:1/98},
  actual:{changed:6,improved:4,harmed:2,delta:.02},reverse:{changed:3,improved:1,harmed:2,delta:-.01},
  null:{changed:3,improved:1,harmed:2,delta:-.01},
  dose_path:[{dose:.25,changed:1,improved:1,harmed:0,delta:1/98,ties:0}],
  predicted_by_class:[{label:1,n:49,improved:3,harmed:1}],
  examples:[{from:0,to:1,predicted:0,truth:0,gap:1.83,predicted_push:1.7,push:3.23}],
  warnings:['Local comparison excludes 2 zero-probability and 0 tied top-score rows. Full counts use argmax.']
 }
}
const latest={...profile,site:'classifier',rank:4,layer_id:2,permutation_p:.017}
const inquiry={profile:latest,profiles:[profile,latest],trials:[first,second],frontier:['D1','D2'],selection:{id:'D2',reason:'Lower loss',tradeoff:'Flat accuracy'}}
const benchmark:Benchmark={
 name:'Reference',status:'scored',policy:'Original split',train_count:100,validation_count:0,test_count:20,metric:'accuracy',seed:0,limitations:[],classes:['Green','Red'],inquiry,
 result:{n:20,metric:'accuracy',baseline:{accuracy:.75},candidate:{accuracy:.8},delta:.05,low:-.05,high:.15,improved:2,harmed:1,p_value:1,per_class:[],seconds:5,peak_mb:400}
}
const study={id:'fit-example',benchmark,project:{metric:'accuracy'},events:[],evaluations:[],hypotheses:[{id:'H1',claim:'Margin',status:'open'},{id:'H2',claim:'Stability',status:'open'}]} as unknown as Study
afterEach(()=>{vi.unstubAllGlobals();Object.assign(ui,defaults())})
describe('diagnostic revisions before a benchmark',()=>{
 it('keeps the prospective estimate separate from measured accuracy and shows exact operator provenance',async()=>{
  const pred={point:.009,raw:.01,low:-.17,high:.18,tried:2,groups:99,folds:4,leave_one_fold_low:-.01,leave_one_fold_high:.02,leave_one_group_low:0,leave_one_group_high:.04,mix_low:.005,mix_high:.015,confidence:'fragile' as const}
  const chosen:DiagnosticTrial={...first,operator,forecast:{...pred,tried:1},formal:{
    steps:[{id:'E2',scope:'query',symbol:'gate',expression:'h < 2',uses:['h'],lines:[8,9]}],bindings:{'U1/M9':'E2'},conditions:['h < 2'],proposed_contributions:['E2'],changed:['E2'],removed:[],update:'h + t * d'
  },consistency:{observed:{nonzero_displacements:7,switches:1,baseline_rank_of_new_winner:{3:1},rank_ties:0},
   rules:[{rule:'original_rank(new_winner) <= bound',bound:2,n:1,violations:1,verdict:'contradicted'}]}}
  const item={...study,benchmark:{...benchmark,inquiry:{...inquiry,trials:[chosen,second],retrieval_history:[{
    hypothesis:'H1',coverage:{units:752,matched_units:67,methods:150,positive_methods:133,links:2103,positive_links:1637},
    inspirations:[{key:'U1/M9',method:'Angular margin',source:'Study using angle',terms:['angle'],role:'primary',status:'draft',premise:'centered'}],
    failure_cases_only:[{boundary_only:'U2/M9',method:'Boundary only',contrast:'no positive support'}]
  }]},prospective:{choice:'D1',trials:['D1','D2'],forecasts:{D1:pred,D2:pred}},forecast_review:{estimated:.009,actual:.05,error:.041,inside:true}}}
  const html=await renderToString(createSSRApp(StudyComparison,{study:item,full:true,selection:'D1'}))
  for(const s of ['评分前预测与实测','+4.1','出现反例','可执行推导','L8–9','gate = h &lt; 2','拟议贡献','→ E2','752','Angular margin','Boundary only','2 个候选'])expect(html).toContain(s)
  expect(html).not.toContain('1 个候选')
  expect(html).not.toContain('已答对本次提供的全部训练样本')
  const saturated={...chosen,stats:{...chosen.stats,baseline:1,candidate:1,delta:0},forecast:{...pred,point:0,raw:0}}
  const ceiling=await renderToString(createSSRApp(TrialDetail,{trial:saturated,benchmark}))
  expect(ceiling).toContain('已答对本次提供的全部训练样本')
  const legacy=await renderToString(createSSRApp(StudyComparison,{study,full:true,selection:'D1'}))
  expect(legacy).not.toContain('评分前预测与实测')
  expect(legacy).not.toContain('可执行推导')
 })
 it('distinguishes label agreement above permutation from a negative distance gap',async()=>{
  const site={...profile,neighbor_accuracy:.48,permutation_mean:.24,neighbor_separation:-.012}
  const item={...study,benchmark:{...benchmark,inquiry:{...inquiry,profiles:[site,latest]}}}
  const html=await renderToString(createSSRApp(StudyComparison,{study:item,full:true,selection:'D1'}))
  for(const s of ['置换均值','+24','归一化距离差均值','-0.012'])expect(html).toContain(s)
 })
 it('shows pair mistakes separately from risks to previously correct rows and only counts measurable directions',async()=>{
  const pair={pair:[0,1],errors:5,correct_axis_on_errors:2,wrong_axis_on_correct:4,correct_at_risk:70,
   axis_cosines:[-.53,.25,.7,0],ties:1,median_wrong_log_gap:.35}
  const boundaries={pairs:[pair,{...pair,pair:[1,2],correct_at_risk:0,wrong_axis_on_correct:0,axis_cosines:[]}]}
  const item={...study,benchmark:{...benchmark,inquiry:{...inquiry,profiles:[{...profile,boundaries},latest]}}}
  const html=await renderToString(createSSRApp(StudyComparison,{study:item,full:true,selection:'D1'}))
  for(const s of ['pair-probe','Green ↔ Red','2 / 5','4 / 70','2 / 4','Red ↔ #2','不能据此推断最终纠正数','-0.53 · 0.25 · 0.7 · 0'])expect(html).toContain(s)
  expect(html).not.toContain('0 / 0')
  expect(await renderToString(createSSRApp(StudyComparison,{study:item,full:true,selection:'D2'}))).not.toContain('pair-probe')
 })
 it('separates discrepancies in the declared scale from accuracy targets',async()=>{
  const show=(shift_band:[number,number])=>renderToString(createSSRApp(TrialDetail,{trial:{...first,operator:{...operator,prediction:{...operator.prediction,shift_band}}},benchmark}))
  expect(await show([.01,.02])).toContain('超出预期，先检查算子实现')
  expect(await show([.13,.15])).not.toContain('超出预期')
 })
 it('uses the recorded parent for overlap and distinguishes repeated mistakes from new ones',async()=>{
  const old={retained_fixes:2,lost_fixes:3,new_fixes:2,retained_harms:0,recovered_harms:0,new_harms:2,same_code:false,changed_probabilities:50,changed_decisions:12,max_probability_difference:.3}
  const comparisons={D1:old,D2:{...old,retained_harms:1,recovered_harms:3,new_harms:1}}
  const trial={...first,id:'D3',parent:'D2',operator:{...operator,effect:{...operator.effect,comparisons}}}
  const show=(parent:string)=>renderToString(createSSRApp(TrialDetail,{trial:{...trial,parent},benchmark}))
  const text=(await show('D2')).replace(/<[^>]+>/g,'')
  for(const s of ['源码不同','概率变化 50','最大概率差 0.3','类别变化 12'])expect(text).toContain(s)
  for(const s of ['D2 → D3','重复误伤 1 / 4','保留纠正 2','失去纠正 3','新增纠正 2','挽回误伤 3','新增误伤 1'])expect(text).toContain(s)
  ui.primary='fr';ui.secondary='en'
  const earlier=await show('D1')
  for(const s of ['D1 → D3','Aucune erreur induite auparavant','No prior harms','New harms'])expect(earlier).toContain(s)
  expect(earlier).not.toContain('0 / 0')
  expect(await renderToString(createSSRApp(TrialDetail,{trial:{...first,operator},benchmark}))).not.toContain('class="comparison"')
 })
 it('separates operator predictions from the primary threshold and marks only the corresponding diagnostic nodes',async()=>{
  const trial={...first,operator}
  const item={...study,benchmark:{...benchmark,inquiry:{...inquiry,trials:[trial,second]}}}
  const graph=researchGraph(item)
  expect(graph.index.get('D1')?.status).toBe('2/3 折外预测达标')
  expect(graph.index.get('D2')?.status).toBe('达到单项阈值')
  const html=await renderToString(createSSRApp(StudyComparison,{study:item,full:true,selection:'D1'}))
  for(const s of ['算子预测与反证','达到单项阈值','未达标','≥ +1.5','>+3</b>','等长打乱通道','反方向','98 / 100','n = 100','98','encoder.final','1.13 → 1.44','Green → Green → Red','1.83 / 3.23','katex-display','Align residuals','局部外推排除了 2 条'])expect(html).toContain(s)
  for(const s of ['表中数值均为预测','0.25×','Red · n = 49'])expect(html).toContain(s)
  const old=await renderToString(createSSRApp(TrialDetail,{trial:second,benchmark}))
  expect(old).not.toContain('operator-check')
 })
 it('keeps full controls but avoids inventing local predictions on unresolved activations in bilingual mode',async()=>{
  ui.primary='fr';ui.secondary='en'
  const empty={changed:0,improved:0,harmed:0,delta:null}
  const trial={...first,operator:{...operator,effect:{...operator.effect,
   resolved:0,direction_n:0,examples:[],predicted:empty,observed:empty,matched_changes:0,cosine:null,
   predicted_score_ratio:null,relative_error:null,score_ratio:null,first_crossing:null,harm_gap:null,harm_push:null,
   warnings:['No resolvable pair of nonzero directions.']
  }}}
  const html=await renderToString(createSSRApp(TrialDetail,{trial,benchmark}))
  for(const s of ['contrôles de l’opérateur','Operator predictions and controls','Shuffled channels','0 / 100','Aucune paire','— → —','>+3</b>'])expect(html).toContain(s)
  for(const s of ['Same rows, measured','Example switches','0.25×','NaN','undefined','null%'])expect(html).not.toContain(s)
 })
 it('surfaces measured output changes without loading candidate source before a click',async()=>{
  const fetch=vi.fn()
  vi.stubGlobal('fetch',fetch)
  const impact={n:100,changed_labels:0,mean_tv:2e-8,max_probability_change:1e-7,near_identity:true}
  const trial={...first,stats:{...first.stats,impact}}
  const item={...study,benchmark:{...benchmark,inquiry:{trials:[trial]}}}
  const html=await renderToString(createSSRApp(StudyComparison,{study:item,full:true}))
  for(const text of ['data-diagnostic="D1"','aria-expanded="false"','D1 / candidate.py','0 / 100','2.000e-8','本轮预测与原模型几乎一致','标题与理由为 Agent 自述'])expect(html).toContain(text)
  expect(html).not.toContain('ol-source-line')
  ui.primary='fr';ui.secondary='en'
  const old=await renderToString(createSSRApp(TrialDetail,{runId:study.id,trial:first,benchmark}))
  expect(old).toContain('Inspect executed source')
  expect(old).toContain('Voir le code exécuté')
  expect(old).not.toContain('Predictions nearly match')
  expect(fetch).not.toHaveBeenCalled()
 })
 it('reads only the specified run and diagnostic, rejecting other trial IDs and missing legacy records',async()=>{
  const record={id:'D2',source:'def predict(): pass',impact:{n:13,changed_labels:1,mean_tv:.02,max_probability_change:.2,near_identity:false}}
  const fetch=vi.fn().mockResolvedValueOnce(new Response(JSON.stringify(record)))
    .mockResolvedValueOnce(new Response(JSON.stringify(record))).mockResolvedValueOnce(new Response('',{status:404}))
  vi.stubGlobal('fetch',fetch)
  expect(await projects.diagnostic('run X/Y','D2')).toEqual(record)
  expect(fetch).toHaveBeenCalledWith('/api/projects/runs/run%20X%2FY/diagnostics/D2',expect.objectContaining({method:'GET'}))
  await expect(projects.diagnostic('run X/Y','D1')).rejects.toThrow()
  await expect(projects.diagnostic('older','D1')).rejects.toThrow()
 })
 it('keeps hypothesis and revision edges distinct and routes only the selected candidate to F1',()=>{
  const g=researchGraph(study)
  expect(g.edges).toEqual([{from:'H1',to:'D1'},{from:'H2',to:'D2'},{from:'D1',to:'D2'},{from:'D2',to:'F1'}])
  expect(g.index.get('D2')?.direction).toBeUndefined()
  expect(g.index.get('D1')?.evidence).toBeUndefined()
  expect(g.index.get('F1')?.lane).toBe('F')
  expect(layout(g,1130,'D1',false).links.map(x=>x.id)).toContain('D1→D2')
  expect(neighborhood(g,'F1',true).parents.size).toBe(4)
  const frozen=researchGraph({...study,benchmark:{...benchmark,status:'frozen'}})
  expect(frozen.index.has('F1')).toBe(false)
  expect(frozen.index.get('D2')?.selectedTrial).toBe(true)
  expect(galleryBatches(study).map(r=>r.id)).toEqual(['F1'])
  expect(researchGraph({...study,retired:true}).nodes).toEqual([])
 })
 it('renders diagnosis as a separate lane, outside attribution and intervention validation',async()=>{
  const html=await renderToString(createSSRApp(ResearchHub,{study}))
  for(const text of ['训练集内诊断','独立测试','data-node="D1"','data-node="D2"','data-node="F1"','fit-profile'])expect(html).toContain(text)
  expect(html).not.toContain('干预验证')
  expect(html).not.toContain('干预方向')
 })
 it('keeps the independent readout first and shows threshold, measured revision and selection details',async()=>{
  const html=await renderToString(createSSRApp(StudyComparison,{study,full:true}))
  expect(html.indexOf('测试分区实测')).toBeLessThan(html.indexOf('训练集内诊断'))
  for(const text of ['Lower loss','Flat accuracy','-0.017','-0.01','[-3, +8]','[-1, +4]','Reduced loss','M9','U1','Green','Red','Sign reversal.','非支配候选','修订自','classifier'])expect(html).toContain(text)
  const earlier=await renderToString(createSSRApp(StudyComparison,{study,full:true,selection:'D1'}))
  expect(earlier).toContain('Revisit stability')
  expect(earlier).toContain('encoder')
  expect(earlier).not.toContain('Lower loss')
  expect(earlier).toContain('未计算')
  expect(trialProfile(inquiry,first)).toBe(profile)
 })
 it('shows explained variance and distinguishes empty confidence groups from zero errors',async()=>{
  const html=await renderToString(createSSRApp(FitProfile,{profile:{...profile,variance_shares_top8:[.51,.16],
   confidence_bins:[{low:0,high:.5,n:0,error:null},{low:.5,high:1,n:100,error:0}]}}))
  for(const label of ['PC2','67%','n = 0','—','[50%, 100%]','width:0%'])expect(html).toContain(label)
 })
 it('keeps absent neighborhood contrasts undefined and represents loss in its original units',async()=>{
  const picked=await renderToString(createSSRApp(TrialDetail,{trial:second,benchmark:{...benchmark,inquiry:{...inquiry,trials:[{...first,stats:{...first.stats,n:100}},second]}}}))
  expect(picked).toContain('实际选中记录')
  expect(picked).toContain('答对 70 / 100')
  expect(picked).toContain('新增错误 2')
  expect(predictionLabel(first)).toBe('达到单项阈值')
  expect(predictionLabel({...first,supported:false})).toBe('未达单项阈值')
  const caution={...first,stats:{...first.stats,warnings:['The accuracy difference changes sign across outer folds.']}}
  expect(await renderToString(createSSRApp(TrialDetail,{trial:caution,benchmark}))).toContain('部分折有提升')
  const missing={...first,metric:'neighborhood_gap',observed:null,supported:false}
  expect(predictionLabel(missing)).toBe('无法计算')
  expect(trialValue('loss_delta',.025)).toBe('+0.025')
  expect(trialValue('worst_fold',-.025)).toBe('-2.5 个百分点')
  expect(fitInterval(NaN,.01)).toBe('—')
  ui.primary='fr';ui.secondary='en'
  const html=await renderToString(createSSRApp(TrialDetail,{trial:missing,benchmark}))
  for(const text of ['Non calculable','Undefined','Stress bounds','Neighborhood gain gap'])expect(html).toContain(text)
 })
 it('distinguishes no recorded sensitivity, a tie, a small positive shift and an impossible tie',async()=>{
  const show=(break_even_tv?:number|null,break_even_prior?:number[]|null)=>{
   const trial={...first,stats:{...first.stats,break_even_tv,break_even_prior,class_support:[50,50]}}
   return renderToString(createSSRApp(TrialDetail,{trial,benchmark})).then(html=>html.replace(/<!--.*?-->/g,''))
  }
  expect(await show()).not.toContain('break-even')
  const zero=await show(0,[.5,.5])
  expect(zero).toContain('>0%</strong>')
  expect(zero).toContain('50% → 50%')
  const moved=await show(.25,[.75,.25])
  for(const text of ['>25%</strong>','Green','50% → 75%','50% → 25%','不能据此推断测试集分布'])expect(moved).toContain(text)
  expect(await show(.000001)).toContain('&lt;0.005%')
  const impossible=await show(null,null)
  expect(impossible).toContain('仅靠调整类别占比无法归零')
  expect(impossible).not.toContain('假设增益归零时')
 })
 it('opens a live training diagnostic before selection and before F1, with undefined profile measurements',async()=>{
  const raw={...profile,neighbor_accuracy:null,between_ratio:null}
  const live={...study,status:'running' as const,benchmark:{...benchmark,status:'exploring' as const,result:undefined,inquiry:{profile:raw,trials:[first]}}}
  const overview=await renderToString(createSSRApp(StudyComparison,{study:live}))
  expect(overview).toContain('D1 · 查看诊断')
  const results=await renderToString(createSSRApp(StudyComparison,{study:live,full:true,selection:'D1'}))
  for(const text of ['查看训练集内诊断','data-trial="D1"','Small gain','Revisit stability','跨组近邻准确率','—'])expect(results).toContain(text)
  expect(results).not.toContain('测试分区实测')
  expect(results).not.toContain('已选候选')
  const hub=await renderToString(createSSRApp(ResearchHub,{study:live}))
  expect(hub).toContain('data-node="D1"')
  expect(hub).not.toContain('data-node="F1"')
 })
 it('shows a class-mix retrospective strictly after independent scoring',async()=>{
  const profile={correct:40,mistakes:0,fixed:0,harmed:0,repair_rate:null,damage_rate:0,break_even_error:null}
  const transfer={selected:'D2',training_delta:-.04,reweighted_delta:-.01,mix_effect:.03,residual:.06,actual_delta:.05,reversed:true,tv:.35,
   error_shift:{fit:profile,test:profile,reweighted:null,remaining:null}}
  const item={...study,benchmark:{...benchmark,transfer}}
  const html=await renderToString(createSSRApp(StudyComparison,{study:item,full:true}))
  expect(html.indexOf('测试分区实测')).toBeLessThan(html.indexOf('评分后回顾'))
  expect(html).toContain('训练折缺少原错或原对样本')
  expect(html.indexOf('评分后回顾')).toBeLessThan(html.indexOf('训练集内诊断'))
  for(const text of ['增益方向反转','仅换为测试类别占比','35%','>+3</b>','>+6</b>','未用于选择候选'])expect(html).toContain(text)
  const pending={...item,benchmark:{...item.benchmark,status:'frozen' as const}}
  expect(await renderToString(createSSRApp(StudyComparison,{study:pending,full:true}))).not.toContain('评分后回顾')
 })
})
