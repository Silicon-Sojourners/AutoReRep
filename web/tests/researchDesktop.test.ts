import {afterEach,describe,expect,it} from 'vitest'
import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {defaults,ui} from '../src/i18n'
import {researchGraph} from '../src/lab/researchGraph'
import {directionRows,panelResult,replications,trainingComparison,type Benchmark,type DiagnosticTrial,type Implementation,type SeedReview} from '../src/projects/benchmark'
import type {Study} from '../src/projects/model'
import {sourceLabel,type SourceProtocol} from '../src/projects/protocol'
import TrialReview from '../src/projects/SeedReview.vue'
import ResponseLab from '../src/projects/ResponseLab.vue'
import ImplementationChecks from '../src/projects/ImplementationChecks.vue'
import StudyComparison from '../src/projects/StudyComparison.vue'
import TrainingReview from '../src/projects/TrainingReview.vue'
import MathReview from '../src/projects/MathReview.vue'
import {mathReview,type MathReview as MathRecord} from '../src/projects/mathReview'

const record:Implementation={
 findings:[{kind:'self_difference',step:'s3',expression:'x - x',detail:'Zero vector',cards:['U4']}],
 checks:[
  {rule:'active_scale',assertion:[.1,.5],verdict:'contradicted',n:3,violations:1,examples:[{row:22,value:.6,active:true}]},
  {rule:'activity_rule',assertion:['gap','<',.4],verdict:'observed',n:60,violations:0},
 ],
 retest:{
  parent:'D1',prior_patterns:['selector_identity'],remaining_patterns:['self_difference'],
  checks:[{rule:'activity_rule',before:4,after:null,verdict:'changed_or_dropped',
   original_replay:{rule:'activity_rule',assertion:['gap','<',.3],verdict:'contradicted',n:60,violations:7}}]
 }
}
const diagnostic:DiagnosticTrial={
 id:'D2',title:'Training-only operator',site:'layer',parent:'D1',hypothesis:'H2',diagnosis:'',prediction:'',rival:'',metric:'delta',direction:'increase',
 threshold:0,observed:.02,supported:true,cards:[],
 seed_evidence:{
  rows:[{seed:17,delta:.02,improved:4,harmed:2,loss_delta:-.002,reverse:-.02,null:.02},
        {seed:41,delta:-.04,improved:3,harmed:7,loss_delta:.01,reverse:0,null:0}],
  worst:-.04,mean:-.01,positive:1,shared_fixes:2,shared_harms:2,conflicting:1,beats_controls:0
 },
 stats:{baseline:.8,candidate:.82,delta:.02,low:0,high:.04,stress_low:0,stress_high:.03,improved:4,harmed:2,loss_delta:0,class_delta:[],fold_delta:[],warnings:[]}
}
function fixture():Benchmark{
 const rows:SeedReview['rows']=[17,41,73,101,137].map((seed,i)=>({
  seed,role:i<2?'development':'replication',baseline:.65,candidate:i<2?.74:.67,delta:i<2?.09:.02,
  low:i===4?-.01:.01,high:.10,improved:i<2?12:5,harmed:3,loss_delta:-.001,macro_f1_delta:0
 }))
 return {
  metric:'accuracy',status:'scored',name:'Sweep',seed:17,test_count:100,train_count:100,validation_count:10,policy:'',limitations:[],
  inquiry:{trials:[diagnostic]},
  result:{baseline:{accuracy:.65},candidate:{accuracy:.74},delta:.09,n:100,metric:'accuracy',low:.01,high:.1,
   improved:12,harmed:3,p_value:null,per_class:[],seconds:0,peak_mb:0},
  seed_review:{same_program:true,rows,replication:{mean:.02,minimum:.02,n:3,positive:3,low:.005,high:.07,all_supported:false,
   shared_fixes:1,shared_harms:0,conflicts:2}}
 }
}
const study=(benchmark:Benchmark)=>({id:'example',benchmark,project:{metric:'accuracy'},events:[],evaluations:[],hypotheses:[]} as unknown as Study)
function fullDiagnostic():DiagnosticTrial{
 const rows=[17,41].map(seed=>({
  seed,baseline:.88,candidate:.91,delta:.03,improved:6,harmed:3,
  loss_before:.52,loss_after:.48,loss_delta:-.04,margin_before:.32,margin_after:.33,margin_delta:.01
 }))
 return {...diagnostic,
  full_training:{n:100,rows,mean:.03,shared_errors:9,shared_fixes:5,shared_harms:2,checked:200,mismatch:0},
  support_contrast:{
   rows:rows.map((r,i)=>({...r,candidate:.89,improved:2,harmed:1,delta:.01,support_gap:.02,checkpoint_gap:i?.05:-.01,
    baseline_errors:{both_wrong:7,full_only:5,fold_only:13,both_correct:75}
   })).reverse(),
   mean:.01,support_gap:.02,checkpoint_gap:.02
  }
 }
}
afterEach(()=>Object.assign(ui,defaults()))
function mathFixture(){
 const b=fixture(),d=fullDiagnostic()
 const record:MathRecord={
  version:1,
  checks:[
   {id:'D1',status:'rejected',direction:'increase',potential:'$f(x)$',step_rule:'adaptive',gate_scope:'query',
    checked:110,mismatches:7,active:93,reversed:4,errors:['Row 42: expected +0.5, observed −0.4.'],warnings:['One gate unavailable.'],facts:['Mask observed in fit only.']},
   {id:'D2',status:'passed',direction:'decrease',potential:'$f(x)$',step_rule:'constant',gate_scope:'none',
    checked:110,mismatches:0,active:105,reversed:0,errors:[],warnings:[],facts:[]}
  ],
  leads:[
   {id:'L1',source:'D1',dose:-.5,full:[.017,.003],folds:[.00001,-.001],status:'tested',trial:'D2',reason:'Check the negative step.'},
   {id:'L2',source:'prior/D1',dose:-1,full:[0],folds:[],status:'pending',reason:'Past run.'}
  ],
  repairs:[{id:'R1',title:'Correct the step',errors:['Check the norm.']}]
 }
 b.inquiry={trials:[{...d,id:'D1',parent:''},{...d,parent:''}],math_review:record}
 return {b,record}
}
describe('math review',()=>{
 it('uses registered equations, hides repr and separates declared steps from measured projections',async()=>{
  const {b,record}=mathFixture()
  const q=b.inquiry!
  record.checks[0].potential="['do_not_parse(h)', 'x']"
  record.checks[0].warnings=['full/17 actual along reference = 0.497505 times the declared step (least squares). Inspect signs.',
   'folds/41 actual along reference = 0.497472 times the declared step (least squares). Inspect signs.']
  const render=()=>renderToString(createSSRApp(MathReview,{review:mathReview(q,'D1')!}))
  expect(await render()).not.toContain('do_not_parse')
  const law={direction:'decrease',gate_scope:'both',step_rule:'constant',potential:['x = h.double()', 'x.sum()'],step:['2.5e-4'],when:'x.mean() < 1',field:'h * 2'} as const
  q.trials[0].operator={prediction:{law:{...law,potential:[...law.potential],step:[...law.step]}}} as DiagnosticTrial['operator']
  const html=await render()
  for(const term of ['减小势函数','固定步长','拟合与查询均筛选','0.497472 – 0.497505','2.5e-4','登记公式','x = h.double()','x.sum()','x.mean() &lt; 1','h * 2','适用限制 · 2'])expect(html).toContain(term)
  expect(html).not.toMatch(/do_not_parse|自适应步长|步长表达式/)
  expect(html.split('class="observations"')[1]).not.toContain(' open')
  q.trials[0].operator!.prediction.law!.step=['m = x.norm()', '0.15 * m']
  const long=await render()
  expect(long.split('class="observations"')[0]).not.toContain('0.15 * m')
  expect(long).toContain('步长表达式')
  expect(long).toContain('0.15 * m')
 })
 it('shows a correction on the matching diagnosis only and keeps its optional explanation collapsed',async()=>{
  const {b,record}=mathFixture()
  const correction={id:'D1',mismatches:7,checked:110,verdict:'No inference about the intended dose is valid from this execution.'}
  record.corrections={D1:correction,D2:{...correction,reading:'Wrong trial'}}
  const show=()=>renderToString(createSSRApp(MathReview,{review:mathReview(b.inquiry)!}))
  const zh=await show()
  expect(zh.match(/解读更正/g)).toHaveLength(1)
  expect(zh).toContain('本次执行无法说明预定干预强度的效果。')
  expect(zh).not.toMatch(/模型更正说明|Wrong trial/)
  expect(mathReview(b.inquiry,'D2')!.checks[0].correction).toBeUndefined()
  record.corrections.D1={...correction,reading:'Recheck the **coefficient**.'}
  ui.primary='en'
  const en=await show()
  expect(en).toContain(correction.verdict)
  expect(en).toContain('<strong>coefficient</strong>')
  expect(en).toContain('<details class="rationale"')
  expect(en).not.toMatch(/<details class="rationale"[^>]* open|[\u3400-\u9fff]/)
  ui.primary='fr'
  expect(await show()).toContain('Interprétation corrigée')
 })
 it('displays finite raw response ratios in ascending order only for leads that recorded them',async()=>{
  const {b,record}=mathFixture()
  const show=()=>renderToString(createSSRApp(MathReview,{review:mathReview(b.inquiry)!}))
  expect(await show()).not.toMatch(/响应幅度比|解读更正/)
  record.leads[0].response_ratios=[1.75,.75,.8,1.54]
  record.leads[1].response_ratios=[]
  const html=await show()
  expect(html.match(/响应幅度比/g)).toHaveLength(1)
  expect(html).toContain('0.75 – 1.75')
  expect(record.leads[0].response_ratios).toEqual([1.75,.75,.8,1.54])
  record.leads[0].response_ratios=[.7,NaN]
  expect(await show()).not.toMatch(/响应幅度比|NaN/)
 })
 it('aggregates conditional checks on active rows without counting unknown panels as proof',async()=>{
  const {b,record}=mathFixture()
  const unknown={kind:'unknown',regime:'full',seed:17,checked:0,failures:0,turn_before_unit:0} as const
  record.checks[0].analytic=[
   {...unknown,kind:'quadratic',checked:24,failures:1,turn_before_unit:3},
   {...unknown,kind:'quadratic',regime:'folds',checked:31,failures:2,turn_before_unit:5},
   {...unknown,seed:41,checked:38}
  ]
  record.checks[1].analytic=[unknown]
  const review=mathReview(b.inquiry)!
  expect(review.checks[0].coverage).toEqual({checked:55,failures:3,peaks:8,kinds:['quadratic']})
  const zh=await renderToString(createSSRApp(MathReview,{review}))
  for(const label of ['解析核对 / 活跃','55 / 93','3 / 55','整步前达峰','>8<','干预位置','layer','势函数达峰不代表准确率最高'])expect(zh).toContain(label)
  const uncovered=zh.split('data-check="D2"')[1].split('class="leads"')[0]
  expect(uncovered).toContain('无解析覆盖')
  expect(uncovered).toContain('数值核对通过')
  expect(uncovered).toContain('0 / 105')
  expect(uncovered).not.toMatch(/超出容差|整步前达峰/)
  ui.primary='en'
  const en=await renderToString(createSSRApp(MathReview,{review}))
  expect(en).toContain('No analytic coverage')
  expect(en).toContain('At most quadratic')
  expect(en).not.toMatch(/[\u3400-\u9fff]/)
 })
 it('keeps a minimum response cosine separate from accuracy gains and missing values',async()=>{
  const {b,record}=mathFixture()
  record.leads[0].cosines=[.77,.654321,.8,.65]
  record.leads[1].cosines=[]
  const review=mathReview(b.inquiry)!
  expect(review.leads[0].minCosine).toBe(.65)
  expect(review.leads[1].minCosine).toBeUndefined()
  const html=await renderToString(createSSRApp(MathReview,{review}))
  expect(html.match(/概率变化最小余弦/g)).toHaveLength(1)
  expect(html).toContain('>0.65<')
  record.leads[0].cosines=[1,0]
  expect(mathReview(b.inquiry)!.leads[0].minCosine).toBe(0)
 })
 it('collapses each draft and raw traceback, leaving the historical order intact',async()=>{
  const {b,record}=mathFixture()
  const trace='Traceback (most recent call last)\n  at operator(x)\nError: <unsafe> $x$'
  record.repairs=Array.from({length:60},(_,i)=>({id:'R'+(i+1),title:'Untested',errors:[trace]}))
  record.checks[0].errors=[trace]
  const html=await renderToString(createSSRApp(MathReview,{review:mathReview(b.inquiry)!}))
  expect(html.match(/<details class="trace"/g)).toHaveLength(61)
  expect(html).not.toMatch(/<unsafe>|<details class="trace" open/)
  expect(html).toContain('&lt;unsafe&gt; $x$')
  expect(html.indexOf('>R60<')).toBeLessThan(html.indexOf('>R1<'))
  expect(record.repairs[0].id).toBe('R1')
 })
 it('keeps local checks, counterfactual seed gains and measured follow-ups distinct',async()=>{
  ui.primary='en'
  const {b}=mathFixture()
  const html=await renderToString(createSSRApp(StudyComparison,{study:study(b),full:true}))
  const section=html.split('<section class="math-review')[1].split('</section>')[0]
  for(const part of ['Local check passed','Check failed','7 / 110','Row 42','Mask observed in fit only','One gate unavailable','katex',
    'Reverse','+1.7 / +0.3','+0.001 / -0.1','Measured mean','+3','-1','Repair history','Check the norm.'])expect(section).toContain(part)
  expect(section).not.toMatch(/[\u3400-\u9fff]|independent support|NaN|undefined/)
  const prior=section.split('data-lead="L2"')[1]
  expect(prior).toContain('Pending')
  expect(prior).toContain('prior/D1')
  expect(prior).not.toContain('Measured mean')
  expect(prior).not.toContain('<button')
 })
 it('links follow-ups only through an explicit source and trial in the same run',()=>{
  const {b,record}=mathFixture()
  const graph=()=>researchGraph(study(b))
  const edge={from:'D1',to:'D2'}
  expect(graph().edges).toContainEqual(edge)
  expect(graph().index.get('D2')?.math?.checks.map(c=>c.id)).toEqual(['D2'])
  expect(graph().index.get('D1')?.math?.leads.map(l=>l.id)).toEqual(['L1'])
  expect(graph().index.get('F1')?.math).toBeUndefined()
  record.leads[0].source='prior/D1'
  expect(graph().edges).not.toContainEqual(edge)
  expect(graph().index.get('D1')?.math?.leads).toEqual([])
  record.leads[0].source='D1'
  record.leads[0].status='pending'
  expect(graph().edges).not.toContainEqual(edge)
  expect(mathReview(b.inquiry,'D1')!.leads[0].result).toBeUndefined()
 })
 it('shows refutations without substituting the original trial or claiming an unseen measurement',async()=>{
  const {b,record}=mathFixture()
  record.leads[0].status='refuted'
  record.leads[0].trial='D9'
  const html=await renderToString(createSSRApp(MathReview,{review:mathReview(b.inquiry,'D1')!,trial:'D1'}))
  expect(html).toContain('已反驳')
  expect(html).toContain('D9 未关联本轮实测记录')
  expect(html).not.toMatch(/实测均值|修订记录|prior\/D1|局部核对通过/)
  ui.primary='fr'
  expect(await renderToString(createSSRApp(MathReview,{review:mathReview(b.inquiry)!}))).toContain('Réfutée')
 })
 it('does not invent a review for a legacy run or an empty ledger',async()=>{
  const b=fixture()
  expect(mathReview(b.inquiry)).toBeUndefined()
  b.inquiry!.math_review={version:1,checks:[],leads:[],repairs:[]}
  expect(mathReview(b.inquiry)).toBeUndefined()
  const html=await renderToString(createSSRApp(StudyComparison,{study:study(b),full:true}))
  expect(html).not.toContain('推导与反证')
 })
})
describe('research desktop',()=>{
 it('keeps full-only probes traceable without treating them as evaluated candidates',async()=>{
  const b=fixture(),d=fullDiagnostic()
  const probe={id:'T1',site:d.site,title:'Probe',hypothesis:d.hypothesis,full_training:d.full_training!}
  b.inquiry={full_training:true,training_probes:[probe],trials:[{...d,training_probe:probe.id}]}
  const graph=researchGraph(study(b))
  expect(graph.index.get('T1')?.trial).toBeUndefined()
  expect(graph.index.get('T1')?.status).toBe('仅拟合集探查')
  expect(graph.index.get('D2')?.references).toContain('T1')
  expect(graph.index.get('F1')?.references).not.toContain('T1')
  expect(trainingComparison(probe)?.folded).toBeUndefined()
  const html=await renderToString(createSSRApp(StudyComparison,{study:study(b),full:true,selection:'T1'}))
  const fit=html.split('<section class="training-review')[1].split('</section>')[0]
  expect(fit).toContain('拟合集探查')
  expect(fit).toContain('不参与候选选择或独立测试')
  expect(fit).not.toMatch(/A − B|B − C|已选/)
 })
 it('shows full training before fold controls, distinct from the independent outcome',async()=>{
  const b=fixture(),d=fullDiagnostic()
  const show=()=>renderToString(createSSRApp(StudyComparison,{study:study(b),full:true}))
  expect(await show()).not.toContain('拟合内与折外')
  b.inquiry={full_training:true,trials:[d,{...d,id:'D3',full_training:undefined}]}
  const html=await show()
  expect(html).toContain('折外对照 · 首种子 S17')
  const fit=html.split('<section class="training-review')[1].split('</section>')[0]
  for(const term of ['88% → 91%','+3 个百分点','5 / 2','0 / 200','A − B','B − C','仅折外错','6 / 3','2 / 1','4 / 2','-1 个百分点','0.52 → 0.48','泛化收益仍须独立测试'])expect(fit).toContain(term)
  expect(fit).not.toMatch(/S73|S101|S137|D3/)
  const graph=researchGraph(study(b))
  expect(graph.index.get('D2')?.reading).toBe('拟合内 +3 个百分点')
  expect(graph.index.get('F1')?.reading).toContain('+2 个百分点')
  ui.primary='en'
  const compact=await renderToString(createSSRApp(TrainingReview,{trials:[d],compact:true}))
  expect(compact).toContain('In-sample accuracy')
  expect(compact).toContain('Neither gap alone proves memorization')
  expect(compact).not.toMatch(/[\u3400-\u9fff]|Evidence Hub|D3|S73/)
 })
 it('never invents a missing or unpaired support contrast',async()=>{
  const d=fullDiagnostic()
  d.support_contrast!.rows[0].seed=17
  expect(trainingComparison(d)?.contrast).toBeUndefined()
  d.seed_evidence={...d.seed_evidence!,rows:d.seed_evidence!.rows.slice(0,1)}
  expect(trainingComparison(d)?.folded).toBeUndefined()
  d.full_training!.rows=d.full_training!.rows.slice(0,1)
  d.full_training!.checked=0
  delete d.seed_evidence
  delete d.support_contrast
  const html=await renderToString(createSSRApp(TrainingReview,{trials:[d]}))
  expect(html).toContain('原读出可能已见过这些样本')
  expect(html).toContain('B 只在拟合算子时排除本折')
  expect(html).not.toMatch(/>C<\/th>/)
  expect(html).not.toMatch(/A − B|B − C|位移不符|NaN|0 \/ 0/)
 })
 it('ties displacement, reverse controls and panel forecasts to their own trials',async()=>{
  ui.primary='en'
  const b=fixture()
  const show=()=>renderToString(createSSRApp(StudyComparison,{study:study(b),full:true}))
  expect(await show()).not.toContain('Direction checks and cross-seed forecast')
  b.inquiry!.trials=[
   {...diagnostic,direction_check:{checked:212,mismatch:8,reversed:2,seeds:2,reverse_wins:1,
    shared_errors:7,shared_fixes:0,shared_harms:4,half_mean:.017,reverse_mean:-.007,
    active_disagreements:6,observed:83,independent_fit:false,identical_expression:true,
    rows:[{seed:17,curve:{minus:{fixes:14,harms:11,delta:.03}}}]}},
   {...diagnostic,id:'D3',seed_evidence:undefined},
   {...diagnostic,id:'D4',seed_evidence:undefined,direction_check:{checked:212,mismatch:0,reversed:0,seeds:2,reverse_wins:0,
    shared_errors:7,shared_fixes:0,shared_harms:0,half_mean:0,reverse_mean:0,observed:0,independent_fit:false}}
  ]
  b.inquiry!.panel_forecasts={
   D3:{point:.004,raw:.008,reliability:.5,worst_seed:-.008,worst_fold:-.103},
   unknown:{point:.997,raw:1,reliability:.99,worst_seed:1,worst_fold:1}
  }
  const html=await show()
  const body=html.split('Direction checks and cross-seed forecast')[1].split('</section>')[0]
  expect(body).toContain('8 / 212')
  expect(body).toContain('83 / 212')
  expect(body).toContain('14 / 11')
  expect(body).toContain('The witness repeats the implementation')
  expect(body).toContain('The fitting step was not independently checked')
  expect(body).toContain('0 / 4')
  expect(body).toContain('1 / 2')
  expect(body).toContain('+1.7 pp')
  expect(body).toContain('-0.7 pp')
  expect(body).toContain('+0.4 pp')
  expect(body).toContain('-10.3 pp')
  expect(body).not.toContain('+99.7')
  expect(body).not.toMatch(/[\u3400-\u9fff]|held.out|validated/i)
  const [first,second,zero]=body.split(/D[34] · Evidence Hub/)
  expect(first).not.toContain('Raw estimate')
  expect(second).not.toContain('Mismatched')
  expect(zero).toContain('Direction agreement cannot be assessed')
  expect(zero).toContain('Only query-time displacements were compared')
  ui.primary='zh'
  expect(await show()).toContain('反向更优的种子')
  expect(await show()).toContain('无法判定方向是否吻合')
 })
 it('compares only the frozen panel estimate to the replication mean',async()=>{
  const b=fixture()
  const panel={point:.016,raw:.032,reliability:.5,worst_seed:-.002,worst_fold:-.02}
  b.inquiry!.panel_forecasts={D2:{...panel,point:.4}}
  expect(panelResult(b)).toBeUndefined()
  b.prospective={choice:'D2',trials:['D2'],forecasts:{},panel_forecasts:{D2:panel}}
  expect(directionRows(b)[0].forecast?.point).toBe(.016)
  const reviewed=panelResult(b)!
  expect(reviewed.actual).toBe(.02)
  expect(reviewed.error).toBeCloseTo(.004)
  expect(reviewed.zero).toBe(.02)
  const html=await renderToString(createSSRApp(StudyComparison,{study:study(b),full:true}))
  expect(html).toContain('零增益预测误差')
  expect(html).toContain('0.4 个百分点')
  expect(panelResult({...b,status:'frozen'})).toBeUndefined()
  expect(panelResult({...b,prospective:{...b.prospective,choice:'D1'}})).toBeUndefined()
  expect(panelResult({...b,prospective:{...b.prospective,panel_forecasts:undefined}})).toBeUndefined()
 })
 it('keeps unavailable group effects distinct from zero and labels the post-test audit',async()=>{
  ui.primary='en'
  const review=fixture().seed_review!
  const empty={n:0,common_errors:0,stable_correct:0,shared_fixes:0,shared_harms:0,fix_rate:null,harm_rate:null,delta:null}
  const group={...empty,n:100,common_errors:27,shared_fixes:3,stable_correct:67,shared_harms:2,delta:.02}
  review.repair_cohorts={opposed:group,other:empty,all:group}
  const html=await renderToString(createSSRApp(TrialReview,{review}))
  expect(html).toContain('Geometric clues and observed corrections')
  expect(html).toContain('Groups use no test labels')
  expect(html).toContain('3 / 27')
  expect(html).toContain('2 / 67')
  expect(html).toContain('—')
  expect(html).not.toMatch(/[\u3400-\u9fff]/)
 })
 it('separates the primary development score, the held-out result, and mechanism evidence',async()=>{
  ui.primary='en'
  expect(sourceLabel({origin:'project'} as SourceProtocol)).toBe('Project protocol')
  const b=fixture(),app=createSSRApp(StudyComparison,{study:study(b),full:true})
  const html=await renderToString(app)
  expect(html).toContain('3 / 3 positive')
  expect(html).toContain('Mean gain over 3 held-out seeds')
  expect(html).toContain('Not all intervals positive')
  expect(html).toContain('cannot establish a mechanism')
  expect(html).toContain('Development seed')
  expect(html).toContain('Conflicting outcomes')
  expect(html).not.toMatch(/[\u3400-\u9fff]/)
  const node=researchGraph(study(b)).index.get('F1')
  expect(node?.reading).toContain('+2 pp')
  expect(node?.reading).not.toContain('+9 pp')
 })
 it('does not promote stale, partial or duplicated seeds to held-out evidence',()=>{
  const b=fixture()
  expect(replications({...b,status:'frozen'})).toBeUndefined()
  expect(replications({...b,seed_review:undefined})).toBeUndefined()
  const s=b.seed_review!
  expect(replications({...b,seed_review:{...s,same_program:false}})).toBeUndefined()
  expect(replications({...b,seed_review:{...s,rows:s.rows.slice(1)}})).toBeUndefined()
  expect(replications({...b,seed_review:{...s,rows:s.rows.slice(0,-1)}})).toBeUndefined()
  s.rows[4].seed=17
  expect(replications(b)).toBeUndefined()
 })
 it('reserves the all-positive label for both the aggregate and the individual intervals',async()=>{
  const b=fixture(),s=b.seed_review!
  s.rows[4].low=.005
  s.replication.low=-.001
  expect(replications(b)).toBe(s)
  s.replication.all_supported=true
  expect(replications(b)).toBeUndefined()
  s.replication.low=.001
  const html=await renderToString(createSSRApp(TrialReview,{review:replications(b)}))
  expect(html).toContain('均值与各验证区间均为正')
  expect(html).toContain('共同纠正')
 })
 it('keeps reviewed outcomes out of the interactive training plot',async()=>{
  ui.primary='en'
  const benchmark=fixture()
  const plot=()=>renderToString(createSSRApp(ResponseLab,{benchmark,selection:'D2'}))
  const before=await plot()
  expect(before).toContain('Training folds only')
  expect(before).toContain('Beats both controls')
  expect(before).toContain('S41')
  expect(before).not.toContain('S73')
  delete benchmark.seed_review
  delete benchmark.result
  expect(await plot()).toBe(before)
 })
 it('presents changed claims and old-rule replay separately from measured agreement',async()=>{
  const show=()=>renderToString(createSSRApp(ImplementationChecks,{record,trial:'D2'}))
  const zh=await show()
  expect(zh).toContain('断言已改动或撤回')
  expect(zh).toContain('沿用原断言复算')
  expect(zh).toContain('7 / 60')
  expect(zh).toContain('#22')
  ui.primary='en'
  const en=await show()
  expect(en).toContain('Assertion changed or withdrawn')
  expect(en).toContain('Original assertion replay')
  expect(en).toContain('Mismatch observed')
  expect(en).not.toMatch(/[\u3400-\u9fff]|fixed|repaired/i)
 })
})
