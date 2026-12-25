import {afterEach,describe,expect,it} from 'vitest'
import {defaults,ui,useSingleLanguage} from '../src/i18n'
import {executiveBrief} from '../src/projects/executiveBrief'
import type {HubDecision} from '../src/projects/hub'
import type {Study} from '../src/projects/model'
import type {StudyResults,StudyTrial} from '../src/projects/studyResults'

function fixture(){
  const trial:StudyTrial={
    id:'D1',hypothesis:'H1',role:'specialist',title:'Candidate',units:[],formula:'x',forecast:'',code:'',
    result:{scope:'cross_fit',partitions:3,n:30,n_groups:15,baseline:75,candidate:77,interval:null,wins:3,losses:1}
  }
  const decision:HubDecision={
    id:'J1',trial:'D1',hypothesis:'H1',evidence:'E1',parents:[],action:'check',choice:'freeze',
    validity:'V',level:'D',direction:1,reason:'',gate:false,allowed:[],
    audit:{scope:'cross_fit',validity:'V',baseline:75,candidate:77,n:30,n_groups:15,fold_gains:[1,2,3]}
  }
  const results:StudyResults={
    trials:[trial],metric:'accuracy',higher:true,unit:'%',model:'model',train_count:30,test_count:100
  }
  const study={status:'completed',study_results:results,hub:{status:'closed',decisions:[decision]}} as Study
  function score(){
    results.selected='D1'
    results.final={scope:'target',baseline:70,candidate:71,interval:[.2,2],wins:5,losses:4,n:100}
    study.hub!.status='reported'
    return results.final
  }
  return {trial,decision,results,study,score}
}

afterEach(()=>Object.assign(ui,defaults()))

describe('Research executive brief',()=>{
  it('converts a score gain to counts only if paired results agree with the sample denominator',()=>{
    const {study,score,trial}=fixture()
    const final=score()
    trial.role='control'
    final.details={guard_ok:true,cross_entropy:[.341,.299],changed:12}
    const b=executiveBrief(study)!
    expect(b.headline).toContain('多判对了 1 个样本')
    expect(b.guard).toContain('0.341 → 0.299')
    expect(b.insight).toContain('5 项由错转对')
    expect(b.scope).toContain('对照方案')
    final.n=80
    expect(executiveBrief(study)?.headline).not.toContain('多判对')
    expect(executiveBrief(study)?.insight).not.toContain('由错转对')
  })

  it('distinguishes relative error reductions from score points and discloses a guard regression',()=>{
    const {study,trial,decision,results}=fixture()
    Object.assign(results,{metric:'mae',unit:'°C',higher:false})
    Object.assign(trial.result,{baseline:4,candidate:3.94,details:{guard_ok:true,peak_mae:[5,4.99]}})
    Object.assign(decision.audit!,{baseline:4,candidate:3.94,fold_gains:[.06,.05,.07]})
    results.trials.unshift({...trial,id:'D0',result:{...trial.result,candidate:3.5,details:{guard_ok:false}}})
    const b=executiveBrief(study)!
    expect(b.headline).toContain('1.5%')
    expect(b.guard).toContain('5 °C → 4.99 °C')
    expect(b.insight).toContain('D0')
    expect(b.insight).toContain('退化')
    expect(b.target).toBeUndefined()
  })

  it('calls out fold reversals and preserves the number of new errors',()=>{
    const {study,trial,decision}=fixture()
    decision.audit!.fold_gains=[5,2,-1]
    trial.result.details={corrected_pixels:429,spoiled_pixels:363,foreground_preserved:true}
    const b=executiveBrief(study)!
    expect(b.headline).toContain('1 折退步')
    expect(b.insight).toContain('363')
    expect(b.insight).toContain('429')
  })
  it('separates paired cross-fit improvements from the frozen target result',()=>{
    const {study,score}=fixture()
    score()
    const brief=executiveBrief(study)!
    expect(brief.folds).toEqual([1,2,3])
    expect(brief.target).toBe(1)
    expect(brief.decision).toBeUndefined() // no target decision, only an exploratory audit
  })

  it('rejects mismatched, invalid and incomplete fold audits without dropping the measured target',()=>{
    const {study,decision,trial,score}=fixture()
    score()
    const valid=decision.audit!
    for(const patch of [
      {scope:'target'},{n:29},{n_groups:14},{baseline:74},{candidate:78},{validity:'X' as const},
      {fold_gains:[1,2]},{fold_gains:[1,NaN,3]}
    ]){
      decision.audit={...valid,...patch}
      expect(executiveBrief(study)).toMatchObject({target:1,folds:[]})
    }
    decision.audit=valid
    decision.hypothesis='H2'
    expect(executiveBrief(study)?.folds).toEqual([])
    decision.hypothesis='H1'
    decision.validity='X'
    expect(executiveBrief(study)?.folds).toEqual([])
    decision.validity='V'
    trial.result.scope=valid.scope='in_sample'
    expect(executiveBrief(study)?.folds).toEqual([])
  })

  it('never attributes a target to the last trial when the selected ID is unknown',()=>{
    const {study,score,results}=fixture()
    score()
    results.selected='D404'
    const brief=executiveBrief(study)!
    expect(brief.focus).toBeUndefined()
    expect(brief.folds).toEqual([])
    expect(brief.target).toBe(1)
    delete results.final
    expect(executiveBrief(study)).toBeUndefined()
  })

  it('does not convert training gains to test gains, even when a candidate was frozen',()=>{
    const {study,results}=fixture()
    for(const id of [undefined,'D1']){
      results.selected=id
      const brief=executiveBrief(study)!
      expect(brief.target).toBeUndefined()
      expect(brief.folds).toEqual([1,2,3])
      expect(brief.decision?.id).toBe('J1')
    }
  })

  it('links an added control back only to the immediately preceding matching request',()=>{
    const {study,decision,trial,results}=fixture()
    const control:StudyTrial={...trial,id:'D2',role:'control'}
    results.trials.push(control)
    decision.choice='control'
    expect(executiveBrief(study)?.focus?.id).toBe('D1')
    control.hypothesis='H2'
    expect(executiveBrief(study)?.focus?.id).toBe('D2')
    control.hypothesis='H1'
    decision.choice='switch'
    expect(executiveBrief(study)?.focus?.id).toBe('D2')
    results.selected='D2'
    decision.choice='control'
    expect(executiveBrief(study)?.focus?.id).toBe('D2')
  })

  it('keeps a positive point estimate while reporting uncertainty in the selected language',()=>{
    const {study,score}=fixture()
    const final=score()
    for(const [language,zero] of [['zh',/零/],['en',/zero/i],['fr',/zéro/i]] as const){
      useSingleLanguage(language)
      for(const lower of [-.2,0]){
        final.interval=[lower,2]
        const brief=executiveBrief(study)!
        expect(brief.target).toBe(1)
        expect(brief.scope).toMatch(zero)
        expect(brief.headline).toContain('D1')
      }
    }
  })

  it('withholds the brief for retired, unfinished and unmeasured studies',()=>{
    const {study,results}=fixture()
    expect(executiveBrief({...study,retired:true})).toBeUndefined()
    for(const status of ['failed','paused','running','queued'] as const)
      expect(executiveBrief({...study,status})).toBeUndefined()
    results.trials=[]
    expect(executiveBrief(study)).toBeUndefined()
    expect(executiveBrief({...study,study_results:undefined})).toBeUndefined()
  })
})
