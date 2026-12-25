import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {describe,expect,it} from 'vitest'
import StudyProposal from '../src/projects/StudyProposal.vue'
import ResearchProcess from '../src/projects/ResearchProcess.vue'
import type {StudyResults,StudyTrial} from '../src/projects/studyResults'

const render=(component:Parameters<typeof createSSRApp>[0],props:Record<string,unknown>)=>
 renderToString(createSSRApp(component,props))

describe('Research notation',()=>{
 it('typesets unmarked candidate equations and retains an exact, collapsed source',async()=>{
  const trial:StudyTrial={
   id:'D1',hypothesis:'H1',title:'Blend ($w_h$)',units:[],code:'',forecast:'',
   formula:'P_h = w_h*F_h + (1-w_h)*A7 + b_h',
   result:{baseline:3,candidate:2,interval:null,wins:3,losses:1}
  }
  const results:StudyResults={metric:'mae',unit:'',higher:false,train_count:5,test_count:2,sample_count:0,model:'Model',trials:[trial]}
  const html=await render(StudyProposal,{trial,results})
  const panel=html.split('class="formula"')[1]
  expect(panel.split('<details')[0]).toContain('class="katex"')
  expect(panel.match(/<code\b[^>]*>([^<]*)<\/code>/)?.[1]).toBe(trial.formula)
  expect(panel).not.toMatch(/<details[^>]*\sopen/)
  expect(html.split('</h3>')[0]).toContain('class="katex"')
 })

 it('renders the competing claim, prediction, and falsifier as math, preserving literal code',async()=>{
  const study={route:[],hypotheses:[{id:'H1',claim:'Dose $s^2$',status:'active',
    prediction:'$p^2 > 0$',falsifier:'$x < 0$; keep `x_i` unchanged.'}]}
  const html=await render(ResearchProcess,{study})
  expect(html.split('</nav>')[0]).toContain('class="katex"')
  const criteria=html.split('class="criteria"')[1].split('</dl>')[0]
  expect(criteria.match(/class="katex"/g)).toHaveLength(2)
  expect(criteria).toContain('<code>x_i</code>')
 })
})
