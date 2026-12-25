import {createSSRApp} from 'vue'
import {renderToString} from 'vue/server-renderer'
import {describe,expect,it} from 'vitest'
import BriefPlot from '../src/projects/BriefPlot.vue'

const plot=(folds:number[],target?:number,unit='%')=>
  renderToString(createSSRApp(BriefPlot,{folds,target,unit}))

describe('Research brief paired gains',()=>{
  it('shares a zero and scale across negative and positive folds and the target',async()=>{
    const html=await plot([-1,2],3)
    expect(html).toContain('--zero:25%')
    expect(html).toContain('left:0%;width:25%')
    expect(html).toContain('left:25%;width:50%')
    expect(html).toContain('left:25%;width:75%')
    expect(html).toContain('>-1</b>')
    expect(html).toContain('>+2</b>')
    expect(html).toContain('测试集')
    expect(html).toContain('个百分点')
  })
  it('does not stretch tiny gains or invent a test result',async()=>{
    const html=await plot([1,0.0001],undefined,'mm')
    expect(html).toContain('--zero:0%')
    expect(html).toContain('width:0.01%')
    expect(html).toContain('>+0.0001</b>')
    expect(html).toContain('mm')
    expect(html).not.toContain('测试集')
  })
  it('keeps zero measurements and shows no false bar for missing observations',async()=>{
    const html=await plot([NaN,0],0)
    expect(html).toContain('第 2 折')
    expect(html).not.toContain('第 1 折')
    expect(html).toContain('测试集')
    expect(html.match(/width:0%/g)).toHaveLength(2)
    expect(html).not.toContain('NaN')
    expect(await plot([],3)).not.toContain('<figure')
    expect(await plot([NaN],3)).not.toContain('<figure')
  })
})
