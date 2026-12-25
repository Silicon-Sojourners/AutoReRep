import {afterEach,describe,expect,it} from 'vitest'
import {ui,defaults} from '../src/i18n'
import {milestones,replayJournal,replayPosition} from '../src/projects/playback'
import {toolMeta} from '../src/projects/actions'

const action=(tool:string,summary='OK')=>({tool,summary,node:'',detail:'',role:'Agent',at:'12:00'})
const study={goal:'Retry a failed idea',created_at:'11:00',model:'deepseek-flash',events:[
  action('ground','Retry · ground'),action('ground'),action('search_units'),action('read_file'),
  action('search_units'),action('read_units'),action('measure_candidate','Retry · measure_candidate'),
  action('measure_candidate'),action('evaluate_target'),action('publish_review'),action('verify_implementation')
]}
afterEach(()=>Object.assign(ui,defaults()))
describe('research journal playback',()=>{
  it('keeps each failed call available without promoting it to a scientific milestone',()=>{
    const rows=replayJournal(study),keys=milestones(rows)
    expect(rows.map(row=>row.i)).toEqual(Array.from({length:12},(_,i)=>i))
    expect(rows.filter(row=>row.retry).map(row=>row.i)).toEqual([1,7])
    expect(keys.map(row=>row.i)).toEqual([0,2,3,6,8,9,10,11])
    expect(keys[0].summary).toBe(study.goal)
    expect(study.events).toHaveLength(11)
  })
  it('maps the original event ID back to a stable position across modes',()=>{
    const rows=replayJournal(study),keys=milestones(rows)
    expect(keys[replayPosition(keys,1)].i).toBe(2)
    expect(keys[replayPosition(keys,8)].i).toBe(8)
    expect(replayPosition(rows,7)).toBe(7)
    expect(replayPosition(keys,50)).toBe(keys.length-1)
  })
  it('updates cached tool labels on primary and secondary language changes',()=>{
    expect(toolMeta('measure_candidate')[1]).toBe('运行候选实验')
    ui.primary='en'
    ui.secondary='fr'
    const event=replayJournal(study)[8]
    expect(event.name).toBe('Evaluate a candidate (Évaluer un candidat)')
    expect(toolMeta('measure_candidate')[1]).toBe(event.name)
  })
})
