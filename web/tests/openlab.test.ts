import { afterEach,describe,it,expect,vi } from 'vitest'
import { api,type Knowledge,type Summary } from '../src/api'
import {intake,setup,execution,materialsReady,materialRequest,autonomousRequest,type Draft} from '../src/intake/client'
import {validLimits} from '../src/projects/model'
import { chooseTrial,decimal,grade,intervalScale,pairedLosses,signed,transferable,verdict,tone,
 type LabAudit,type LabConfig,type Notebook,type Trial } from '../src/lab/model'
import { independentFile,pythonLines } from '../src/lab/python'
import {defaults,ui} from '../src/i18n'

const dataset={title:'demo',description:'demo',task:'classification'}
const available:LabConfig={available:true,connected:true,detail:'',units:752,datasets:{wine:dataset,npz:dataset}}
const draft:Draft={id:'one',dataset:'wine',task:'classification',summary:'',messages:[],materials:[],run_id:null,
 directions:[{id:'d',kind:'intervene',objective:'test',title:'Test',scope:'holdout',success:'measure'}]}
afterEach(()=>{vi.unstubAllGlobals();Object.assign(ui,defaults())})

describe('Code studies',()=>{
 it('starts from materials and an objective without a preset operator or seed',()=>{
  expect(setup()).toEqual({dataset:'npz',files:{}})
  const p=execution()
  expect(()=>autonomousRequest(draft,'missing',p)).toThrow()
  const body=autonomousRequest(draft,'d',p)
  expect(body).toMatchObject({autonomous_lab:true,direction:'d',title:'Test'})
  for(const k of ['strategy','seed','unit_id','goal','method'])expect(body).not.toHaveProperty(k)
 })
 it('never reuses legacy artifacts, stale uploads or intervention settings for geometry',()=>{
  const old={unit_id:'U14',dataset:'digits_geometry',seed:0,rounds:2,max_minutes:3,upload:'old',
   strategy:'subspace',fraction:.2,initialization:'init'} as unknown as Summary
  const input=setup(old)
  expect(input).toEqual({dataset:'digits_geometry',seed:0,files:{}})
  expect(execution(old)).toMatchObject({rounds:2,max_minutes:3})
  expect(Array.from(materialRequest(input).keys())).toEqual(['dataset','seed','autonomous_lab'])
 })
 it('checks catalog membership, NPZ uploads and full-source manifest pairing',()=>{
  const file={} as File
  expect(materialsReady({dataset:'wine',files:{}},available,true)).toBe(true)
  expect(materialsReady(setup(),undefined,true)).toBe(false)
  expect(materialsReady({dataset:'digits',files:{}},available,true)).toBe(false)
  expect(materialsReady(setup(),available,true)).toBe(false)
  expect(materialsReady({...setup(),files:{data:file}},available,true)).toBe(true)
  const input={...setup(),files:{data:file,population:file}}
  expect(materialsReady(input,available,true)).toBe(false)
  expect(materialsReady(input,available,false)).toBe(true)
  expect(materialsReady({...input,files:{...input.files,manifest:file}},available,true)).toBe(true)
 })
 it('validates supported seed and resource ranges at the active intake boundary',()=>{
  for(const seed of [-1,1.2,4294967293])expect(materialsReady({dataset:'wine',seed,files:{}},available,true)).toBe(false)
  expect(materialsReady({dataset:'wine',seed:4294967292,files:{}},available,true)).toBe(true)
  const limits={minutes:1440,rounds:32,cpus:4,memory_mb:4096,gpu:true}
  const cap={available:true,cpus:4,memory_mb:4096,gpus:[{name:'GPU',memory_mb:8192}],torch:true,detail:''}
  expect(validLimits(limits,cap)).toBe(true)
  for(const extra of [{rounds:0},{rounds:2.5},{rounds:33},{minutes:0},{minutes:1441},{cpus:5},{memory_mb:4097}])
   expect(validLimits({...limits,...extra},cap)).toBe(false)
  expect(validLimits(limits,{...cap,gpus:[]})).toBe(false)
 })
 it('only pins units with documented positive method relations',()=>{
  const edge=(type:string,kind='method',evidence='excerpt')=>({kind:'unit',relations:[{type,kind,evidence}]}) as Knowledge
  for(const key of ['defines','applies','diagnoses'])expect(transferable(edge(key))).toBe(true)
  expect(transferable(edge('diagnoses','method','  '))).toBe(false)
  expect(transferable(edge('applies','paper'))).toBe(false)
  expect(transferable(edge('contrasts'))).toBe(false)
  expect(transferable({...edge('applies'),kind:'method'})).toBe(false)
 })
 it('checks readiness and launches the selected intake direction',async()=>{
  const fetch=vi.fn(async()=>new Response(JSON.stringify(available)))
  vi.stubGlobal('fetch',fetch)
  expect((await api.openlab()).units).toBe(752)
  expect(fetch).toHaveBeenCalledWith('/api/openlab',expect.objectContaining({method:'GET'}))
  const p=execution()
  await intake.autonomous(draft,'d',p)
  expect(fetch).toHaveBeenCalledWith('/api/intake/one/launch',expect.objectContaining({method:'POST',body:JSON.stringify(autonomousRequest(draft,'d',p))}))
 })
})

describe('Experiment notebook',()=>{
 const trial=(id:string)=>({id}) as Trial
 const lab={trials:[trial('E1'),trial('E2')],target:null,selected:'E1'} as Notebook
 it('tracks the active round, preserves explicit selection and opens the final evidence when finished',()=>{
  expect(chooseTrial({status:'running'})).toBeUndefined()
  expect(chooseTrial({status:'running',lab})?.id).toBe('E2')
  expect(chooseTrial({status:'completed',lab})?.id).toBe('E1')
  const done={status:'completed' as const,lab:{...lab,target:trial('T1')}}
  expect(chooseTrial(done)?.id).toBe('T1')
  expect(chooseTrial(done,'E2')?.id).toBe('E2')
  expect(chooseTrial(done,'missing')?.id).toBe('T1')
 })
 it('separates descriptive, unresolved and invalid outcomes from a favorable intervention',()=>{
  const a:LabAudit={validity:'V',level:'A',direction:1,summary:'',eligible:false,checks:[]}
  expect(tone(a)).toBe('positive')
  expect(tone({...a,level:'D'})).toBe('description')
  expect(tone({...a,validity:'U'})).toBe('uncertain')
  expect(tone({...a,validity:'X'})).toBe('negative')
  expect(verdict({...a,level:'D'})).toBe('结构支持')
  expect(grade(a)).toBe('A · 独立留出验证')
  expect(grade({...a,validity:'U'})).toBe('U · 证据未决')
  Object.assign(ui,{primary:'en',secondary:'fr'})
  expect(verdict({...a,validity:'U'})).toBe('Unresolved (Indéterminé)')
 })
 it('centres effects at zero and does not silently round tiny differences to zero',()=>{
  const place=intervalScale([{against:'control',delta:1,low:-.25,high:2}])
  expect([place(-2),place(0),place(2)]).toEqual(['4%','50%','96%'])
  expect(intervalScale([])(0)).toBe('50%')
  expect(signed(2e-8)).toBe('+2.000e-8')
  expect(signed(0)).toBe('0')
  expect(decimal(NaN)).toBe('—')
 })
 it('preserves paired identity when sorting by loss, including ties and different comparators',()=>{
  const raw={task:'classification',metric:'log_loss',arms:{candidate:[2,1,3],baseline:[3,1,1],control:[5,2,3],reference:[2,1,3]}}
  const paired=pairedLosses(raw,'baseline',true)!
  expect(paired).toMatchObject({better:1,worse:1,equal:1,max:2})
  expect(paired.points.map(p=>[p.index,p.delta])).toEqual([[2,-2],[1,0],[0,1]])
  expect(pairedLosses(raw,'control',false)?.points.map(p=>p.delta)).toEqual([3,1,0])
  expect(pairedLosses(raw,'reference',true)).toMatchObject({equal:3,max:0})
  raw.arms.baseline.pop()
  expect(pairedLosses(raw,'baseline',false)).toBeUndefined()
 })
 it('reads only the requested trial, not the active or latest one',async()=>{
  const fetch=vi.fn(async()=>new Response('{}'))
  vi.stubGlobal('fetch',fetch)
  await api.observations('study','T1')
  expect(fetch).toHaveBeenCalledWith('/api/runs/study/observations/T1',expect.objectContaining({method:'GET'}))
 })
 it('tokenizes arbitrary generated Python losslessly, including strings, comments and HTML-like text',()=>{
  const source='def experiment(data, seed):\n    # <img>\n    return "a # b" + str(3e-4)\n'
  const lines=pythonLines(source)
  expect(lines.map(line=>line.map(piece=>piece.text).join('')).join('\n')).toBe(source)
  expect(lines.flat().filter(piece=>piece.kind==='comment').map(p=>p.text)).toEqual(['# <img>'])
 })
 it('offers only the exact independent source file of the selected experiment and revision',()=>{
  const files=['E1.v1.py','E1.v2.independent.py','E2.v3.independent.py','T1.v2.independent.py']
  expect(independentFile({id:'E1',files},2)).toBe('E1.v2.independent.py')
  expect(independentFile({id:'E1',files},1)).toBeUndefined()
  expect(independentFile({id:'E1',files},3)).toBeUndefined()
  expect(independentFile({id:'T1',files},2)).toBeUndefined()
 })
 it('reads the independent implementation as plain source, and never treats an error page as code',async()=>{
  const code='def experiment(data, seed):\n    return "<span>sample</span>"\n'
  const fetch=vi.fn().mockResolvedValueOnce(new Response(code))
   .mockResolvedValueOnce(new Response('missing',{status:404}))
   .mockResolvedValueOnce(new Response('<html>',{headers:{'content-type':'text/html'}}))
  vi.stubGlobal('fetch',fetch)
  await expect(api.source('study','E2.v3.independent.py')).resolves.toBe(code)
  expect(fetch).toHaveBeenCalledWith('/api/runs/study/files/E2.v3.independent.py',expect.anything())
  await expect(api.source('study','missing.py')).rejects.toThrow()
  await expect(api.source('study','missing.py')).rejects.toThrow()
 })
})
