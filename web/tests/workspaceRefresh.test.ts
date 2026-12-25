import {beforeEach,afterEach,describe,expect,it,vi} from 'vitest'
import {effectScope,ref} from 'vue'
import {api,type Status,type Settings,type Run,type Summary} from '../src/api'
import {intake,setup} from '../src/intake/client'
import {projects,type Study} from '../src/projects/model'
import {useWorkspace} from '../src/projects/useWorkspace'

function pending<T>() {
  let resolve!:(value:T)=>void
  const promise=new Promise<T>(done=>{resolve=done})
  return {promise,resolve}
}

describe('workspace refresh',()=>{
  const row=(id:string,live=false)=>({id,title:id,status:live?'running':'completed',updated_at:'2026-01-01'} as Summary)
  beforeEach(()=>{
    vi.useFakeTimers()
    vi.spyOn(api,'status').mockResolvedValue({version:'1.0'} as Status)
    vi.spyOn(api,'settings').mockResolvedValue({} as Settings)
    vi.spyOn(api,'runs').mockResolvedValue([row('A'),row('B')])
    vi.spyOn(projects,'list').mockResolvedValue({runs:[],projects:[]})
  })
  afterEach(()=>{
    vi.useRealTimers()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })
  it('aborts superseded reads and never lets late data replace the selected run',async()=>{
    const scope=effectScope(),id=ref('A')
    const w=scope.run(()=>useWorkspace(id,vi.fn()))!
    const late=pending<Run>()
    const detail=vi.spyOn(api,'run').mockReturnValueOnce(late.promise).mockResolvedValue(row('B') as Run)
    const first=w.refresh()
    await vi.advanceTimersByTimeAsync(0)
    const signal=detail.mock.calls[0][1]
    expect(signal?.aborted).toBe(false)
    id.value='B'
    await w.refresh()
    expect(signal?.aborted).toBe(true)
    late.resolve(row('A') as Run)
    await first
    expect(w.run.value?.id).toBe('B')
    expect(vi.getTimerCount()).toBe(1)
    scope.stop()
    expect(vi.getTimerCount()).toBe(0)
  })
  it('does not re-arm polling after teardown during a detail read',async()=>{
    const scope=effectScope(),w=scope.run(()=>useWorkspace(ref('A'),vi.fn()))!
    const late=pending<Run>()
    vi.spyOn(api,'run').mockReturnValueOnce(late.promise)
    const first=w.refresh()
    await vi.advanceTimersByTimeAsync(0)
    scope.stop()
    late.resolve(row('A') as Run)
    await first
    await w.refresh()
    expect(w.run.value).toBeUndefined()
    expect(vi.getTimerCount()).toBe(0)
  })
  it('prefers the current ID over the archive, then reads the legacy route for an archive-only record',async()=>{
    const scope=effectScope(),id=ref('A'),missing=vi.fn()
    const w=scope.run(()=>useWorkspace(id,missing))!
    const archived=(key:string)=>({...row(key),project:{title:key},goal:'g'} as unknown as Study)
    vi.mocked(api.runs).mockResolvedValue([{...row('A',true),lab_kind:'autonomous'}])
    vi.mocked(projects.list).mockResolvedValue({runs:[archived('A'),archived('B')],projects:[]})
    const modern=vi.spyOn(projects,'integrated').mockResolvedValue(archived('A'))
    const old=vi.spyOn(projects,'study').mockResolvedValue(archived('B'))
    await w.refresh()
    expect(modern).toHaveBeenCalledTimes(1)
    expect(w.items.value).toHaveLength(2)
    await vi.advanceTimersByTimeAsync(1300)
    expect(modern).toHaveBeenCalledTimes(2)
    id.value='B'
    await w.refresh()
    expect(old).toHaveBeenCalledTimes(1)
    expect(w.study.value?.id).toBe('B')
    id.value='missing'
    await w.refresh()
    expect(missing).toHaveBeenCalledTimes(1)
    scope.stop()
  })
  it('retains an unchanged completed journal while other studies poll, then reloads after changes',async()=>{
    const scope=effectScope(),id=ref('A')
    const w=scope.run(()=>useWorkspace(id,vi.fn()))!
    const settled={...row('A'),lab_kind:'autonomous'}
    const apiRows=vi.mocked(api.runs).mockResolvedValue([settled,row('B',true)])
    const detail=vi.spyOn(projects,'integrated').mockImplementation(async()=>({...settled} as unknown as Study))
    await w.refresh()
    const snapshot=w.study.value
    await vi.advanceTimersByTimeAsync(2600)
    expect(apiRows).toHaveBeenCalledTimes(3)
    expect(detail).toHaveBeenCalledTimes(1)
    expect(w.study.value).toBe(snapshot)
    await w.refresh(true)
    expect(detail).toHaveBeenCalledTimes(2)
    apiRows.mockResolvedValue([{...settled,updated_at:'2026-01-02'},row('B',true)])
    await vi.advanceTimersByTimeAsync(1300)
    expect(detail).toHaveBeenCalledTimes(3)
    id.value=''
    await w.refresh()
    expect(w.study.value).toBeUndefined()
    scope.stop()
  })
  it('drops withdrawn content immediately, even if its replacement cannot be read',async()=>{
    const scope=effectScope()
    const w=scope.run(()=>useWorkspace(ref('A'),vi.fn()))!
    const a=row('A')
    vi.mocked(api.runs).mockResolvedValue([a])
    vi.spyOn(api,'run').mockResolvedValueOnce(a as Run).mockRejectedValueOnce(new Error('unavailable'))
    await w.refresh()
    expect(w.run.value?.id).toBe('A')
    vi.mocked(api.runs).mockResolvedValue([{...a,retired:true}])
    await w.refresh()
    expect(w.run.value).toBeUndefined()
    expect(w.issue.value).toBe('unavailable')
    scope.stop()
  })
  it('recovers config after an error and restores idle polling',async()=>{
    const scope=effectScope(),w=scope.run(()=>useWorkspace(ref(''),vi.fn()))!
    vi.mocked(api.runs).mockRejectedValueOnce(new Error('Disconnected'))
    await w.refresh()
    expect(w.issue.value).toBe('Disconnected')
    await vi.advanceTimersByTimeAsync(5000)
    expect(api.status).toHaveBeenCalledTimes(2)
    expect(w.issue.value).toBe('')
    await vi.advanceTimersByTimeAsync(20000)
    expect(api.runs).toHaveBeenCalledTimes(3)
    expect(api.status).toHaveBeenCalledTimes(2)
    scope.stop()
  })
  it('shares validation handling without overriding multipart boundaries or chat locale',async()=>{
    const fetch=vi.fn().mockResolvedValueOnce(new Response('{}'))
      .mockResolvedValueOnce(new Response(JSON.stringify({detail:[{msg:'Project unavailable'}]}),{status:422}))
    vi.stubGlobal('fetch',fetch)
    await intake.create(setup())
    const [url,request]=fetch.mock.calls[0]
    expect(url).toBe('/api/intake')
    expect(request.method).toBe('POST')
    expect(request.body).toBeInstanceOf(FormData)
    expect(request.headers).not.toHaveProperty('Content-Type')
    await expect(intake.discuss('id/A','Explain')).rejects.toThrow('Project unavailable')
    expect(fetch.mock.calls[1][0]).toBe('/api/intake/id%2FA/chat')
    expect(JSON.parse(fetch.mock.calls[1][1].body)).toEqual({message:'Explain',locale:'zh'})
  })
})
