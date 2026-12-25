import { computed, onScopeDispose, ref, shallowRef, type Ref } from 'vue'
import { api, errorText, type Run, type Settings, type Status, type Summary } from '../api'
import { isLive } from '../format'
import { mergeStudies } from './catalog'
import { projects, type Study, type StudySummary, type Source } from './model'

// Only the newest read owns the detail view and its next timer. Writes are
// initiated by the shell and never share this cancellation signal.
export function useWorkspace(requestedId:Readonly<Ref<string>>, onMissing:()=>void) {
  const status = shallowRef<Status>()
  const settings = shallowRef<Settings>()
  const runs = shallowRef<Summary[]>([])
  const legacy = shallowRef<StudySummary[]>([])
  const registered = shallowRef<Source[]>([])
  const run = shallowRef<Run>()
  const study = shallowRef<Study>()
  const items = computed(()=>mergeStudies(runs.value,legacy.value))
  const active = computed(()=>items.value.find(i=>i.id===requestedId.value))
  const initializing = ref(true)
  const issue = ref('')
  let current:AbortController|undefined
  let timer:ReturnType<typeof setTimeout>|undefined
  let disposed=false
  let configDue=true
  let detailKind:'study'|'legacy'|'run'|undefined

  function cancel() {
    clearTimeout(timer)
    current?.abort()
  }
  onScopeDispose(()=>{
    disposed=true
    cancel()
  })

  async function refresh(reloadConfig=false) {
    if(disposed)return
    cancel()
    current=new AbortController()
    const {signal}=current
    configDue ||= reloadConfig
    try {
      if(configDue) {
        const [info,config]=await Promise.all([api.status(signal),api.settings(signal)])
        if(signal.aborted)return
        status.value=info
        settings.value=config
        configDue=false
      }
      const [entries,catalog]=await Promise.all([api.runs(signal),projects.list(signal)])
      if(signal.aborted)return
      runs.value=entries
      legacy.value=catalog.runs
      registered.value=(catalog.projects??[]).filter(p=>p.registered===true)
      const target=active.value
      if(!target){
        run.value=undefined
        study.value=undefined
        detailKind=undefined
        if(requestedId.value)onMissing()
      }else{
        const kind=target.legacy?'legacy':target.autonomous?'study':'run'
        const previous=target.autonomous?study.value:run.value
        // Another project's live polling must not keep downloading a finished
        // journal or resetting the user's playback, code viewer and selection.
        const unchanged=!reloadConfig&&detailKind===kind&&previous?.id===target.id&&
          target.status==='completed'&&previous.status===target.status&&
          !!target.updated_at&&previous.updated_at===target.updated_at&&
          !!previous.retired===target.retired&&!!previous.archived===target.archived
        if(!unchanged){
          if(detailKind!==kind||previous?.id!==target.id||target.retired){
            study.value=undefined
            run.value=undefined
          }
          if(target.autonomous){
            const read=target.legacy?projects.study:projects.integrated
            const next=await read(target.id,signal)
            if(signal.aborted)return
            study.value=next
          }else{
            const next=await api.run(target.id,signal)
            if(signal.aborted)return
            run.value=next
          }
          detailKind=kind
        }
      }
      issue.value=''
    } catch(err) {
      if(!signal.aborted)issue.value=errorText(err)
    } finally {
      if(!signal.aborted) {
        initializing.value=false
        const pending=items.value.some(r=>isLive(r.status))
        timer=setTimeout(()=>refresh(!!issue.value),issue.value?5000:pending?1300:20000)
      }
    }
  }

  function updateStudy(value:Study) {
    if(value.id===requestedId.value)study.value=value
    void refresh()
  }
  function remember(result:Run) {
    if('project' in result)return
    run.value=result
    runs.value=[result,...runs.value.filter(r=>r.id!==result.id)]
  }
  return {status,settings,runs,run,study,items,active,registered,initializing,issue,refresh,updateStudy,remember}
}
