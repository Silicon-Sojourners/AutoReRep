import {t} from '../i18n'
import {toolMeta} from './actions'
import type {Study} from './model'

const stages=new Set(['ground','hypothesize','read_units','search_units','design_experiment',
  'experiment_design','observe_site','fit_comparison','comparison_review','redirect_inquiry','check_synthesis',
  'prerequisite','route_methods','measure_candidate','interpret_trial','hub_decision',
  'freeze_selection','evaluate_target','publish_review','verify_implementation'])

// The timeline contains only persisted events. The leading row is the study
// goal; it has no tool result, even if the requested goal starts with "Retry".
export function replayJournal(study:Pick<Study,'events'|'goal'|'created_at'|'model'>){
  const start={tool:'start',summary:study.goal,node:'',at:study.created_at,detail:'',role:study.model}
  const labels=new Map([
    ['start',t('研究目标','Research goal','Objectif')],
    ['publish_review',t('初次审阅','Initial review','Première analyse')],
    ['verify_implementation',t('执行复核与结论','Implementation review','Vérification du code')]
  ])
  return [start,...study.events].map((event,i)=>({
    ...event,i,
    name:labels.get(event.tool)??toolMeta(event.tool)[1],
    retry:i>0&&event.summary.startsWith('Retry'),
    key:i===0||stages.has(event.tool)
  }))
}
type Event=ReturnType<typeof replayJournal>[number]

export function milestones(journal:Event[]){
  const steps=journal.filter(row=>row.key&&!row.retry)
  return steps.filter((row,i)=>row.tool!=='search_units'||steps[i-1]?.tool!==row.tool)
}

export function replayPosition(events:Event[],position:number){
  const index=events.findIndex(row=>row.i>=position)
  return index<0?Math.max(events.length-1,0):index
}
