import {t} from '../i18n'
import type {Hypothesis,Study} from './model'
import type {StudyTrial} from './studyResults'

interface AuditReading {
  validity?:'V'|'U'|'X'
  reason?:string
  direction?:number|null
  prediction_match?:boolean|null
  scope?:string
  n?:number
  n_groups?:number
  baseline?:number
  candidate?:number
  gain?:number
  interval?:[number,number]|null
  stable?:boolean|null
  guard_ok?:boolean|null
  fold_gains?:number[]
  wins?:number
  losses?:number
}
export interface HubDecision {
  id:string
  evidence:string
  hypothesis:string
  trial:string
  parents:string[]
  validity:'V'|'U'|'X'
  direction:-1|0|1|null
  level:'D'|'F'|'A'|null
  action:string
  reason:string
  gate:boolean
  allowed:string[]
  choice?:string
  rationale?:string
  next_hypothesis?:string
  auxiliary?:boolean
  role?:StudyTrial['role']
  selected?:string
  audit?:AuditReading
  controls?:(AuditReading&{reference:string})[]
}
export interface DecisionHub {
  status:string
  reason?:string
  decisions:HubDecision[]
}

export function decisionText(action:string){
 const label:Record<string,string>={
   expand:t('扩展检验','Extend test','Étendre le test'),
   narrow:t('收窄范围','Narrow scope','Réduire la portée'),
   discriminate:t('区分假设','Separate hypotheses','Distinguer les hypothèses'),
   check:t('补充检查','Check stability','Vérifier la stabilité'),
   repair:t('修复协议','Repair protocol','Corriger le protocole'),
   validate:t('验证干预','Test intervention','Tester l’intervention'),
   close:t('收束研究','Close study','Clore l’étude'),
   continue:t('继续探索','Continue','Poursuivre'),
   revise:t('修订假设','Revise hypothesis','Réviser l’hypothèse'),
   switch:t('切换假设','Switch hypothesis','Changer d’hypothèse'),
   confirm:t('独立复核','Confirm','Confirmer'),
   control:t('补充对照','Add control','Ajouter un témoin'),
   freeze:t('锁定候选','Freeze candidate','Figer le candidat')
 }
 return Object.hasOwn(label,action)?label[action]:action
}

export function roleText(role:StudyTrial['role']){
 if(role==='control')return t('对照','Control','Témoin')
 if(role==='confirmation')return t('复核','Confirmation','Confirmation')
 if(role==='specialist')return t('主方法','Specialist','Méthode principale')
 if(role==='exploration')return t('探索','Exploration','Exploration')
 return ''
}

type Verdict=Pick<HubDecision,'validity'|'level'|'direction'|'auxiliary'|'role'>
export function verdictText(d:Verdict){
 if(d.validity==='X')return t('协议需修复','Protocol failure','Protocole invalide')
 if(d.validity==='U')return t('证据待补','Unresolved','À approfondir')
 if(d.validity!=='V'||d.direction==null)return t('未判定','Not assessed','Non évalué')
 if(d.direction===0)return t('尚无定向结论','Inconclusive','Non concluant')
 if(d.auxiliary){
   if(d.role==='control')return d.direction===1?t('对照方案改善','Control improved','Témoin amélioré'):t('对照方案退化','Control worsened','Témoin dégradé')
   if(d.role==='confirmation')return d.direction===1?t('复核方案改善','Check improved','Essai amélioré'):t('复核方案退化','Check worsened','Essai dégradé')
   return d.direction===1?t('辅助方案改善','Auxiliary gain','Gain auxiliaire'):t('辅助方案退化','Auxiliary loss','Perte auxiliaire')
 }
 if(d.direction===-1)return t('限定假设','Limits claim','Portée réduite')
 if(d.level==='D')return t('描述性支持','Descriptive support','Appui descriptif')
 if(d.level==='F')return t('功能性支持','Functional support','Appui fonctionnel')
 if(d.level==='A')return t('干预级支持','Intervention support','Appui à l’intervention')
 return t('支持','Support','Appui')
}

export function verdictCode(d:Verdict){
 if(d.validity!=='V')return d.validity
 return [d.validity,d.direction===1?'+1':d.direction,d.level].filter(x=>x!=null).join(' · ')
}

export function chosenStep(d:HubDecision){
 if(!d.choice)return t('建议','Proposed','Suggestion')+' · '+decisionText(d.action)
 if(d.choice==='freeze'&&d.selected)return decisionText('freeze')+' '+d.selected
 const next=d.next_hypothesis
 const step=decisionText(d.choice||d.action)
 return next&&next!==d.hypothesis?step+' → '+next:step
}

export function decisionFor(s:Study,id:string|undefined){
 if(!id||s.retired)return
 const rows=s.hub?.decisions
 return rows?.find(d=>d.id===id||d.evidence===id)??rows?.findLast(d=>d.trial===id)
}
export function revisionSource(s:Study,h:Hypothesis){
 return s.hub?.decisions.find(d=>d.choice==='revise'&&d.next_hypothesis===h.id&&h.parents?.includes(d.evidence))
}

export function closureSummary(s:Study){
 const r=s.study_results
 if(!r||r.final||s.retired||s.hub?.status!=='closed')return ''
 return r.selected?t('研究已收束。目标集未评分，现有测量仅来自训练侧。',
   'The study closed before target scoring. All measurements come from training data.',
   'Étude close avant le test. Les mesures proviennent de l’entraînement.'):
   t('研究已收束，未锁定候选，未开启目标集。现有测量仅来自训练侧，不能据此确认泛化收益。',
     'The study closed without freezing a candidate or opening the target. Training data alone cannot establish generalization.',
     'Étude close sans choix définitif ni test. Les seules mesures d’entraînement ne démontrent pas la généralisation.')
}

// An improved score on a test split cannot on its own substantiate a mechanism.
export function validationLabel(s:Study){
 const r=s.study_results
 if(!r||s.retired)return ''
 if(!r.final){
   if(s.status==='completed'||s.hub?.status==='closed')return t('已收束 · 未开启目标集','Closed · target unopened','Étude close · test non ouvert')
   return t('仅训练侧探索','Training exploration only','Exploration sur entraînement')
 }
 const selected=r.selected
 const target=s.evaluations?.find(e=>e.stage==='target')
 const evidence=s.evidence?.find(e=>e.kind==='intervention'&&e.id===target?.id&&e.direction_id===selected)
 if(selected&&s.hub?.status==='validated'&&s.validated?.includes(selected)&&
   evidence?.validity==='V'&&evidence.direction===1&&evidence.level==='A')
   return t('干预已验证 · A 级','Validated intervention · A','Intervention validée · A')
 return t('目标集已测 · 干预未确认','Target scored · intervention unconfirmed','Test mesuré · intervention non confirmée')
}
