import {t} from '../i18n'
import type { Audit, Experiment, Hypothesis, Route, Run } from '../api'
import { datasets, dirStates, judgment, methodLabel, pct, strategies } from '../format'

type H = Hypothesis & { parent?: string | null, origin?: string, site?: string, rank?: number }
type D = Run['directions'][number]
type Kind = 'task' | 'pilot' | 'hypothesis' | 'route' | 'experiment' | 'audit' | 'revision' | 'hub' | 'direction' | 'trial' | 'review' | 'result'
export type Tone = 'blue' | 'green' | 'amber' | 'red' | 'gray' | 'violet'
export interface GraphNode {
  id: string; kind: Kind; title: string; label: string; caption: string; tone: Tone
  x: number; y: number; width: number; height: number
  h?: H; exp?: Experiment; route?: Route; direction?: D; unitCount?: number
}
export interface GraphEdge {from:string; to:string; path:string; tone:Tone}
export const colors:Record<Tone,string> = {blue:'#6389df',green:'#21a78c',gray:'#8ca5cd',amber:'#5f7ab4',red:'#7063a7',violet:'#9180d4'}
export const roles = {get specialist(){return t('主方法','Candidate','Candidat')},get baseline(){return t('基线','Baseline','Référence')},get confirmation(){return t('复核','Check','Contrôle')}}
const aliases:Record<string,string>={
  get 'M-F03-006'(){return t('主成分分析','PCA','ACP')}, get 'M-F11-001'(){return t('类条件均值','Class means','Moyennes')}, get 'M-F10-002'(){return t('离散互信息','Discrete MI','Information mutuelle')},
  get 'M-F03-009'(){return t('线性 CKA','Linear CKA','CKA linéaire')}, get 'M-F02-002'(){return t('读出范数','Readout norm','Norme de lecture')}
}
export function methodName(route:Route, id:string|null){
  return id ? aliases[id] || route.candidates.find(c=>c.id===id)?.title || id : t('未匹配','Unmatched','Sans lien')
}
export function verdict(a:Audit){
  return [a.validity, a.direction==null ? '' : a.direction===1?'+1':String(a.direction), a.level].filter(Boolean).join(' / ')
}
function tone(a: Audit):Tone {
  if(a.validity==='X')return 'red'
  if(a.validity==='U'||a.direction==null||a.direction===0)return 'amber'
  return a.direction===1?'green':'red'
}
function accuracy(e: Experiment,compact=false) {
  if(e.audit?.validity==='X')return ''
  const value=e.audit?.metrics.find(m=>m.name==='主方法准确率')?.value
  return value==null?'':(compact?'':t('准确率 ','Accuracy ','Exactitude '))+value.toFixed(2)+'%'
}
function supported(a:Audit|null|undefined,level:'F'|'A'){
  return a?.validity==='V' && a.direction===1 && a.level===level &&
    a.checks.length>0 && a.checks.every(c=>c.passed)
}

export const rowSpacing=180

// The x lanes stay fixed as new rounds arrive. A direction always uses its own
// source evidence, which may differ from the last diagnostic in the journal.
export function buildGraph(run:Run, window?: {top:number;bottom:number}) {
  const nodes:GraphNode[]=[], edges:GraphEdge[]=[]
  const add = (kind:Kind, id:string, box:number[], label:string,title:string,caption:string,
               color:Tone='gray', extra:Partial<GraphNode>={})=>{
    const [x,y,width,height]=box
    const node={kind,id,x,y,width,height,label,title,caption,tone:color,...extra}
    nodes.push(node)
    return node
  }
  const right=(n:GraphNode)=>n.x+n.width, bottom=(n:GraphNode)=>n.y+n.height
  const mid=(n:GraphNode)=>n.y+n.height/2, center=(n:GraphNode)=>n.x+n.width/2
  function link(a:GraphNode,b:GraphNode,color:Tone='gray',path?:string){
    edges.push({from:a.id,to:b.id,tone:color,
      path:path??`M${right(a)} ${mid(a)} H${b.x-6}`})
  }
  // Two rounded corners share a tangent. Short branches use smaller elbows,
  // preserving the arrow's final horizontal segment at every scroll position.
  function elbow(a:GraphNode,b:GraphNode,rail:number,y=mid(b)) {
    const x0=right(a),y0=mid(a),x1=b.x-6
    const d=Math.sign(y-y0),r=Math.min(11,Math.abs(y-y0)/2,rail-x0,x1-rail-9)
    if(!d)return `M${x0} ${y0} H${x1}`
    return `M${x0} ${y0} H${rail-r} Q${rail} ${y0} ${rail} ${y0+d*r} V${y-d*r} Q${rail} ${y} ${rail+r} ${y} H${x1}`
  }
  const width=1152,count=run.hypotheses.length
  const row=(i:number)=>94+i*rowSpacing
  const lastRow=row(Math.max(0,count-1))
  const band=lastRow+103
  // Keep the shared task and decision visible beside the evidence currently
  // being read. The diagnostic rows and the holdout stay in their own lanes.
  const middle=window&&count>2
    ? Math.min(lastRow,Math.max(row(0),(Math.max(0,window.top)+Math.min(band,window.bottom))/2))
    : (row(0)+lastRow)/2
  const card=run.card
  const pilot=run.experiments.find(e=>e.kind==='prerequisite')
  const root=add('task','task',[0,middle-(pilot?88:51),158,102],t('研究问题','Question','Question'),datasets[run.dataset],
    card?Number(card.n_samples).toLocaleString()+t(' 例 · ',' items · ',' cas · ')+card.n_classes+t(' 类',' classes',' classes'):t('等待初始化','Pending setup','En attente'),'blue')
  if(pilot){
    const p=add('pilot',pilot.id,[0,bottom(root)+23,158,51],pilot.id,t('先导检查','Pilot','Pilote'),
      pilot.result?t('有效秩','Rank','Rang')+' '+(pilot.result.effective_rank??'—'):t('等待结果','Pending','En attente'),'blue',{exp:pilot})
    link(root,p,'blue',`M${center(root)} ${bottom(root)} V${p.y-6}`)
  }
  if(!count) return {nodes,edges,width,height:188,band:0}

  const origins=new Map<string,GraphNode>(), tips:GraphNode[]=[]
  const compare=(run as Run & {compare_both?: boolean}).compare_both
  const hypotheses:H[]=run.hypotheses
  hypotheses.forEach((h,i)=>{
    const y=row(i)
    const route=run.routes.find(r=>r.hypothesis_id===h.id)
    const exp=run.experiments.find(e=>e.hypothesis_id===h.id&&e.kind==='hypothesis')
    const audit=exp?.audit
    const rank=exp?.protocol.rank??h.rank, width=exp?.protocol.width??card?.n_features
    const retained=rank&&width?t('保留','Kept','Axes')+' '+rank+'/'+width+t(' 维','',''):t('保留','Kept','Axes')+' '+pct(h.fraction)
    const target=add('hypothesis',h.id,[202,y-48,149,96],h.id+t(' · 研究假设',' · Hypothesis',' · Hypothèse'),
      strategies[h.strategy],retained,'blue',{h})
    const parent=h.parent && origins.get(h.parent)
    if(parent && i>0 && h.parent===hypotheses[i-1].id){
      const via=compare&&i===1?t('同维比较','Matched width','Même largeur'):parent.kind!=='audit'?t('调整方案','Adjust','Adapter'):parent.h?.status==='supported'?t('继续探究','Continue','Continuer'):t('修订假设','Revise','Réviser')
      const offset=(mid(parent)+y)/2
      const color='violet'
      const from=center(parent), to=center(target)
      const badge=add('revision','revision-'+h.id,[(to+from)/2-71,offset-15,142,30],
        parent.id, via, h.reason, color, {h})
      if(from-to>180){
        link(parent,badge,color,`M${from} ${bottom(parent)} V${offset-8} q0 8 -8 8 H${right(badge)+6}`)
        link(badge,target,color,`M${badge.x} ${offset} H${to+8} q-8 0 -8 8 V${target.y-6}`)
      }else{
        badge.x=to-71
        link(parent,badge,color,`M${from} ${bottom(parent)} V${badge.y-6}`)
        link(badge,target,color,`M${to} ${bottom(badge)} V${target.y-6}`)
      }
    }
    // A shared task input fans out to every hypothesis. A feedback edge
    // separately identifies the exact audit that informed the next test.
    link(root,target,'blue',elbow(root,target,177))
    let last=target
    if(route){
      const unitCount=new Set([...route.units.map(u=>u.id),...(h.transfers||[]).map(t=>t.unit_id)]).size
      const method=add('route','route-'+h.id,[386,y-61,180,122],t('方法路由','Method routing','Sélection'),
        route.complete?t('方法组合','Methods','Méthodes'):t('角色未配齐','Missing roles','Rôles manquants'),unitCount+t(' 个研究单元',' research units',' unités'),route.complete?'blue':'amber',{route,h,unitCount})
      link(last,method)
      last=method
    }
    if(exp){
      const trial=add('experiment','trial-'+exp.id,[601,y-48,140,96],accuracy(exp)?t('诊断准确率','Accuracy','Exactitude'):t('配对实验','Paired test','Test apparié'),
        accuracy(exp,true)||(audit?.validity==='X'?t('记录无效','Invalid','Non valide'):exp.result?t('等待复算','Pending','En attente'):t('协议已登记','Registered','Inscrit')),t('诊断集','Diagnostic','Diagnostic')+' · n = '+(exp.protocol.sample_size??'—'),'blue',{exp,h})
      link(last,trial)
      last=trial
      if(audit){
        const finding=add('audit',exp.id,[776,y-48,150,96],exp.id+t(' · 独立审计',' · Audit',' · Audit'),
          judgment(audit),verdict(audit),tone(audit),{exp,h})
        link(last,finding,tone(audit))
        last=finding
      }
    }
    origins.set(h.id,last)
    if(last.kind==='audit'||h.status==='abstained') tips.push(last)
  })
  const d=run.directions[0]
  const done=run.status==='completed'
  const hub=add('hub','hub',[980,middle-74,172,148],t('证据决策','Decision','Décision'),
    d?t('选中','Selected','Retenu')+' '+d.source:done?(run.goal==='diagnosis'?t('仅作诊断','Diagnostic only','Diagnostic seul'):t('未选定方向','No direction','Aucune piste')):run.status==='paused'?t('已暂停','Paused','En pause'):run.status==='failed'?t('运行中断','Interrupted','Interrompu'):t('评估中','Assessing','Évaluation'),
    d?d.hypothesis_id+t(' 进入验证',' to holdout',' en réserve'):tips.filter(n=>n.kind==='audit').length+t(' 项诊断证据',' diagnostics',' diagnostics'),
    d?'green':'gray',{direction:d})
  for(const t of tips) {
    if(t.kind==='audit'){
      const dy=middle+Math.sign(mid(t)-middle)*(count<=2?36:0)
      link(t,hub,t.tone,elbow(t,hub,950,dy))
    }
  }
  const trials=run.experiments.filter(e=>e.kind==='intervention')
  if(d){
    const trial=trials.find(e=>e.id===(d.evidence||d.protocol)&&e.hypothesis_id===d.hypothesis_id)
    const h=hypotheses.find(x=>x.id===d.hypothesis_id)
    const source=run.experiments.find(e=>e.kind==='hypothesis'&&e.id===d.source&&e.hypothesis_id===d.hypothesis_id)
    const y=band+41
    const dir=add('direction',d.id,[0,y,232,94],d.id+t(' · 干预方向',' · Intervention',' · Intervention'),
      source&&methodLabel(run,source)||t('留出干预','Holdout intervention','Test indépendant'),t('依据','From','Source')+' '+d.source+' · '+d.hypothesis_id,'blue',{h,direction:d})
    link(hub,dir,'blue',`M${center(hub)} ${bottom(hub)} V${band-6} q0 12 -12 12 H${center(dir)+12} q-12 0 -12 12 V${y-6}`)
    if(trial){
      const test=add('trial','trial-'+trial.id,[291,y,221,94],t('独立留出实验','Independent holdout','Réserve indépendante'),
        'n = '+(trial.protocol.sample_size??'—'),accuracy(trial)||(trial.audit?.validity==='X'?t('记录无效','Invalid','Non valide'):t('等待复算','Pending','En attente')),'blue',{exp:trial,h,direction:d})
      link(dir,test)
      const review=trial.audit
      if(review){
        const reviewed=add('review',trial.id,[571,y,224,94],trial.id+t(' · 再审计',' · Holdout audit',' · Audit final'),
          judgment(review),verdict(review),tone(review),{exp:trial,h,direction:d})
        link(test,reviewed,tone(review))
        const qualified=h && d.status==='validated' && run.validated.includes(d.id)
          && d.evidence===trial.id && d.protocol===trial.id
          && source?.audit?.eligible && supported(source.audit,'F') && supported(review,'A')
        const result=add('result','result-'+d.id,[854,y,298,94],t('研究结果','Findings','Résultats'),
          qualified?t('干预验证通过','Intervention validated','Intervention validée'):d.status==='validated'?t('关联记录待核对','Check linked records','Liens à vérifier'):dirStates[d.status],
          qualified?d.id+' ∈ I · '+t('已验证方向','Validated','Validé'):d.id+t(' 尚未纳入 I',' outside I',' hors de I'),
          qualified?'green':review.direction===-1?'red':'amber',{h,exp:trial,direction:d})
        link(reviewed,result,result.tone)
      }
    }
  }
  return {nodes,edges,width,height:band+(d?150:0),band}
}

// Use exactly the independent diagnostic comparisons. Never recalculate an
// audit from chart positions, or introduce the holdout as a candidate row.
export function comparisons(run:Run){
 const rows=run.hypotheses.map(h=>{
  const route=run.routes.find(v=>v.hypothesis_id===h.id)
  const e=run.experiments.find(v=>v.hypothesis_id===h.id&&v.kind==='hypothesis')
  const a=e?.audit, method=e?.protocol.methods?.specialist||route?.specialist
  const candidate=a?.comparisons?.find(m=>m.name==='主方法较基线'&&m.unit==='nat')
  const valid=a&&a.validity!=='X'
  const interval=valid&&candidate&&candidate.low<=candidate.high&&
    [candidate.delta,candidate.low,candidate.high].every(Number.isFinite)?candidate:undefined
  const accuracy=valid?a.metrics.find(m=>m.name==='主方法准确率')?.value:undefined
  return {
   id:h.id,experiment:e?.id,name:method&&route?methodName(route,method):strategies[h.strategy],
   rank:e?.protocol.rank&&e?.protocol.width?e.protocol.rank+' / '+e.protocol.width:pct(h.fraction),
   accuracy:Number.isFinite(accuracy)?accuracy:undefined,interval,
   tone:a?tone(a):'gray' as Tone,verdict:!e&&h.status==='abstained'?t('暂不判断','Unresolved','Indéterminé'):judgment(a),
   selected:!!e&&run.directions.some(d=>d.source===e.id&&d.hypothesis_id===h.id),
  }
 })
 const largest=rows.reduce((max,{interval:m})=>m?Math.max(max,Math.abs(m.low),Math.abs(m.high),Math.abs(m.delta)):max,0)
 const step=largest?10**(Math.floor(Math.log10(largest))-1):1
 const radius=largest?Math.ceil(largest/step)*step:1
 return {rows,radius}
}
