import {computed} from 'vue'
import {t} from '../i18n'
import type {Action,Study} from './model'
import {
  AimOutlined,ApartmentOutlined,BookOutlined,BranchesOutlined,CodeOutlined,DeleteOutlined,
  EditOutlined,ExperimentOutlined,FileAddOutlined,FileSearchOutlined,FileTextOutlined,
  FolderOpenOutlined,HistoryOutlined,ReadOutlined,SafetyCertificateOutlined,
  SaveOutlined,TeamOutlined,ToolOutlined
} from '@ant-design/icons-vue'

const tools=computed(()=>{
  return {
    list_files:[FolderOpenOutlined,t('浏览目录','Browse files','Parcourir le dépôt')],
    read_file:[FileTextOutlined,t('阅读源码','Read file','Lire un fichier')],
    search_code:[FileSearchOutlined,t('搜索代码','Search code','Rechercher du code')],
    changes:[FileSearchOutlined,t('查看变更','View changes','Voir les modifications')],
    edit_file:[EditOutlined,t('修改文件','Edit file','Modifier un fichier')],
    write_file:[FileAddOutlined,t('写入文件','Write file','Écrire un fichier')],
    remove_file:[DeleteOutlined,t('删除文件','Delete file','Supprimer un fichier')],
    shell:[CodeOutlined,t('执行命令','Run command','Exécuter une commande')],
    search_units:[BookOutlined,t('检索研究单元','Find research units','Chercher des unités')],
    read_units:[ReadOutlined,t('研读知识','Read research units','Lire les unités')],
    plan:[ApartmentOutlined,t('更新研究路线','Update roadmap','Actualiser le plan')],
    ground:[ReadOutlined,t('核对研究基础','Ground the task','Établir les fondements')],
    observe_site:[ExperimentOutlined,t('追踪表征','Trace representations','Suivre les représentations')],
    experiment_design:[ApartmentOutlined,t('独立设计对照','Independent design','Conception indépendante')],
    compare_explanations:[ExperimentOutlined,t('登记竞争预测','Register rival predictions','Enregistrer les prédictions concurrentes')],
    fit_comparison:[ExperimentOutlined,t('拟合集对照','Fit comparison','Comparaison sur l’entraînement')],
    estimate_gain:[AimOutlined,t('预估干预收益','Estimate intervention gain','Estimer le gain')],
    operator_rivals:[BranchesOutlined,t('同特征算子对照','Compare operators','Comparer les opérateurs')],
    instrument_repair:[ToolOutlined,t('修正测量程序','Repair measurement','Corriger la mesure')],
    stress_test:[ExperimentOutlined,t('算子压力测试','Operator stress test','Test de résistance')],
    challenge_source:[CodeOutlined,t('检验算子前提','Test operator premise','Tester la prémisse')],
    comparison_review:[FileSearchOutlined,t('独立审阅对照','Review comparison','Examiner la comparaison')],
    redirect_inquiry:[ApartmentOutlined,t('调整研究方向','Redirect inquiry','Réorienter la recherche')],
    check_synthesis:[ExperimentOutlined,t('检验联合作用','Test interaction','Tester l’interaction')],
    borrow_idea:[BookOutlined,t('借鉴研究思路','Revisit an idea','Reprendre une piste')],
    memo:[BookOutlined,t('记录研究笔记','Research note','Note de recherche')],
    reroute:[ApartmentOutlined,t('重选方法','Reselect methods','Réviser les méthodes')],
    hypothesize:[ApartmentOutlined,t('提出竞争假设','Propose hypotheses','Proposer des hypothèses')],
    prerequisite:[ExperimentOutlined,t('测量方法前提','Check prerequisites','Vérifier les prérequis')],
    route_methods:[ApartmentOutlined,t('选择研究方法','Select methods','Choisir les méthodes')],
    test_hypothesis:[ExperimentOutlined,t('检验假设','Test hypothesis','Tester l’hypothèse')],
    fit_hypothesis:[ExperimentOutlined,t('假设预演','Hypothesis rehearsal','Essai de l’hypothèse')],
    revisit:[ReadOutlined,t('修订研究计划','Revise plan','Réviser le plan')],
    direction:[AimOutlined,t('提出干预方向','Propose intervention','Proposer une intervention')],
    delegate:[TeamOutlined,t('分配任务','Delegate','Déléguer')],
    checkpoint:[SaveOutlined,t('保存工作点','Save checkpoint','Créer un point de reprise')],
    restore:[HistoryOutlined,t('恢复工作点','Restore checkpoint','Restaurer une sauvegarde')],
    evaluate:[ExperimentOutlined,t('评估候选方案','Evaluate candidate','Évaluer le candidat')],
    plan_comparison:[ApartmentOutlined,t('设计性能对比','Plan comparison','Préparer la comparaison')],
    inspect_representation:[ReadOutlined,t('观测神经表征','Inspect representations','Observer les représentations')],
    diagnose_candidate:[ExperimentOutlined,t('登记诊断预测','Register prediction','Enregistrer la prévision')],
    diagnose_operator:[ExperimentOutlined,t('检验算子作用','Check operator effects','Tester les effets de l’opérateur')],
    fit_diagnostic:[ExperimentOutlined,t('训练集内诊断','Training diagnostic','Diagnostic interne')],
    interpret_diagnostic:[ReadOutlined,t('解读与修订','Interpret and revise','Interpréter et réviser')],
    select_candidate:[AimOutlined,t('选择候选方案','Select candidate','Choisir le candidat')],
    check_candidate:[ExperimentOutlined,t('训练集预检','Train split check','Contrôle sur les données d’entraînement')],
    freeze_candidate:[SaveOutlined,t('冻结候选','Freeze candidate','Figer le candidat')],
    design_experiment:[ApartmentOutlined,t('推导干预方案','Derive the intervention','Déduire l’intervention')],
    measure_candidate:[ExperimentOutlined,t('运行候选实验','Evaluate a candidate','Évaluer un candidat')],
    interpret_trial:[ReadOutlined,t('解释实验结果','Interpret results','Interpréter les résultats')],
    hub_decision:[ApartmentOutlined,t('证据决策','Evidence decision','Décision scientifique')],
    freeze_selection:[SaveOutlined,t('锁定候选','Commit selection','Figer le choix')],
    evaluate_target:[SafetyCertificateOutlined,t('独立评分','Independent scoring','Évaluation indépendante')],
    publish_review:[ReadOutlined,t('审阅与结论','Review and findings','Bilan et conclusions')],
    verify_implementation:[FileSearchOutlined,t('执行复核','Implementation check','Vérification de l’exécution')],
    benchmark:[ExperimentOutlined,t('独立测试集对比','Independent test comparison','Comparaison sur test indépendant')],
    fit_candidate:[ExperimentOutlined,t('干预预演','Intervention rehearsal','Essai de l’intervention')],
    verify:[SafetyCertificateOutlined,t('验证方案','Verify','Vérifier')],
    presentation:[FileTextOutlined,t('整理执行摘要','Executive summary','Synthèse')],
    finish:[AimOutlined,t('总结研究','Conclude','Conclure')],
    audit:[SafetyCertificateOutlined,t('独立复算','Recompute metrics','Recalculer les indicateurs')],
    register:[FileTextOutlined,t('登记评测','Register evaluation','Enregistrer l’évaluation')],
    review:[ReadOutlined,t('独立分析','Independent analysis','Analyse indépendante')],
    resume:[AimOutlined,t('补充研究问题','Follow-up question','Question complémentaire')],
  } as const
})
// Keep unstructured output visible, including truncated or partially redacted tool calls.
function decoded(text:string){
  if(!text.startsWith('{')&&!text.startsWith('['))return text
  try{return JSON.parse(text) as unknown}catch{return text}
}
function structured(raw:unknown){
  if(typeof raw==='string')return raw
  return JSON.stringify(raw,null,2)
}
// Only the structured input marks a rehearsal. A quoted result or command
// containing "rehearsal" must not change the classification of the event.
export function activityKind(action:Action){
  if(action.tool!=='test_hypothesis'&&action.tool!=='evaluate')return action.tool
  const end=action.detail.indexOf('\n\n')
  if(end<=0)return action.tool
  const args=decoded(action.detail.slice(0,end))
  return args&&typeof args==='object'&&'rehearsal' in args&&args.rehearsal===true
    ?action.tool==='evaluate'?'fit_candidate':'fit_hypothesis'
    :action.tool
}
export interface Rehearsal {
  route:string
  hypothesis:string
  query_groups?:number
  control_review:{
    decision:'proceed'|'inspect'|'reroute'
    action:string
    pairs:{name:string,fit_pattern:string,difference:number,tolerance:number,noise_scale?:number,mechanism?:string,repair?:string}[]
  }
  task_preview?:{gains:Record<string,number>,guard_declines:string[]}
}
// Fit advice belongs to its own hypothesis and route, even if the same
// operator is retried later. Never turn these rows into formal evidence.
export function rehearsals(events:Action[],hypothesis:string,route?:string){
  const results:Rehearsal[]=[]
  for(const event of events??[]){
    if(!event.summary.startsWith('Fit rehearsal')||activityKind(event)!=='fit_hypothesis')continue
    const result=decoded(event.detail.slice(event.detail.indexOf('\n\n')+2)) as Rehearsal
    const review=result?.control_review
    if(result?.hypothesis!==hypothesis||!result.route||route&&result.route!==route)continue
    if(!review||!Array.isArray(review.pairs)||!review.pairs.length||!review.pairs.every(p=>p?.name&&Number.isFinite(p.difference)&&Number.isFinite(p.tolerance)))continue
    results.push(result)
  }
  return results
}
type MethodSource={unit?:string,method?:string,premise?:string,limit?:string,sections?:string[]}
// Use source titles from the study's own reads. A later reindex may change a title.
export function methodRecords(study:Pick<Study,'events'|'evidence'>){
  const sources=new Map<string,MethodSource>()
  const catalog=new Map<number,{pair:string,unit:string,method:string}>()
  const tests=new Map<string,Record<string,unknown>>()
  const text=(v:unknown)=>typeof v==='string'?v:undefined
  for(const event of study.events??[]){
    if(event.tool!=='read_units'&&event.tool!=='test_hypothesis'&&event.tool!=='search_units')continue
    const at=event.detail.indexOf('\n\n')
    if(at<1)continue
    const result=decoded(event.detail.slice(at+2))
    if(event.tool==='search_units'&&Array.isArray(result)){
      // A section read contains a persistent index only. Search results give
      // that index a name, but never count as reads on their own.
      for(const row of result){
        if(!Array.isArray(row)||!Number.isInteger(row[0])||!row.slice(1,5).every(text)||row.length<5)continue
        catalog.set(row[0],{pair:row[1]+'/'+row[3],unit:row[2],method:row[4]})
      }
    }else if(event.tool==='read_units'&&Array.isArray(result)){
      for(const r of result){
        const entry=catalog.get(r?.index)
        if(entry&&text(r?.section)&&text(r?.text)?.trim()){
          const source=sources.get(entry.pair)??{unit:entry.unit,method:entry.method}
          source.sections=[...new Set([...(source.sections??[]),r.section])]
          sources.set(entry.pair,source)
          continue
        }
        if(!text(r?.unit_id)||!text(r?.method_id))continue
        const pair=r.unit_id+'/'+r.method_id
        const prior=sources.get(pair)
        if(!prior||prior.sections)sources.set(pair,{...prior,unit:text(r.unit_title)??prior?.unit,method:text(r.method_title)??prior?.method,premise:text(r.premise),limit:text(r.transfer_limit)})
      }
    }else if(event.tool==='test_hypothesis'&&result&&typeof result==='object'&&'id' in result&&'route' in result&&'hypothesis' in result){
      const record=study.evidence?.find(e=>e.kind==='hypothesis'&&e.id===result.id&&e.route===result.route&&e.hypothesis===result.hypothesis)
      const args=decoded(event.detail.slice(0,at))
      if(record&&args&&typeof args==='object'&&!Array.isArray(args)&&(!('rehearsal' in args)||args.rehearsal===false)){
        tests.set(record.id,args as Record<string,unknown>)
      }
    }
  }
  return {sources,tests}
}
export function sections(action:Action){
  const raw=action.detail
  const separator=raw.indexOf('\n\n')
  const args=separator>0?decoded(raw.slice(0,separator)):null
  if(!args||typeof args!=='object'){
    const result=decoded(raw)
    return {output:structured(result),markdown:typeof result==='string'&&['review','resume'].includes(action.tool)}
  }
  const result=decoded(raw.slice(separator+2))
  if(action.tool==='shell'&&'command' in args&&result&&typeof result==='object'&&'output' in result){
    const {output,...info}=result
    return {input:String(args.command),output:structured(output),metadata:structured(info),markdown:false}
  }
  if(action.tool==='finish'&&'report' in args){
    return {input:String(args.report),output:structured(result),markdown:true}
  }
  return {input:structured(args),output:structured(result),markdown:false}
}
export function toolMeta(tool:string){
  const labels=tools.value
  return Object.hasOwn(labels,tool)?labels[tool as keyof typeof labels]:[ToolOutlined,tool||t('记录','Record','Entrée')] as const
}
export function activity(events:Action[],node='',tool='',query=''){
  const key=query.trim().toLowerCase()
  return events.map((e,index)=>({...e,index,kind:activityKind(e)})).reverse().filter(e=>
    (!node||e.node===node)&&(!tool||e.kind===tool)&&
    (!key||[e.tool,toolMeta(e.kind)[1],e.role,e.summary,e.detail].join(' ').toLowerCase().includes(key))
  )
}
