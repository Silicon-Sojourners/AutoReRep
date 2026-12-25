import {locale,t} from '../i18n'
import type {Top1} from './model'

export const accuracy=(x?:number)=>x==null||!Number.isFinite(x)?'—':x.toLocaleString(locale(),{style:'percent',minimumFractionDigits:2,maximumFractionDigits:3})
export function percentagePoints(scores?:Top1){
 if(!scores||![scores.control,scores.candidate].every(Number.isFinite))return
 const delta=(scores.candidate-scores.control)*100
 return (delta>0?'+':'')+delta.toLocaleString(locale(),{maximumFractionDigits:3})+' '+t('个百分点','pp','pt')
}
export const roleNames=()=>({
 baseline:t('单视图','Single view','Vue unique'),
 control:t('双视图 · 未校准','Two views · raw','Deux vues · brut'),
 candidate:t('双视图 · 干预','Two views · adjusted','Deux vues · corrigé')
})

