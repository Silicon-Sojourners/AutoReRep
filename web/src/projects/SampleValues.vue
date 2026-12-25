<script setup lang="ts">
import {computed,ref,watch} from 'vue'
import {Pagination} from 'ant-design-vue'
import {decimal} from '../lab/model'
import {t} from '../i18n'
import {columns,inputColumn,label,winner,type SampleRow} from './samples'

const props=defineProps<{row:SampleRow,mode:'input'|'classes'|'raw'}>()
const page=ref(1),pageSize=12
const classes=computed(()=>props.mode==='classes')
const fields=computed(()=>{
 if(props.mode==='input')return [inputColumn(props.row)]
 const values=columns(props.row)
 return classes.value?values.slice(1):values
})
const top=computed(()=>classes.value?fields.value.map(c=>winner(c.values)):[])
const length=computed(()=>Math.max(...fields.value.map(c=>c.values.length)))
const indices=computed(()=>{
 const offset=(page.value-1)*pageSize
 return Array.from({length:Math.min(pageSize,length.value-offset)},(_,i)=>offset+i)
})
watch(length,()=>page.value=1)
</script>
<template>
 <div class="sheet">
  <div class="row head" v-if="classes">
   <h3>{{t('类别概率','Class probabilities','Probabilités par classe')}}</h3>
   <span class="truth">{{t('真值','Truth','Cible')}} · #{{row.truth[0]}} {{row.names?.[row.truth[0]]}}</span>
   <div class="grow"/>
   <button v-if="length>pageSize" class="text-link" @click="page=Math.floor(row.truth[0]/pageSize)+1">{{t('定位真值','Find truth','Voir la cible')}}</button>
  </div>
  <div class="scroll">
   <table>
    <thead><tr>
      <th scope="col">{{classes?t('类别','Class','Classe'):t('展平索引','Flat index','Indice linéaire')}}</th>
      <th v-for="(item,c) in fields" :key="item.key" scope="col">
       <span>{{item.label}}</span>
       <strong v-if="classes" :title="label(row,top[c])">{{label(row,top[c])}}</strong>
      </th>
    </tr></thead>
    <tbody><tr v-for="i in indices" :key="i" :class="{focus:classes&&row.truth[0]===i}">
      <th scope="row"><span>#{{i}}</span> {{classes?row.names?.[i]:''}}</th>
      <td v-for="(item,c) in fields" :key="item.key" :title="item.values[i]?.toString()">
       <template v-if="classes">
        <span :class="{winner:top[c]===i}">{{decimal(100*item.values[i])}}%</span>
        <div class="track"><i :style="{width:100*item.values[i]+'%',background:item.color}"/></div>
       </template>
       <template v-else>{{decimal(item.values[i])}}</template>
      </td>
    </tr></tbody>
   </table>
  </div>
  <Pagination v-if="length>pageSize" v-model:current="page" :total="length" :page-size="pageSize" :show-size-changer="false" show-quick-jumper size="small"/>
  <p v-if="classes">{{t('列头显示预测类别。条形使用统一的 0–100% 量程。','Headers show predicted classes. Bars share the 0–100% scale.','Chaque en-tête indique la classe prédite. Échelle commune de 0 à 100 %.')}}</p>
 </div>
</template>
<style scoped>
.sheet{color:var(--text);font-size:13px}
.head{margin-bottom:15px;flex-wrap:wrap}
.truth{padding:3px 10px;background:#e4f5f0;color:#136651;border-radius:5px;font-weight:550;overflow-wrap:anywhere}
.scroll{overflow:auto;border:1px solid var(--line);border-radius:10px}
table{width:100%;text-align:right;table-layout:fixed}
tr>*:first-child{text-align:left;width:22%}
th,td{padding:11px 15px;overflow-wrap:anywhere;font-weight:400;line-height:1.5}
tr+tr{border-top:1px solid var(--line)}
thead th{vertical-align:bottom;background:#f4f7fb;color:var(--muted)}
thead strong{display:block;margin-top:4px;font-size:15px}
tbody th span{color:var(--muted);margin-right:6px}
.focus th,.focus td{background:#f0faf7}
.focus th{box-shadow:inset 3px 0 #159486}
.track{border-radius:4px;overflow:hidden;background:#e5ebf3;height:6px;margin-top:5px}
.track i{display:block;height:100%;border-radius:4px}
.winner{font-weight:650;color:var(--ink)}
.ant-pagination{margin-top:16px;text-align:right}
p{margin-top:8px;color:var(--muted)}
</style>
