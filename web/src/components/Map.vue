<script setup lang="ts">
import { computed,ref,shallowRef,onMounted,onBeforeUnmount,watch } from 'vue'
import { Empty, Tooltip } from 'ant-design-vue'
import { LineChartOutlined, FundOutlined, AreaChartOutlined, ApartmentOutlined, GatewayOutlined, DeploymentUnitOutlined, PartitionOutlined,
  ClusterOutlined, RadarChartOutlined, SwapOutlined, FieldTimeOutlined, DotChartOutlined } from '@ant-design/icons-vue'
import { ribbons,type Cell,type Group,type Flow } from '../network'
import { color,axisTitle,kinds } from '../atlas/titles'
import { locale,t } from '../i18n'
const props=defineProps<{flow:Flow,names:(id:string,full?:boolean)=>string,matrix:boolean}>()
const emit=defineEmits<{pick:[group:Group,second?:Group]}>()
const icons=[GatewayOutlined,SwapOutlined,DeploymentUnitOutlined,PartitionOutlined,RadarChartOutlined,FieldTimeOutlined,DotChartOutlined,LineChartOutlined,FundOutlined,AreaChartOutlined]
function icon(id:string){return icons[Number(id.slice(1))-1]||ClusterOutlined}
const host=ref<HTMLElement>()
const canvas=ref<HTMLCanvasElement>()
const size=ref({w:0,h:0})
const hover=ref({row:-1,col:-1})
const cursor=ref({x:0,y:0})
const activeCell=shallowRef<Cell>()
function focus(row=-1,col=-1){
 hover.value={row,col}
 activeCell.value=undefined
}
const rows=computed(()=>props.flow.rows)
const cols=computed(()=>props.flow.cols)
const cells=computed(()=>new Map(props.flow.cells.map(c=>[c.row*cols.value.length+c.col,c])))
const max=computed(()=>Math.max(1,...props.flow.cells.map(c=>c.count)))
const chart=computed(()=>ribbons(props.flow,Math.max(260,size.value.h)))
const minHeight=computed(()=>Math.max(260,chart.value.minHeight))
const visibleCells=computed(()=>props.flow.cells.filter(c=>active(c.row,c.col)))
const linkCount=computed(()=>visibleCells.value.reduce((sum,c)=>sum+c.count,0))
function active(row:number,col:number){
 return (hover.value.row===-1||hover.value.row===row)&&(hover.value.col===-1||hover.value.col===col)
}
function detail(group:Group){
 return [...new Set([props.names(group.id),props.names(group.id,true)])].join(' · ')+' · '+group.links+' '+t('条关系','links','liens')
}
function rowColor(i:number){return color(rows.value[i].id,i)}
function matrixTitle(i:number,j:number,value:Cell){
 return props.names(rows.value[i].id,true)+' → '+props.names(cols.value[j].id,true)+'\n'+
   value.units.size+' '+t('个单元','units','unités')+' · '+value.count+' '+t('条关系','links','liens')
}
// Each path is a real contiguous block of unit–method relations, ordered on both axes.
let targets:{shape:Path2D,cell:Cell}[]=[]
function paint(){
 const node=canvas.value
 if(!node||!size.value.w||!size.value.h)return
 const ctx=node.getContext('2d')
 if(!ctx)return
 const {w,h}=size.value
 const ratio=window.devicePixelRatio||1
 node.width=Math.round(w*ratio)
 node.height=Math.round(h*ratio)
 ctx.setTransform(ratio,0,0,ratio,0,0)
 const l=6,r=w-6,bend=w*.46
 const selected=hover.value.col>=0||hover.value.row>=0
 targets=[]
 for(const {left,right,h:dy,cell} of [...chart.value.paths].sort((a,b)=>Number(active(a.cell.row,a.cell.col))-Number(active(b.cell.row,b.cell.col)))) {
  const shape=new Path2D()
  shape.moveTo(l,left)
  shape.bezierCurveTo(bend,left,w-bend,right,r,right)
  shape.lineTo(r,right+dy)
  shape.bezierCurveTo(w-bend,right+dy,bend,left+dy,l,left+dy)
  shape.closePath()
  const gradient=ctx.createLinearGradient(0,0,w,0)
  const tone=rowColor(cell.row)
  gradient.addColorStop(0,tone+'e0');gradient.addColorStop(.48,tone+(selected?'bd':'78'));gradient.addColorStop(1,tone+'c0')
  ctx.fillStyle=gradient
  ctx.globalAlpha=selected?(active(cell.row,cell.col)?.98:.075):.56
  ctx.fill(shape)
  targets.push({shape,cell})
 }
 ctx.globalAlpha=1
 for(const [side,slots] of [chart.value.rows,chart.value.cols].entries()){
  slots.forEach((slot,i)=>{
    const ry=Math.max(4,slot.width)
    const fade=!visibleCells.value.some(c=>(side?c.col:c.row)===i)
    const bar=new Path2D()
    bar.roundRect(side?r:0,slot.mid-ry/2,6,ry,2)
    ctx.fillStyle=side?(hover.value.row>=0&&rows.value[hover.value.row]?rowColor(hover.value.row):'#748aaf'):rowColor(i)
    ctx.globalAlpha=fade?.18:1
    ctx.fill(bar)
  })
 }
}
function probe(e:MouseEvent){
 const ctx=canvas.value?.getContext('2d')
 if(!ctx)return
 const x=e.offsetX,y=e.offsetY,r=window.devicePixelRatio||1
 const cell=targets.findLast(cur=>ctx.isPointInPath(cur.shape,x*r,y*r))?.cell
 if(activeCell.value!==cell)focus(cell?.row,cell?.col)
 activeCell.value=cell
 cursor.value={x:Math.min(size.value.w-80,Math.max(80,x)),y:y>size.value.h/2?y-18:y+18}
 return cell
}
function pick(e:MouseEvent){
 const c=probe(e)
 if(c)emit('pick',rows.value[c.row],cols.value[c.col])
}
const resize=new ResizeObserver(([event])=>{
 const {width:w,height:h}=event.contentRect
 size.value={w,h}
})
watch([canvas,host],([node,el])=>{
 resize.disconnect()
 if(node&&el)resize.observe(el)
},{flush:'post'})
watch([()=>props.flow,()=>props.matrix],()=>{
 focus()
 host.value?.closest('.at-scroll')?.scrollTo(0,0)
})
watch([size,hover,chart,canvas],paint,{flush:'post'})
onMounted(()=>{if(host.value)resize.observe(host.value)})
onBeforeUnmount(()=>resize.disconnect())
</script>
<template>
 <Empty v-if="!rows.length||!cols.length||!flow.total" :description="t('当前范围内无单元与方法的关联','No unit–method links in this scope','Aucun lien entre unités et méthodes pour cette sélection')"/>
 <section v-else-if="!matrix" class="at-chart" :class="{'at-units':rows[0].level==='unit','at-methods':cols[0].level==='method'}">
  <div class="at-axes">
   <span>{{axisTitle(rows[0].level)}} <b>{{rows.length}}</b></span>
   <span class="at-link-count">{{linkCount.toLocaleString(locale())}} {{t('条关系','links','liens')}}</span>
   <span>{{axisTitle(cols[0].level)}} <b>{{cols.length}}</b><small>{{t('关系数','Links','Liens')}}</small></span>
  </div>
  <div class="at-scroll">
   <div class="at-flow" :style="{minHeight:minHeight+'px'}" @mouseleave="focus()">
    <div class="at-groups">
     <button v-for="(g,i) of rows" :key="g.id" :style="{top:chart.rows[i].mid+'px','--tone':rowColor(i)}" :title="detail(g)"
       :class="{'at-faded':hover.row!==i&&!visibleCells.some(c=>c.row===i)}"
       @focus="focus(i)" @blur="focus()" @mouseenter="focus(i)" @click="emit('pick',g)">
      <span class="at-mark" v-if="g.level!=='unit'"><component :is="g.level==='domain'?icon(g.id):ApartmentOutlined"/></span>
      <span class="clip"><b class="clip">{{names(g.id)}}</b><small class="clip">
       <template v-if="g.level==='domain'">{{g.id}} · </template>
       <template v-if="g.level==='unit'">{{g.id}}</template>
       <template v-else>{{g.count}} {{t('单元','units','unités')}}</template>
      </small></span>
     </button>
    </div>
    <div ref="host" class="surface">
     <canvas ref="canvas" role="img" :aria-label="t('领域与方法族关系流向','Domain to method family links','Liens des domaines aux familles de méthodes')"
       :style="{cursor:activeCell?'pointer':'default'}" @mousemove="probe" @mouseleave="focus()" @click="pick"/>
     <div v-if="activeCell" class="at-tooltip" :style="{left:cursor.x+'px',top:cursor.y+'px',transform:'translate(-50%,'+(cursor.y>size.h/2?'-100%':'0')+')'}">
      <b>{{names(rows[activeCell.row].id)}} → {{names(cols[activeCell.col].id)}}</b>
      <span>{{activeCell.units.size}} {{t('单元','units','unités')}} · {{activeCell.count}} {{t('关系','links','liens')}}</span>
      <span>{{Object.entries(activeCell.types).map(([k,n])=>(kinds()[k]||k)+' '+n).join(' · ')}}</span>
     </div>
    </div>
    <div class="at-families">
     <button v-for="(g,i) of cols" :key="g.id" :style="{top:chart.cols[i].mid+'px'}" :title="detail(g)"
       :class="{'at-faded':hover.col!==i&&!visibleCells.some(c=>c.col===i)}"
       @focus="focus(-1,i)" @blur="focus()" @mouseenter="focus(-1,i)" @click="emit('pick',g)">
       <small v-if="g.level==='family'">{{g.id}}</small>
       <span class="clip">{{names(g.id)}}</span>
       <b>{{hover.row>=0?cells.get(hover.row*cols.length+i)?.count??0:g.links}}</b>
     </button>
    </div>
   </div>
  </div>
 </section>
 <div v-else class="at-grid">
  <table>
   <thead><tr>
    <th>{{t('关系数','Links','Liens')}}</th>
    <th v-for="g of cols" :key="g.id"><Tooltip :title="detail(g)"><button @click="emit('pick',g)">{{g.level==='family'?g.id:g.id.split('-').at(-1)}}</button></Tooltip></th>
   </tr></thead>
   <tbody>
    <tr v-for="(g,i) of rows" :key="g.id">
     <th><button class="clip" :title="detail(g)" @click="emit('pick',g)"><i :style="{background:rowColor(i)}"/>{{names(g.id)}}</button></th>
     <td v-for="(col,j) of cols" :key="col.id">
      <template v-for="v of [cells.get(i*cols.length+j)]">
       <Tooltip v-if="v" :title="matrixTitle(i,j,v)">
        <button :style="{background:'color-mix(in srgb,#234eaf '+(7+93*Math.sqrt(v.count/max))+'%,white)',color:v.count/max>.42?'white':'var(--ink)'}"
         :aria-label="matrixTitle(i,j,v)" @click="emit('pick',g,col)">{{v.count}}</button>
       </Tooltip>
       <span v-else>·</span>
      </template>
     </td>
    </tr>
   </tbody>
  </table>
  <div class="at-grid-key"><button v-for="g in cols" :key="g.id" @click="emit('pick',g)"><b>{{g.id}}</b> {{names(g.id)}}</button></div>
 </div>
</template>
