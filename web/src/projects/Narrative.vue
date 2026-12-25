<script setup lang="ts">
import {ref,onMounted,onBeforeUnmount} from 'vue'
import {DownOutlined,UpOutlined} from '@ant-design/icons-vue'
import Article from '../components/Article.vue'
import {t} from '../i18n'
defineProps<{content:string}>()
const box=ref<HTMLElement>(),open=ref(false),long=ref(false)
let resize:ResizeObserver|undefined
onMounted(()=>{
  if(!box.value||typeof ResizeObserver==='undefined')return
  resize=new ResizeObserver(([item])=>{long.value=item.contentRect.height>234})
  resize.observe(box.value)
})
onBeforeUnmount(()=>resize?.disconnect())
</script>
<template>
 <div class="narrative">
   <div :class="{fade:long&&!open}">
     <div ref="box"><Article :content="content"/></div>
   </div>
   <button v-if="long" class="text-link" :aria-expanded="open" @click="open=!open">
     <template v-if="open"><UpOutlined/> {{t('收起','Show less','Réduire')}}</template>
     <template v-else><DownOutlined/> {{t('阅读全文','Read in full','Lire la suite')}}</template>
   </button>
 </div>
</template>
<style scoped>
.narrative{color:var(--text)}
.fade{max-height:223px;overflow:hidden;mask-image:linear-gradient(180deg,black 85%,transparent)}
.narrative button{margin-top:9px}
</style>
