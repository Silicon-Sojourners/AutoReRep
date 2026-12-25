<script setup lang="ts">
import {computed,ref} from 'vue'
import {pythonLines} from './python'
const props=defineProps<{text:string}>()
const lines=computed(()=>pythonLines(props.text))
const pre=ref<HTMLElement>()
function focusRow(index:number){
 const block=pre.value,row=block?.querySelector('[data-row="'+(index+1)+'"]')
 if(!row||!block)return
 block.scrollTop+=row.getBoundingClientRect().top-block.getBoundingClientRect().top-24
 block.scrollLeft=0
 block.focus({preventScroll:true})
}
defineExpose({focusRow})
</script>
<template>
   <pre ref="pre" tabindex="0"><code><span class="ol-source-line" v-for="(line,index) of lines" :key="index" :data-row="index+1"><span v-for="(piece,j) in line" :key="j" :class="piece.kind">{{piece.text}}</span>{{index+1===lines.length?'':'\n'}}</span></code></pre>
</template>
<style scoped>
pre{margin:0;background:#12203a;color:#e3edff;border-radius:0 0 11px 11px;max-height:clamp(400px,60vh,850px);padding:16px 20px 19px 0;overflow:auto;white-space:pre;word-break:normal;overflow-wrap:normal;tab-size:4;font:13px/1.78 Consolas,monospace;scrollbar-color:#536781 #142544}
.wide pre{max-height:76vh}
.ol-source-line:before{content:attr(data-row);display:inline-block;width:49px;padding-right:14px;text-align:right;color:#8299be;border-right:1px solid #2d3c5a;margin-right:16px;user-select:none}
.comment{color:#96accc}.keyword{color:#e3b3ff}.literal{color:#8ee4bc}.number{color:#f9c58c}.call{color:#86cbff}
</style>
