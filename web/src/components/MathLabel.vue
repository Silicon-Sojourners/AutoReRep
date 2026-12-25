<script setup lang="ts">
import {computed} from 'vue'
import {nodeLabel} from './richText'
import 'katex/dist/katex.min.css'

const props=defineProps<{text?:string}>()
const label=computed(()=>nodeLabel(props.text??''))
</script>

<template>
 <span class="math-label" v-html="label"/>
</template>

<style scoped>
.math-label{min-width:0;overflow-wrap:anywhere}
.math-label :deep(.katex){font-size:1.07em;white-space:normal}
</style>
