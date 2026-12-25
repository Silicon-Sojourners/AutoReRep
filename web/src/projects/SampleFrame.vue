<script setup lang="ts">
import {Drawer} from 'ant-design-vue'
defineProps<{embedded?:boolean,open:boolean}>()
defineEmits<{close:[]}>()
</script>
<template>
 <div v-if="embedded" class="embedded">
  <slot/>
  <footer><slot name="footer"/></footer>
 </div>
 <Drawer v-else :open="open" :width="'min(1150px,94vw)'" destroy-on-close @close="$emit('close')">
  <template #title><slot name="title"/></template>
  <slot/>
  <template #footer><slot name="footer"/></template>
 </Drawer>
</template>
<style scoped>
.embedded{padding:var(--gutter)}
footer{border-top:1px solid var(--line);padding-top:12px;margin-top:20px}
</style>
