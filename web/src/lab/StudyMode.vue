<script setup lang="ts">
import {t} from '../i18n'
import { CompassOutlined,PartitionOutlined } from '@ant-design/icons-vue'
defineProps<{open:boolean}>()
</script>
<template>
 <nav class="ol-mode" :aria-label="t('实验方式','Method','Méthode')">
   <a href="#new/open" :aria-current="open?'page':undefined"><CompassOutlined/>{{t('智能立项','Study intake','Cadrage')}}</a>
   <a href="#new/compression" :aria-current="!open?'page':undefined"><PartitionOutlined/>{{t('表征压缩','Compression','Compression')}}</a>
 </nav>
</template>
<style scoped>
.ol-mode{display:flex;gap:3px;align-items:stretch;background:#e8edf6;border-radius:9px;padding:4px}
.ol-mode a{display:flex;align-items:center;gap:7px;border-radius:6px;padding:10px 17px;color:var(--text);line-height:1.45;text-decoration:none;font-size:14px;font-weight:500}
.ol-mode a:hover{color:var(--accent)}
.ol-mode [aria-current]{color:var(--accent);background:white;box-shadow:0 2px 4px #1c375414}
.ol-mode .anticon{font-size:17px}
@media(max-width:1300px){.ol-mode a{padding:8px 12px;font-size:13px}}
</style>
