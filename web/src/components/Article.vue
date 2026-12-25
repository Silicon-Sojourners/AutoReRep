<script setup lang="ts">
import { computed } from 'vue'
import { richText } from './richText'
import 'katex/dist/katex.min.css'
const props=defineProps<{content?:string,excerpt?:boolean,formula?:boolean}>()
const article=computed(()=>richText(props.content||'',props.excerpt,props.formula))
</script>
<template><article class="kb-article" v-html="article"/></template>
<style>
.kb-article{font-size:inherit;line-height:1.75;color:inherit;overflow-wrap:anywhere;min-width:0;max-width:100%;white-space:normal}
.kb-article>h1,.kb-article>h2,.kb-article>h3{display:block;font-weight:600;line-height:1.55;margin:1em 0 .4em}
.kb-article>h1{font-size:1.25em}.kb-article>h2{font-size:1.16em}.kb-article>h3{font-size:1.05em}
.kb-article p,.kb-article pre,.kb-article ul,.kb-article ol{margin:.55em 0}
.kb-article>ul,.kb-article>ol{padding-left:1.5em}
.kb-article>blockquote{margin:12px 0;padding:2px 12px;border-left:3px solid var(--accent);color:var(--text);background:var(--soft)}
.kb-article code{font-family:Consolas,monospace;font-size:.94em;background:var(--canvas);padding:.08em .3em;border-radius:4px}
.kb-article pre{padding:12px 15px;border:1px solid var(--line);background:var(--canvas);color:var(--ink);border-radius:8px;white-space:pre;overflow:auto}
.kb-article pre code{background:none;padding:0;color:inherit}
.kb-article .katex{font-size:1.08em;white-space:normal}
.kb-article .katex-display{padding:4px 0;max-width:100%;overflow-x:auto;overflow-y:hidden;margin:9px 0}
.kb-article .katex-display>.katex{white-space:nowrap;width:max-content;min-width:100%}
.kb-article table{display:block;max-width:100%;overflow:auto;border-collapse:collapse;margin:12px 0;font-size:.96em;font-variant-numeric:tabular-nums}
.kb-article table td,.kb-article table th{padding:7px 12px;border:1px solid var(--line);vertical-align:top;line-height:1.6}
.kb-article table th{background:var(--canvas);color:var(--ink);text-align:left;font-weight:600}
.kb-article table td{min-width:65px}
.kb-article table tr:nth-child(even){background:#f9fbfe}
.kb-article a{color:var(--accent);text-decoration:underline;text-underline-offset:3px}
.kb-article>:first-child{margin-top:0!important}.kb-article>:last-child{margin-bottom:0!important}
</style>
