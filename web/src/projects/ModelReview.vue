<script setup lang="ts">
import Article from '../components/Article.vue'
import {t} from '../i18n'
defineProps<{content:string}>()
</script>
<template>
 <details class="model-review">
  <summary>{{t('模型独立分析原文','Original model analysis','Analyse originale du modèle')}}</summary>
  <p class="note">{{t('模型可能误读指标方向。数值与判定以上方复算结果为准。','Check the model’s interpretation against the recomputed values and decisions above.','Vérifiez l’interprétation du modèle à partir des valeurs et décisions recalculées ci-dessus.')}}</p>
  <Article :content="content"/>
 </details>
</template>
<style scoped>
.note{margin:12px 0}
summary{color:var(--tint);font-weight:500}
</style>
