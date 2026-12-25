<script setup lang="ts">
import {t} from "../i18n"
import Article from '../components/Article.vue'
import {computed,ref} from 'vue'
import {Steps} from 'ant-design-vue'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import type {VisualData} from './model'
const props=defineProps<{method:NonNullable<VisualData['method']>,classes:number,n:number}>()
const step=ref(1)
const tex=String.raw
const rules=computed<Record<string,[string,string,string]>>(()=>({
 'M-F03-006':[t('取主成分','PCA','ACP'),tex`Z_c=U\Sigma V^\top,\qquad A=V_{:,1:k}`,
  t('按奇异值从大到小排列右奇异向量，前 k 个方向保留训练表征中变化最大的部分。','Sort the right singular vectors by descending singular value. The first k directions capture the largest training variance.','Ordonnez les vecteurs singuliers droits par valeurs décroissantes. Les k premiers captent le maximum de variance d’entraînement.')],
 'M-F11-001':[t('构造类中心','Centroids','Centroïdes'),tex`M_c=\frac{1}{n_c}\sum_{i:y_i=c}(z_i-\mu)`,
  t('对每一类求中心化均值，再对均值矩阵作奇异值分解。有效方向不足 k 个时按预定种子补齐并正交化。','Take the SVD of centered class means. If fewer than k directions remain, complete and orthogonalize the basis using the registered seed.','Décomposez les moyennes centrées par classe. Complétez et orthogonalisez la base avec la graine prévue si son rang est inférieur à k.')],
 'M-F10-002':[t('互信息排序','MI ranking','Information mutuelle'),tex`s_j=\sum_{b,c}p_j(b,c)\log\frac{p_j(b,c)}{p_j(b)p(c)}`,
  t('按八分位点对通道 j 分箱，用分箱 b 与类别 c 的经验互信息评分。选出最高的 k 个通道，组成坐标基 A。','Bin channel j by octiles. Rank by the empirical mutual information between bin b and class c. The top k channels form the basis A.','Regroupez le canal j par octiles. Classez selon l’information mutuelle entre groupe b et classe c. Les k premiers forment la base A.')],
 'M-F03-009':[t('核对齐排序','CKA ranking','Classement CKA'),tex`s_j=\frac{\|z_{c,j}^{\top}Y_c\|^2_2}{\|z_{c,j}\|^2_2\;\|Y_c^\top Y_c\|_F}`,
  t('中心化的单通道列与标签指示矩阵计算线性核对齐分数。只在非恒定通道中排名，选前 k 个坐标方向。','Compute linear CKA between each centered channel and the label indicators. Keep the top k nonconstant channels.','Calculez le CKA linéaire entre chaque canal centré et les indicateurs de classe. Gardez les k meilleurs canaux non constants.')]
}))
const stages=computed(()=>[
 [t('中心化','Center','Centrage'),tex`Z_c=Z-\mathbf1\mu,\qquad \mu=\tfrac1n\sum_i z_i`,
  t('只用拟合样本估计特征均值。处理诊断样本时沿用同一均值，避免把评估数据混进拟合。','Estimate means on the fitting split only. Reuse those means for diagnostic samples to avoid fitting on evaluation data.','Estimez la moyenne sur le jeu d’ajustement seul. Réutilisez-la pour le diagnostic.')],
 rules.value[props.method.id]||[t('拟合方向','Fit axes','Axes'),tex`A^\top A=I_k`,props.method.operation],
 [t('投影压缩','Project','Projection'),tex`h=(z-\mu)A,\quad A\in\mathbb{R}^{d\times k}`,
  t('用拟合集得到的方向矩阵把每个诊断样本变成 k 维向量。切换到「投影矩阵」即可查看各输入维度的权重。','Project each diagnostic sample onto the fitted k-dimensional basis. Inspect input weights in the projection matrix.','Projetez les exemples sur les k axes ajustés. Consultez les poids dans la matrice de projection.')],
 [t('固定读出','Readout','Lecture'),tex`p=\operatorname{softmax}\!\left[h(A^\top W)+\mu W+b\right]`,
  t('保留原分类头的权重和偏置，算出每类概率。切换到「预测概率」可以逐个比较原模型和变换后的输出。','Keep the classifier weights and biases fixed. Compare class probabilities before and after projection for each sample.','Gardez les poids et biais du classifieur fixes. Comparez les probabilités de chaque exemple avant et après projection.')]
])
const expression=computed(()=>katex.renderToString(stages.value[step.value][1],{displayMode:true,throwOnError:false,trust:false}))
const blocks=computed(()=>{
 const {rank:k,width:d}=props.method
 return [
  {label:[t('拟合表征','Fit features','Représentations d’ajustement'),t('中心化表征','Centered features','Représentations centrées'),t('诊断表征','Diagnostic features','Représentations de diagnostic'),t('压缩表征','Compressed features','Représentations réduites')][step.value],rows:step.value<2?props.n:1,cols:step.value===3?k:d,tone:'#355de3'},
  {label:[t('均值','Mean','Moyenne'),t('方向矩阵','Basis','Base'),t('压缩表征','Compressed features','Représentations réduites'),t('类别概率','Class probabilities','Probabilités')][step.value],rows:step.value===1?d:1,cols:[d,k,k,props.classes][step.value],tone:'#0b9483'}
 ]
})
</script>
<template>
 <div class="algorithm">
  <Steps :current="step" :items="stages.map(s=>({title:s[0]}))" size="small" :responsive="false" direction="horizontal" @change="v=>step=v"/>
  <div class="algo-graphic">
   <div class="shapes">
    <template v-for="(b,i) in blocks" :key="b.label">
     <svg v-if="i" width="60" height="14" viewBox="0 0 60 14" fill="none">
      <path d="M3 7H55L49 2M55 7L49 12" stroke="#6987b8" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round"/>
     </svg>
     <div class="symbol" :style="{'--tone':b.tone}">
      <div class="array" :style="{gridTemplateColumns:'repeat('+Math.min(b.cols,12)+',1fr)'}">
       <span v-for="cell in Math.min(7,b.rows)*Math.min(12,b.cols)" :key="cell"/>
      </div>
      <b>{{b.label}}</b><small>{{b.rows}} × {{b.cols}}</small>
     </div>
    </template>
   </div>
   <div class="equation" v-html="expression"/>
   <Article :content="stages[step][2]"/>
  </div>
  <p class="vl-note">{{t('选择步骤查看张量形状。原始宽度与保留维度','Select a step to inspect tensor shapes. Input width and retained rank','Choisissez une étape. Largeur initiale et rang retenu')}} · d = {{method.width}} · k = {{method.rank}}</p>
 </div>
</template>
<style scoped>
.algorithm :deep(.ant-steps){overflow-x:auto;padding-bottom:8px}
.algorithm :deep(.ant-steps-item){flex-shrink:0;min-width:max-content}
.algorithm :deep(.ant-steps-item-title){font-size:13px}
.algorithm :deep(.ant-steps-item-active .ant-steps-item-icon){background:#355de3;border-color:#355de3}
.algorithm :deep(.ant-steps-item-active .ant-steps-icon){color:white}
.algorithm :deep(.ant-steps-item-active .ant-steps-item-title){color:#355de3;font-weight:600}
.algo-graphic{background:radial-gradient(#dfe6f6 .6px,transparent .7px) 0 0/16px 16px,#f8faff;border:1px solid #e3eafd;border-radius:10px;padding:20px;margin-top:9px}
.shapes{display:flex;align-items:center;justify-content:center;gap:8%;min-height:150px}
.shapes svg{margin-bottom:42px}
.symbol{display:grid;grid-template-rows:86px auto auto;justify-items:center;align-items:center;text-align:center}
.symbol b{font-size:13px;font-weight:500;color:#344664}
.symbol small{color:var(--tone);font-size:13px}
.array{display:grid;gap:2px}
.array span{background:color-mix(in srgb,var(--tone) 23%,white);border:1px solid color-mix(in srgb,var(--tone) 60%,white);width:clamp(5px,.65vw,9px);aspect-ratio:1;border-radius:1px}
.equation{text-align:center;overflow-x:auto;color:#263e61;background:#ffffffbb;padding:0 10px;border-radius:7px;margin:10px 0 15px}
.algo-graphic .kb-article{font-size:14px;line-height:1.8;color:#405979}
</style>
