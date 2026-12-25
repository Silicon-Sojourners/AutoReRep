<script setup lang="ts">
import {computed,ref} from 'vue'
import {Button,Drawer,InputNumber,Select,Upload} from 'ant-design-vue'
import {CheckCircleFilled,CloseOutlined,CloudUploadOutlined,CodeOutlined,DatabaseOutlined,DeploymentUnitOutlined,DownOutlined,FileSearchOutlined,FileTextOutlined,PlusOutlined,SwapOutlined} from '@ant-design/icons-vue'
import ProjectScan from './ProjectScan.vue'
import Article from '../components/Article.vue'
import {datasets} from '../format'
import {t,ui} from '../i18n'
import {type LabConfig,type OpenDataset} from '../lab/model'
import {type Input,type Material,type Draft,labels} from './client'
const props=defineProps<{autonomous?:boolean,config?:LabConfig,input:Input,draft?:Draft,working:boolean,ready:boolean,loading:boolean}>()
const emit=defineEmits<{inspect:[],change:[]}>()
const preview=ref(false)
const kinds=computed<Material[]>(()=>{
 const list:Material[]=['data','model','code']
 if(props.autonomous)list.push('paper')
 if(props.autonomous&&props.input.dataset==='npz')list.push('manifest')
 return list
})
const fileTypes={data:'.npz',model:'.npz,.safetensors,.pt,.pth',code:'.py,.md,.txt,.yaml,.yml,.json,.zip',paper:'.pdf,.tex,.md,.txt',manifest:'.json',population:'.json'}
const icons={data:DatabaseOutlined,model:DeploymentUnitOutlined,code:CodeOutlined,paper:FileTextOutlined,manifest:FileSearchOutlined,population:FileSearchOutlined}
const formats=computed(()=>({manifest:'JSON',population:'JSON',paper:'PDF · TeX · MD · TXT',data:'NPZ',model:props.autonomous?'PT(H) · ONNX · …':'NPZ · Safetensors · PT(H)',code:'Python · ZIP · …'}))
const sources=computed(()=>Object.entries(props.config?.datasets??{}).map(([k,v])=>({
  value:k,label:k==='npz'?datasets.npz:t('示例','Example','Exemple')+' · '+(ui.primary==='zh'?v.title:datasets[k as OpenDataset])
})))
const source=computed(()=>props.config?.datasets[props.input.dataset])
const showHelp=computed(()=>ui.primary==='zh'?source.value?.description:
  ({digits:t('','1,797 grayscale images, 10 classes.','1 797 images monochromes, 10 classes.'),
    digits_noise:t('','Noisy 8×8 images with clean targets.','Images 8×8 bruitées et cibles propres.'),
    digits_geometry:t('','Unlabeled 8×8 images.','Images 8×8 sans étiquette.'),
    wine:t('','178 wines, 13 chemical measurements.','178 vins, 13 mesures chimiques.'),
    iris:t('','150 flowers, 4 measurements.','150 fleurs, 4 mesures.'),
    diabetes:t('','442 observations and a continuous target.','442 observations, cible continue.'),
    breast_cancer:t('','569 examples, 30 features.','569 exemples, 30 variables.'),
    npz:''
   })[props.input.dataset])
function chooseDataset(dataset:OpenDataset){
  if(dataset===props.input.dataset)return
  props.input.dataset=dataset
  props.input.seed=undefined
}
function select(kind:Material,file:File){
  props.input.files[kind]=file
  if(kind==='data')chooseDataset('npz')
  return false
}
</script>
<template>
 <div class="ri-materials">
  <div class="row ri-subtitle"><h3><DatabaseOutlined/>{{t('研究材料','Materials','Matériel')}}</h3><div class="grow"/>
    <Button v-if="draft" size="small" type="text" :disabled="working" @click="emit('change')"><SwapOutlined/>{{t('更换','Change','Changer')}}</Button>
  </div>
  <template v-if="!draft">
    <div :inert="working||undefined">
      <Select :value="input.dataset" :options="sources" :loading="!config" :aria-label="t('研究数据','Dataset','Données')" @change="d=>chooseDataset(d as OpenDataset)"/>
      <p class="ri-meta ri-description" v-if="input.dataset!=='npz'">{{showHelp}}</p>
      <p v-else class="ri-meta ri-description">{{t('随数据提供原划分，不自动切分。','Include the original splits. No automatic split.','Joignez les partitions initiales. Pas de découpage automatique.')}}</p>
      <template v-for="kind in kinds" :key="kind">
       <div v-if="kind!=='data'||input.dataset==='npz'" class="ri-file" :class="{attached:input.files[kind]}">
        <component :is="icons[kind]"/>
        <div v-if="input.files[kind]" class="grow clip" :title="input.files[kind]?.name">{{input.files[kind]?.name}}</div>
        <Button v-if="input.files[kind]" type="text" size="small" :aria-label="t('移除','Remove','Retirer')+' '+labels[kind]" @click="delete input.files[kind]"><CloseOutlined/></Button>
        <Upload v-else :accept="kind==='model'&&autonomous?fileTypes.model+',.ckpt,.onnx,.bin':fileTypes[kind]" :show-upload-list="false" :before-upload="f=>select(kind,f)">
          <button type="button"><span>{{labels[kind]}}<small>{{formats[kind]}}</small></span><PlusOutlined/></button>
        </Upload>
       </div>
       <Upload v-else class="ri-pick-local" accept=".npz" :show-upload-list="false" :before-upload="f=>select('data',f)">
        <button type="button" class="text-link"><CloudUploadOutlined/> {{t('导入我的数据','Import a dataset','Importer mes données')}} · NPZ</button>
       </Upload>
      </template>
      <p v-if="autonomous&&input.dataset==='npz'&&input.files.population&&!input.files.manifest" class="ri-meta" role="status">{{t('已选原始清单，请补充本次导入的样本清单。','Add the sample manifest for this import to compare with the source list.','Ajoutez le manifeste pour pouvoir comparer les deux listes.')}}</p>
      <p v-if="autonomous&&input.dataset==='npz'" class="ri-meta">{{t('按分区提供 X_train、y_train、X_test、y_test，或用 X、y、role。','Use X_train, y_train, X_test, y_test or X, y, role.','Utilisez X_train, y_train, X_test, y_test ou X, y, role.')}}</p>
      <p v-if="!autonomous&&input.dataset==='npz'" class="ri-meta">{{t('兼容模式需要原有四个分区。请用 role 标记 fit、pilot、diagnosis、target。仅有训练和测试分区时请启用自主实验。','Set role to the original fit, pilot, diagnosis and target partitions. For train/test splits, turn on autonomous experiments.','Le mode compatible exige quatre partitions dans role (fit, pilot, diagnosis, target). Pour train/test, activez les expériences autonomes.')}}</p>
      <p v-if="autonomous" class="ri-meta">{{t('按论文或工程核对配置，缺项留空。请移除密钥。','Leave unknowns blank. Remove credentials.','Laissez les inconnues vides. Retirez les clés.')}}</p>
      <p v-else class="ri-meta">{{t('可在「代码」中上传工程 ZIP 或 Python 文件，并附上数据与模型权重。请勿包含密钥。','Add a project ZIP or Python file under Code, along with data and weights. Exclude credentials.','Joignez une archive ZIP ou un fichier Python, les données et les poids. Retirez les identifiants.')}}</p>
      <label class="seed-input">{{t('随机种子','Random seed','Graine')}}<InputNumber v-model:value="input.seed" :precision="0" :min="0" :max="4294967292" size="small" :placeholder="input.dataset!=='npz'?t('沿用示例','From example','Selon l’exemple'):autonomous?t('从原文读取','From source','D’après la source'):t('从 NPZ 读取','From NPZ','Du NPZ')"/></label>
      <details class="ri-more"><summary>{{autonomous&&input.dataset==='npz'?t('原始清单与文件要求','Source list and formats','Liste et formats'):t('文件要求','File formats','Formats')}}<DownOutlined/></summary>
        <template v-if="autonomous&&input.dataset==='npz'">
         <div class="ri-file row" :class="{attached:input.files.population}">
          <FileSearchOutlined/>
          <template v-if="input.files.population">
           <span class="grow clip" :title="input.files.population.name">{{input.files.population.name}}</span>
           <Button type="text" size="small" :aria-label="t('移除','Remove','Retirer')+' '+labels.population" @click="delete input.files.population"><CloseOutlined/></Button>
          </template>
          <Upload v-else accept=".json" :show-upload-list="false" :before-upload="f=>select('population',f)">
           <button type="button"><span>{{labels.population}}<small>JSON</small></span><PlusOutlined/></button>
          </Upload>
         </div>
         <p class="ri-meta">{{t('样本清单对应本次数据，原始全量清单用于独立核对覆盖范围。两者均为 path、role、label 组成的 JSON 数组。也可把原始清单放在工程 ZIP 根目录的 source_population.json。本机核对，不发送给模型。','The sample manifest describes this upload. The source list verifies coverage. Both are JSON arrays of path, role and label. The source list can also be source_population.json in the ZIP root. It stays local.','Le manifeste décrit cet import. La liste d’origine vérifie la couverture. Chaque tableau JSON contient path, role et label. Vous pouvez aussi placer source_population.json à la racine du ZIP. Vérification locale.')}}</p>
        </template>
        <p v-if="!autonomous" class="ri-meta">{{t('数据含 X 或 Z、目标 y 及 task。无标签数据需指定 task=geometry。请在 NPZ 内记录 seed 或手动填写。线性或单隐层权重可用 NPZ 或 Safetensors。','Use X or Z, y and task. Set task=geometry for unlabeled data. Supply seed in the NPZ or enter it here. Linear and single-hidden-layer weights can use NPZ or Safetensors.','Utilisez X ou Z, y et task. Pour des données sans étiquette, indiquez task=geometry. Indiquez seed dans le NPZ ou ici. Poids linéaires ou à une couche cachée au format NPZ ou Safetensors.')}}</p>
        <h4 v-if="autonomous">{{t('数据与论文','Data and paper','Données et article')}}</h4>
        <p v-if="autonomous" class="ri-meta">{{t('可附论文（≤ 16 MiB）。保留原划分可用 X、y、role（train / val / test 或 fit / pilot / diagnosis / target），也可按区提供 X_train、y_train、X_test、y_test 及可选验证集。若样本相关，请提供 groups 或分区对应的 groups_train 等，避免跨区。','Attach a paper (≤ 16 MiB). Preserve splits with X, y and role (train / val / test or fit / pilot / diagnosis / target), or supply X_train, y_train, X_test, y_test and optional validation arrays. For correlated samples include groups or matching groups_train etc. Keep each group in one split.','Article facultatif (≤ 16 Mio). Utilisez X, y et role (train / val / test ou fit / pilot / diagnosis / target), ou X_train, y_train, X_test, y_test et éventuellement la validation. Pour des exemples liés, ajoutez groups ou groups_train, etc. Gardez chaque groupe dans une seule partition.')}}</p>
        <p v-if="autonomous&&input.dataset==='npz'" class="ri-meta">{{t('单标签分类可单独上传样本清单（JSON 数组，≤ 16 MiB）。按 NPZ 顺序逐条给出 path、role、label。请勿打包在源码中。','For single-label classification, upload the optional manifest separately (JSON array, ≤ 16 MiB). List path, role and label in NPZ order. Keep it out of the source archive.','Pour une classification à étiquette unique, joignez le manifeste séparément (tableau JSON, ≤ 16 Mio). Précisez path, role et label dans l’ordre du NPZ. Excluez ce fichier de l’archive du code.')}}</p>
        <h4>{{t('模型与权重','Model and weights','Modèle et poids')}}</h4>
        <p v-if="autonomous" class="ri-meta">{{t('如需用原模型做独立对比，请在工程根目录提供 pretrained.py（load_model 和 predict），另附原权重、训练和测试分区，并在启动前核对协议。','For independent comparisons, provide pretrained.py (load_model and predict) at the project root, original weights separately, and the train and test splits. Review the protocol before launch.','Pour comparer les modèles, placez pretrained.py (load_model et predict) à la racine, joignez les poids initiaux séparément et fournissez les partitions. Vérifiez le protocole avant le lancement.')}}</p>
        <p v-if="autonomous" class="ri-meta">{{t('权重文件可用 PT、PTH、CKPT、NPZ、Safetensors、ONNX 或 BIN。实际能否加载取决于工程和沙箱环境。','Weights can use PT, PTH, CKPT, NPZ, Safetensors, ONNX or BIN. Loading depends on the project and sandbox.','Poids en PT, PTH, CKPT, NPZ, Safetensors, ONNX ou BIN. Le chargement dépend du projet et du bac à sable.')}}</p>
        <p v-else class="ri-meta">{{t('工程权重需提供完整 state_dict。PT 和 PTH 仅与工程搭配使用。工程、权重与数据共用 128 MiB 额度。','Use a complete state_dict. PT and PTH require project code. Project, weights and data share a 128 MiB limit.','Joignez le state_dict complet. PT et PTH nécessitent le code. Projet, poids et données limités à 128 Mio au total.')}}</p>

      </details>
    </div>
    <div class="inspect-action"><Button block :loading="loading" :disabled="!ready" @click="emit('inspect')"><FileSearchOutlined/>{{t('在本机分析材料','Inspect locally','Analyser en local')}}</Button></div>
  </template>
  <template v-else>
    <button v-for="m in draft.materials" :key="m.kind" type="button" class="ri-file ri-inspected" @click="preview=true">
      <component :is="icons[m.kind]"/><span class="grow clip" :title="m.name">{{m.name}}</span><CheckCircleFilled/>
    </button>
    <p v-if="draft.facts?.project" class="ri-meta">{{t('已识别 PyTorch 工程。','PyTorch project detected.','Projet PyTorch détecté.')}}</p>
    <button type="button" class="text-link" @click="preview=true">{{t('查看分析详情','Inspect findings','Voir l’analyse')}}</button>
    <Drawer v-model:open="preview" :width="580" :title="t('材料分析','Material analysis','Analyse des données')">
      <div class="ri-reading">
       <ProjectScan v-if="draft.facts?.project" :facts="draft.facts.project"/>
       <Article :content="draft.summary"/>
       <section v-for="m in draft.materials" :key="m.kind"><h3><component :is="icons[m.kind]"/>{{labels[m.kind]}} · {{m.name}}</h3>
         <Article :content="m.summary"/>
       </section>
       <p class="ri-meta">{{t('随机种子','Seed','Graine')}} {{draft.source_protocol?.constraints?.seed??draft.seed??t('待核对','To review','À vérifier')}}</p>
      </div>
    </Drawer>
  </template>
 </div>
</template>
