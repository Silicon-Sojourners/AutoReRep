import {describe,expect,it} from 'vitest'
import {compatible,execution,inRange,launchRequest,materialRequest,normalize,observationIssue,researchSpace,resourceIssue,setup,size,type Draft} from '../src/intake/client'
import type {Summary} from '../src/api'

const draft:Draft={id:'x',dataset:'digits',seed:12,task:'classification',materials:[{kind:'model',name:'mock.npz',summary:'64 → 10'}],
  model_compatible:true,facts:{features:64,classes:10,shape:[[64,10]]},messages:[],run_id:null,summary:'',
  directions:[{id:'a',title:'View',objective:'Observe',success:'Inspect',scope:'Fixed',kind:'analyze'},
    {id:'i',title:'Test',objective:'Change',success:'Check',scope:'Holdout',kind:'intervene'}]}
const cap={cpus:8,memory_mb:8192,gpus:[{name:'test',memory_mb:2048}],torch:true,available:true,detail:'test'}

describe('intake and goal confirmation',()=>{
 it('reuse never pins a method, carries credentials or reuses an upload',()=>{
   const prior={dataset:'npz',seed:42,rounds:8,max_minutes:15,upload:'private',unit_id:'paper'} as Summary
   expect(setup(prior)).toEqual({dataset:'npz',seed:42,files:{}})
   const body=launchRequest(draft,'i',execution(prior))
   expect(body).toMatchObject({title:'Test',direction:'i',rounds:8,max_minutes:15,use_model:false,cloud_confirmed:false})
   expect(body).not.toHaveProperty('unit_id')
   expect(body).not.toHaveProperty('upload')
 })
 it('selecting a dataset after choosing an upload leaves that upload out',()=>{
   const input=setup()
   const files=new FormData()
   files.set('data',new Blob(['private']),'input.npz')
   files.set('code',new Blob(['pass']),'code.py')
   input.files.data=files.get('data') as File
   input.files.code=files.get('code') as File
   input.dataset='digits'
   expect(materialRequest(input).has('data')).toBe(false)
   input.dataset='npz'
   expect(materialRequest(input).get('data')).toBe(input.files.data)
   expect(materialRequest(input).get('code')).toBe(input.files.code)
 })
 it('requires an existing choice in the latest draft',()=>{
   expect(()=>launchRequest(draft,'stale',execution())).toThrow()
   expect(()=>launchRequest({...draft,run_id:'used'},'a',execution())).toThrow()
 })
 it('applies the checkpoint only to allowed training or observation',()=>{
   const p=execution()
   p.use_model=true
   expect(launchRequest(draft,'i',p).use_model).toBe(false)
   expect(launchRequest(draft,'a',p).use_model).toBe(true)
   p.resources.torch=true
   expect(launchRequest(draft,'i',p).use_model).toBe(true)
   expect(launchRequest({...draft,model_compatible:false},'i',p).use_model).toBe(false)
 })
 it('only permits parsed code layers on an explicitly opted-in training run',()=>{
   const x={...draft,facts:{features:64,classes:10,shape:[[64,10]],code_shape:[[64,48],[48,10]]}}
   const p=execution()
   expect(p).toMatchObject({use_code:false,use_model:false,cloud_confirmed:false})
   p.resources.torch=true
   expect(launchRequest(x,'i',p).use_code).toBe(false)
   expect(researchSpace(x,x.directions[1],p).shape).toBe('64 → 64 → 10')
   p.use_code=true
   expect(launchRequest(x,'i',p)).toMatchObject({use_code:true,use_model:false,cloud_confirmed:false})
   expect(researchSpace(x,x.directions[1],p).shape).toBe('64 → 48 → 10')
   expect(launchRequest(draft,'i',p).use_code).toBe(false)
   expect(launchRequest({...x,facts:{...x.facts,code_shape:[]}},'i',p).use_code).toBe(false)
   p.resources.torch=false
   expect(launchRequest(x,'a',p).use_code).toBe(false)
   expect(launchRequest(x,'i',p).use_code).toBe(false)
 })
 it('never transfers checkpoint weights when the parsed layer option wins',()=>{
   const x={...draft,facts:{features:64,classes:10,shape:[[64,32],[32,10]],code_shape:[[64,10]]}}
   const p=execution()
   p.resources.torch=true
   p.use_model=true
   expect(researchSpace(x,x.directions[1],p).shape).toBe('64 → 32 → 10')
   p.use_code=true
   expect(launchRequest(x,'i',p)).toMatchObject({use_code:true,use_model:false})
   expect(researchSpace(x,x.directions[1],p).shape).toBe('64 → 10')
   p.resources.torch=false
   p.use_model=false
   expect(researchSpace(x,x.directions[0],p).shape).toBe('64 D')
   p.use_model=true
   expect(researchSpace(x,x.directions[0],p).shape).toBe('32 D')
   expect(launchRequest(x,'a',p)).toMatchObject({use_code:false,use_model:true})
 })
 it('requires a source network when training on supplied materials',()=>{
   const x={...draft,dataset:'npz' as const,facts:{features:64,classes:10,shape:[[64,10]],code_shape:[[64,10]]}}
   const p=execution()
   p.resources.torch=true
   p.resources.epochs=4
   expect(researchSpace(x,x.directions[1],p).shape).toBe('')
   expect(()=>launchRequest(x,'i',p)).toThrow()
   p.use_code=true
   expect(launchRequest(x,'i',p).use_code).toBe(true)
   p.use_code=false
   p.use_model=true
   expect(launchRequest(x,'i',p).use_model).toBe(true)
 })
 it('resolves one-dimensional observation only with a hidden layer',()=>{
   const x={...draft,facts:{features:1,classes:2,shape:[[1,8],[8,2]]}}
   const p=execution()
   expect(observationIssue(x,p)).toBeTruthy()
   p.use_model=true
   expect(observationIssue(x,p)).toBe('')
   expect(observationIssue({...x,model_compatible:false},p)).toBeTruthy()
 })
 it('takes over a local project only on explicit training consent',()=>{
   const project={files:2,models:1,operators:['Conv2d'],training:['Adam'],checkpoint:'pth'}
   const x={...draft,facts:{features:64,classes:10,shape:[[64,10]],code_shape:[[64,10]],project}}
   const p=execution()
   p.resources.torch=true
   p.use_model=p.use_code=true
   expect(launchRequest(x,'i',p).use_project).toBe(false)
   p.use_project=true
   const request=launchRequest(x,'i',p)
   expect(request).toMatchObject({use_project:true,use_native:true,use_code:false,use_model:false,cloud_confirmed:false})
   expect(request).not.toHaveProperty('project')
   expect(()=>launchRequest({...x,task:'restoration'},'i',p)).toThrow()
   p.training_target='input'
   expect(launchRequest(x,'i',p)).not.toHaveProperty('training_target')
   expect(launchRequest({...x,task:'restoration'},'i',p)).toMatchObject({training_target:'input',use_native:true})

   expect(researchSpace(x,x.directions[1],p)).toMatchObject({shape:'PyTorch',detail:expect.stringContaining('pth')})
   expect(()=>launchRequest(draft,'i',p)).toThrow()
   expect(()=>launchRequest(x,'a',p)).toThrow()
   p.resources.torch=false
   expect(()=>launchRequest(x,'i',p)).toThrow()
   p.resources.torch=true
   p.resources.location='ssh'
   p.cloud_confirmed=true
   expect(()=>launchRequest(x,'i',p)).toThrow()
 })
 it('allows feature observation when only the output dimension differs',()=>{
   const other={...draft,facts:{features:64,classes:10,shape:[[64,32],[32,4]]}}
   expect(compatible(other,true)).toBe(true)
   expect(compatible(other,false)).toBe(false)
   expect(compatible({...other,facts:{features:64,classes:10,shape:[[64,1]]}},true)).toBe(false)
 })
})
describe('experiment resource selection',()=>{
 it('honors local CPU, memory, GPU, epoch and duration ceilings',()=>{
   const r={...execution().resources,gpu:true,torch:true,epochs:12}
   expect(resourceIssue(r,cap)).toBe('')
   for(const invalid of [{cpus:9},{cpus:0},{cpus:3.1},{memory_mb:8193},{memory_mb:1535},{gpu_memory_mb:2049},{timeout:14},{timeout:1801},{epochs:501},{epochs:0},{torch:false}]){
     expect(resourceIssue({...r,...invalid},cap)).toBeTruthy()
   }
   expect(resourceIssue(r,{...cap,gpus:[]})).toBeTruthy()
 })
 it('distinguishes the numeric and training runtime images',()=>{
   const c={...cap,numeric:false}
   expect(resourceIssue(execution().resources,c)).toBeTruthy()
   expect(resourceIssue({...execution().resources,torch:true},c)).toContain('训练轮次')
   expect(resourceIssue({...execution().resources,torch:true},c,true)).toBe('')
   expect(resourceIssue({...execution().resources,torch:true,epochs:12},c)).toBe('')
 })
 it('never carries a remote host or approval over to a local launch',()=>{
   const p=execution()
   p.cloud_confirmed=true
   p.resources.host='lab'
   const body=launchRequest(draft,'i',p)
   expect(body.cloud_confirmed).toBe(false)
   expect(body.resources.host).toBe('')
 })
 it('SSH accepts host aliases only and does not use local device limits',()=>{
   const r={...execution().resources,location:'ssh' as const,host:'node-01',cpus:16}
   expect(resourceIssue(r,cap)).toBe('')
   for(const host of ['','user@host','../hostname','-bad','has space','a'.repeat(121)])expect(resourceIssue({...r,host},cap)).toBeTruthy()
   expect(normalize({...r,host:'  lab  '}).host).toBe('lab')
 })
 it('rejects undefined or nonnumeric limits and formats memory units',()=>{
   expect(inRange(null,0,32)).toBe(false)
   expect(inRange('1',0,32)).toBe(false)
   expect(inRange(32,0,32)).toBe(true)
   expect([size(1536),size(12041)]).toEqual(['1.5 GiB','12041 MiB'])
 })
})
