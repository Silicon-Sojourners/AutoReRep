import type {Layer,VisualData} from './model'

type Method=NonNullable<VisualData['method']>
export type XYZ=[number,number,number]
export type Camera={azimuth:number,elevation:number,zoom:number}
export function home():Camera {return {azimuth:.52,elevation:.36,zoom:1}}

export function available3d(layer:Layer) {
 return !!layer.space?.depth && layer.space.depth.length===layer.points.length && (layer.space.pc3??0)>0
}
export function matchedMethod(layer:Layer,method?:Method|null) {
 if(!layer.space||!method?.after_space || method.width!==layer.dim)return
 const {values,depth}=method.after_space
 if(values.length!==layer.points.length||values.some(r=>r.length!==layer.space!.channels.length))return
 if(available3d(layer)&&depth?.length!==values.length)return
 if(method.after.length!==layer.points.length||method.after.some((p,i)=>p[3]!==layer.points[i][3]))return
 return method
}
export function orbit(v:XYZ,c:Camera):XYZ {
 const cos=Math.cos(c.azimuth),sin=Math.sin(c.azimuth),cosV=Math.cos(c.elevation),sinV=Math.sin(c.elevation)
 const z=sin*v[0]+cos*v[2]
 return [cos*v[0]-sin*v[2],cosV*v[1]-sinV*z,sinV*v[1]+cosV*z]
}

export type ProjectedLayer=Pick<Layer,'points'|'neighborhood'>&{space?:{depth?:number[]}}
export function volume(layer:ProjectedLayer,method?:Method) {
 const after=method?.after_space?.depth
 const points=layer.points.map(([x,y,label,id],i)=>{
   const v:XYZ=[x,y,layer.space!.depth![i]]
   const alt:XYZ=after&&method?[method.after[i][0],method.after[i][1],after[i]]:v
   return {id,label,v,alt}
 })
 const all=points.flatMap(p=>[p.v,p.alt])
 const spans=[0,1,2].map(i=>{
   const values=all.map(v=>v[i])
   const lo=Math.min(0,...values), hi=Math.max(0,...values)
   return {middle:(lo+hi)/2,width:hi-lo}
 })
 const limit=Math.max(...spans.map(s=>s.width))||1
 const half=spans.map(s=>Math.max(.08,s.width/limit*1.05)) as XYZ
 const center=(v:XYZ)=>v.map((x,i)=>(x-spans[i].middle)*2/limit) as XYZ
 const positions=points.map(p=>({...p,before:center(p.v),after:center(p.alt)}))
 return {positions,half}
}

// Orthographic projection. Zoom and rotation are shared across matched point clouds.
export function screen(half:XYZ,width:number,height:number,camera:Camera) {
 const scale=Math.min((width-48)/(2*(.86*half[0]+.5*half[2])),(height-42)/(2*(.94*half[1]+.18*half[0]+.31*half[2])))*camera.zoom
 return (v:XYZ)=>{
  const [x,y,z]=orbit(v,camera)
  return {x:width/2+x*scale,y:height/2-y*scale,z}
 }
}

// Each channel has independent bounds. Both states share the same scale.
export function channels(layer:Layer,method?:Method){
 const s=layer.space!, after=method?.after_space?.values
 return s.channels.map((id,i)=>{
   const values=s.values.map(row=>row[i])
   const paired=after?.map(row=>row[i])
   const all=paired?values.concat(paired):values
   const lo=Math.min(...all), hi=Math.max(...all)
   const fraction=(v:number)=>hi===lo?.5:(v-lo)/(hi-lo)
   return {id,lo,hi,values,paired,fraction}
 })
}

export function activation(v:number,limit:number){
 // Diverging by sign. Square root lightness preserves detail in sparse softmax outputs.
 const intensity=Math.sqrt(Math.min(1,Math.abs(v)/(limit||1)))
 const target=v>=0?[24,84,202]:[239,120,57]
 return 'rgb('+target.map((a,i)=>Math.round([236,241,249][i]*(1-intensity)+a*intensity)).join(',')+')'
}
