// 28 bytes per original correspondence: two float32 XYZs, RGB and 20 cm clipped error.
export interface Camera {yaw:number,pitch:number,zoom:number}
export type Mode='rgb'|'reference'|'error'
export function viewCloud(canvas:HTMLCanvasElement,raw:ArrayBuffer,center:number[],extent:number){
 const gl=canvas.getContext('webgl2',{alpha:false,antialias:false,preserveDrawingBuffer:true})
 if(!gl)return cpuView(canvas,raw,center,extent)
 const program=gl.createProgram()!
 function shader(kind:number,code:string) {
  const s=gl!.createShader(kind)!
  gl!.shaderSource(s,'#version 300 es\n'+code)
  gl!.compileShader(s)
  if(!gl!.getShaderParameter(s,gl!.COMPILE_STATUS))throw Error(gl!.getShaderInfoLog(s)??'WebGL')
  gl!.attachShader(program,s)
  gl!.deleteShader(s)
 }
 shader(gl.VERTEX_SHADER,`
  layout(location=0) in vec3 pred;
  layout(location=1) in vec3 refxyz;
  layout(location=2) in vec4 colors;
  uniform vec3 center;
  uniform vec4 angles;
  uniform vec4 scale;
  uniform int mode;
  out vec3 tint;
  void main(){
    vec3 p=(mode==1?refxyz:pred)-center;
    float x=p.x*angles.x+p.z*angles.y, z=p.z*angles.x-p.x*angles.y;
    gl_Position=vec4(x*scale.x, (z*angles.w-p.y*angles.z)*scale.y,(z*angles.z+p.y*angles.w)*scale.z,1.);
    gl_PointSize=scale.w;
    float q=colors.a;
    tint=mode==2?(q<.5?mix(vec3(.12,.33,.68),vec3(.11,.91,.84),q*2.):mix(vec3(.11,.91,.84),vec3(.83,.50,1.),q*2.-1.)):colors.rgb;
  }`)
 shader(gl.FRAGMENT_SHADER,`
  precision mediump float;
  in vec3 tint;
  out vec4 color;
  void main(){color=vec4(tint,1.);}`)
 gl.linkProgram(program)
 if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program)??'WebGL')
 gl.useProgram(program)
 const buffer=gl.createBuffer()
 gl.bindBuffer(gl.ARRAY_BUFFER,buffer)
 gl.bufferData(gl.ARRAY_BUFFER,raw,gl.STATIC_DRAW)
 for(const i of [0,1,2]){
  gl.enableVertexAttribArray(i)
  gl.vertexAttribPointer(i,i===2?4:3,i===2?gl.UNSIGNED_BYTE:gl.FLOAT,i===2,28,12*i)
 }
 const uniform=(name:string)=>gl.getUniformLocation(program,name)
 gl.uniform3fv(uniform('center'),center)
 gl.enable(gl.DEPTH_TEST)
 gl.clearColor(.037,.074,.128,1)
 return {
  draw(mode:Mode,{yaw,pitch,zoom}:Camera){
   const {width:w,height:h}=canvas
   const factor=1.69*zoom/extent
   gl.viewport(0,0,w,h)
   gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT)
   gl.uniform4f(uniform('scale'),factor*h/w,factor,1/(extent*5),Math.min(8,Math.max(2.1,h/215)*Math.sqrt(zoom)))
   gl.uniform4f(uniform('angles'),Math.cos(yaw),Math.sin(yaw),Math.cos(pitch),Math.sin(pitch))
   gl.uniform1i(uniform('mode'),mode==='error'?2:mode==='reference'?1:0)
   gl.drawArrays(gl.POINTS,0,raw.byteLength/28)
  },
  dispose(){gl.deleteBuffer(buffer);gl.deleteProgram(program)}
 }
}
// Software depth buffer for machines with GPU acceleration disabled.
function cpuView(canvas:HTMLCanvasElement,raw:ArrayBuffer,center:number[],extent:number){
 const ctx=canvas.getContext('2d')!
 const floats=new Float32Array(raw),bytes=new Uint8Array(raw)
 return {
  draw(mode:Mode,{yaw,pitch,zoom}:Camera) {
   const {width:w,height:h}=canvas,pixels=ctx.createImageData(w,h)
   const zbuf=new Float32Array(w*h).fill(Infinity)
   const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch)
   const scale=.845*h*zoom/extent
   for(let i=0;i<floats.length;i+=7){
    const j=i+(mode==='reference'?3:0),k=4*i+24
    const x=floats[j]-center[0],y=floats[j+1]-center[1],z=floats[j+2]-center[2]
    const depth=cy*z-sy*x,d=cp*depth+sp*y
    const col=Math.round(w/2+scale*(cy*x+sy*z)),row=Math.round(h/2+scale*(cp*y-sp*depth))
    if(col<0||row<0||col>=w-1||row>=h-1)continue
    const q=bytes[k+3]/255,a=mode==='error'
    const r=a?q<.5?31-5*q:28+367*(q-.5):bytes[k]
    const g=a?q<.5?84+296*q:232-209*(q-.5):bytes[k+1]
    const b=a?173+82*q:bytes[k+2]
    for(let u=0;u<4;u++){
     const p=row*w+col+(u&1)+(u>>1)*w
     if(d>=zbuf[p])continue
     zbuf[p]=d
     pixels.data[p*4]=r;pixels.data[p*4+1]=g;pixels.data[p*4+2]=b;pixels.data[p*4+3]=255
    }
   }
   ctx.putImageData(pixels,0,0)
  },
  dispose(){}
 }
}
