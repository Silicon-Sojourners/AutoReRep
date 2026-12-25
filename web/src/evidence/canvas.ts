import {rowSpacing} from './graph'

type Size={width:number,height:number}
type Frame={x:number,y:number,k:number}
type Center=Partial<{x:number,y:number}>
const clamp=(n:number,min:number,max:number)=>Math.max(min,Math.min(max,n))

// Show whole rows when the required scale is close to the available width.
// Long runs always retain readable labels. They scroll instead of shrinking.
export function scaleFor(canvas:Size,graph:Size&{band:number},many:boolean,centered=false) {
 const across=Math.min(1.38,(canvas.width-42)/graph.width)
 const contain=Math.min(across,(canvas.height-22)/graph.height)
 if(!many||contain>=across*.9)return contain
 const tail=centered?0:graph.height-graph.band
 const capacity=((canvas.height-10)/across-tail)/rowSpacing
 const rows=centered?2*Math.round((capacity-1)/2)+1:Math.max(1,Math.round(capacity))
 const fit=(canvas.height-10)/(rows*rowSpacing+tail-(centered?38:5))
 return fit>=across*.84?Math.min(fit,across):across
}

export function bounded(canvas:Size,graph:Size,{x,y,k}:Frame):Frame {
 function axis(value:number,span:number,size:number){
  const slack=span-size*k
  return slack>=0?slack/2:clamp(value,slack-10,10)
 }
 return {x:axis(x,canvas.width,graph.width),y:axis(y,canvas.height,graph.height),k}
}

export function focusAt(canvas:Size,graph:Size,k:number,target:Center={}) {
 const x=target.x??graph.width/2,y=target.y??graph.height/2
 return bounded(canvas,graph,{k,x:canvas.width/2-x*k,y:canvas.height/2-y*k})
}
