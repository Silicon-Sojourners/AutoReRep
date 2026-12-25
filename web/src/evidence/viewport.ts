import { onBeforeUnmount, onMounted, ref, type Ref } from 'vue'
import { bounded } from './canvas'

type Box={width:number,height:number}
type Host=Readonly<Ref<HTMLElement|undefined>>

export function useHubFrame(host:Host, resize:(size:Box)=>void, key:(e:KeyboardEvent)=>void) {
  let observer:ResizeObserver|undefined
  onMounted(()=>{
    if(!host.value)return
    observer=new ResizeObserver(([entry])=>resize(entry.contentRect))
    observer.observe(host.value)
    window.addEventListener('keydown',key)
  })
  onBeforeUnmount(()=>{
    observer?.disconnect()
    window.removeEventListener('keydown',key)
  })
}

interface Navigation {
  host:Host
  canvas:Box
  view:{x:number,y:number,k:number}
  graph:Readonly<Ref<Box>>
  many:Readonly<Ref<boolean>>
  blocked:Readonly<Ref<boolean>>
  minZoom:()=>number
  maxZoom:number
  speed:number
  onMove?:()=>void
  onScroll?:()=>void
}

// The graph owns its layout and selection. Gestures transform the visible
// area only, so virtualized branches do not lose their keyboard focus.
export function useGraphNavigation(options:Navigation) {
  const {host,canvas,view,graph,blocked,many}=options
  const dragging=ref(false)
  let start={x:0,y:0,id:0}
  function move(x:number,y:number,k=view.k) {
    const next=bounded(canvas,graph.value,{x,y,k})
    if(next.x===view.x&&next.y===view.y&&next.k===view.k)return false
    Object.assign(view,next)
    options.onMove?.()
    return true
  }
  function zoom(ratio:number,x=canvas.width/2,y=canvas.height/2) {
    if(!canvas.width||!canvas.height||view.k<=0)return
    const k=Math.min(options.maxZoom,Math.max(options.minZoom(),view.k*ratio))
    move(x-(x-view.x)*k/view.k,y-(y-view.y)*k/view.k,k)
  }
  function wheel(e:WheelEvent) {
    if(!host.value||blocked.value||(!e.deltaX&&!e.deltaY))return
    if(many.value&&!e.ctrlKey&&!e.metaKey) {
      const unit=e.deltaMode===1?18:e.deltaMode===2?canvas.height:1
      if(move(view.x-e.deltaX*unit,view.y-e.deltaY*unit)) {
        options.onScroll?.()
        e.preventDefault()
      }
      return
    }
    const rect=host.value.getBoundingClientRect()
    e.preventDefault()
    zoom(Math.exp(-Math.max(-180,Math.min(180,e.deltaY))*options.speed),e.clientX-rect.left,e.clientY-rect.top)
  }
  function press(e:PointerEvent) {
    if(!host.value||blocked.value||dragging.value||e.button!==0||(e.target as Element).closest('button'))return
    host.value.setPointerCapture(e.pointerId)
    start={id:e.pointerId,x:e.clientX-view.x,y:e.clientY-view.y}
    dragging.value=true
  }
  function pan(e:PointerEvent) {
    if(dragging.value&&e.pointerId===start.id&&!blocked.value)move(e.clientX-start.x,e.clientY-start.y)
  }
  function release(e:PointerEvent) {
    if(e.pointerId===start.id)dragging.value=false
  }
  return {dragging,zoom,gestures:{wheel,pointerdown:press,pointermove:pan,pointerup:release,pointercancel:release,lostpointercapture:release}}
}
