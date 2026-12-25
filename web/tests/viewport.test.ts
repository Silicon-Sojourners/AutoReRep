import {describe,expect,it,vi} from 'vitest'
import {shallowRef,ref} from 'vue'
import {useGraphNavigation} from '../src/evidence/viewport'

function viewport() {
  const host={setPointerCapture:vi.fn(),getBoundingClientRect:()=>({left:10,top:10})}
  const blocked=ref(false),many=ref(true),view={k:1,x:-30,y:-30},onScroll=vi.fn()
  const nav=useGraphNavigation({
    host:shallowRef(host as unknown as HTMLElement),blocked,many,view,
    canvas:{width:400,height:300},graph:ref({width:1200,height:1500}),
    minZoom:()=>.4,maxZoom:2.5,speed:.0016,onScroll
  })
  return {host,blocked,many,view,onScroll,...nav}
}
const pointer=(pointerId:number,x:number,button=false)=>({
  pointerId,button:0,clientX:x,clientY:100,target:{closest:()=>button}
} as unknown as PointerEvent)
const scroll=(dy:number,mode=0,ctrlKey=false)=>({
  deltaX:0,deltaY:dy,deltaMode:mode,clientX:100,clientY:150,ctrlKey,preventDefault:vi.fn()
} as unknown as WheelEvent)

describe('Evidence Hub gestures',()=>{
  it('pans only the captured pointer and ends cancellation without a stuck drag',()=>{
    const {host,gestures,view,dragging}=viewport()
    gestures.pointerdown(pointer(1,120,true))
    expect(host.setPointerCapture).not.toHaveBeenCalled()
    gestures.pointerdown(pointer(1,120))
    gestures.pointerup(pointer(2,120))
    gestures.pointermove(pointer(2,100))
    expect(view.x).toBe(-30)
    gestures.pointermove(pointer(1,100))
    expect(view.x).toBe(-50)
    gestures.pointercancel(pointer(1,100))
    expect(dragging.value).toBe(false)
  })
  it('normalizes wheel lines and pages without trapping scroll at the graph boundary',()=>{
    const {gestures,view,onScroll}=viewport()
    gestures.wheel(scroll(1,1))
    expect(view.y).toBe(-48)
    gestures.wheel(scroll(1,2))
    expect(view.y).toBe(-348)
    gestures.wheel(scroll(-1000))
    const trapped=scroll(-10)
    gestures.wheel(trapped)
    expect(trapped.preventDefault).not.toHaveBeenCalled()
    expect(onScroll).toHaveBeenCalledTimes(3)
  })
  it('keeps the zoom anchor fixed and ignores gestures on the comparison overlay',()=>{
    const {gestures,blocked,view,zoom}=viewport()
    gestures.wheel(scroll(-60,0,true))
    expect(view.k).toBeGreaterThan(1)
    expect((90-view.x)/view.k).toBeCloseTo(120)
    blocked.value=true
    const before={...view}
    gestures.wheel(scroll(25))
    expect(view).toEqual(before)
    zoom(10)
    expect(view.k).toBe(2.5)
  })
})
