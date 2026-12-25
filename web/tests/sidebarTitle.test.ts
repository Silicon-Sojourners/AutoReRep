import {expect,it} from 'vitest'
import {sidebarTitle} from '../src/projects/catalog'

it('preserves experiment conditions without parsing a dataset or guessing a seed',()=>{
 expect(sidebarTitle('Encoder · Objects · budget · Run 2')).toEqual({heading:'Encoder · Objects',condition:'budget · Run 2'})
 for(const title of ['single study','Model · Domain','Test · · · ',''])
   expect(sidebarTitle(title)).toEqual({heading:title,condition:''})
})
