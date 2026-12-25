import {afterEach,expect,it} from 'vitest'
import {changeLanguage,defaults,locale,normalize,t,ui,type Preferences} from '../src/i18n'

afterEach(()=>{Object.assign(ui,defaults())})
it('handles missing, stale or malformed browser preferences',()=>{
 expect(normalize(null)).toEqual(defaults())
 expect(normalize({primary:['en'],secondary:'toString',palette:'__proto__',motion:1,density:'mini'} as unknown as Preferences)).toEqual(defaults())
 expect(normalize({primary:'fr',secondary:'fr',motion:false})).toEqual({...defaults(),primary:'fr',motion:false})
})
it('keeps languages distinct when the previous secondary becomes primary',()=>{
 ui.secondary='fr'
 changeLanguage('fr')
 expect(locale()).toBe('fr-FR')
 expect(t('设置','Settings','Paramètres')).toBe('Paramètres (设置)')
 changeLanguage('en')
 expect(t('设置','Settings','Paramètres')).toBe('Settings (设置)')
})
it('omits duplicate translations and follows the active locale',()=>{
 ui.secondary='fr'
 changeLanguage('en')
 expect(locale()).toBe('en-US')
 expect(t('模型','Model','Model')).toBe('Model')
 Object.assign(ui,defaults())
 expect(locale()).toBe('zh-CN')
 expect(t('模型','Model','Modèle')).toBe('模型')
})
