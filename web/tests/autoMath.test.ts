import {describe,it,expect} from 'vitest'
import {nodeLabel,richText} from '../src/components/richText'

const equations=(html:string)=>Array.from(html.matchAll(/<annotation encoding="application\/x-tex">([^<]*)<\/annotation>/g),m=>m[1])

describe('Mathematics in stored research records',()=>{
 it('keeps explicit Agent equations intact in Chinese and English with inner spaces',()=>{
  const tex='\\Delta_i=\\frac{y_i}{\\text{mean}(x)}'
  const inline='对照$ '+tex+' $下降；baseline \\( \\text{Top-1}_i \\) was 89.75%.'
  for(const html of [richText(inline),nodeLabel(inline)]){
   expect(equations(html).map(s=>s.trim())).toEqual([tex,'\\text{Top-1}_i'])
   expect(html).toContain('下降；baseline')
   expect(html).toContain('89.75%.')
   expect(html).not.toContain('inferred-math')
  }
 })
 it('retains the numeric term after a literal percentage in a formula and never escapes twice',()=>{
  const html=richText('由$p=88.96% \\to 89.75\\%$，变化 0.79 个百分点。')
  expect(html).toContain('→')
  expect(equations(html)).toEqual(['p=88.96\\% \\to 89.75\\%'])
 })
 it('keeps separate display equations, nearby Markdown, code, and dollar amounts independent',()=>{
  const html=richText('$$x_1$$ 与 $$x_2$$\n\n\\[\n\\Delta=\\frac{x_2-x_1}{x_1}\n\\]\n\n**Gain** \x60$ x_i $\x60. Cost $5 to $10.')
  expect(equations(html).map(s=>s.trim())).toEqual(['x_1','x_2','\\Delta=\\frac{x_2-x_1}{x_1}'])
  expect(html.match(/class="katex-display"/g)).toHaveLength(3)
  expect(html).toContain('<strong>Gain</strong>')
  expect(html).toContain('<code>$ x_i $</code>')
  expect(html).toContain('Cost $5 to $10.')
  const price=richText('Price $5 and formula $2x_i $ followed by \x60$5\x60.')
  expect(price).toContain('Price $5 and formula')
  expect(equations(price).map(s=>s.trim())).toEqual(['2x_i'])
 })
 it('typesets expressions embedded in Chinese and English summaries without hiding the original',()=>{
  const html=richText('按 s=0.375 收缩，设特征值下限 1e-3·tr(C)/D。Use x_i, Σ, τ and λ.')
  const terms=equations(html)
  expect(terms).toHaveLength(6)
  expect(terms[0]).toBe('s=0.375')
  expect(terms[1]).toContain(String.raw`1\times 10^{-3}\cdot \operatorname{tr}(C)/D`)
  expect(terms.slice(2)).toEqual(['x_{i}','Σ','τ','λ'])
  expect(html).toContain('title="1e-3·tr(C)/D"')
  expect(html).toContain('设特征值下限')
 })
 it('preserves matrix inverse powers and the sign of an update',()=>{
  const html=richText("Xn = X/||X||2; C <- (1-s)C + s*(tr(C)/D)I; logits = x^T C^-1 M_c^T - 0.5 M_c C^-1 M_c^T + log(count_c/n)",false,true)
  const terms=equations(html)
  expect(terms).toHaveLength(3)
  expect(terms[0]).toContain('\\lVert X\\rVert_{2}')
  expect(terms[1]).toContain('\\leftarrow')
  expect(terms[1]).toContain('(1-s)C + s')
  expect(terms[2]).toContain('x^{T} C^{-1} M_{c}^{T} - 0.5')
 })
 it('typesets clipping and powers without italicizing neighboring natural language',()=>{
  const html=richText("p' = clip(X[:,1],0,1) ** gamma, gamma in [0.80,1.60] chosen by fit; r=4 (9x9 mean, reflect)",false,true)
  const terms=equations(html)
  expect(terms).toHaveLength(3)
  expect(terms[0]).toContain('X[:,1]')
  expect(terms[0]).toContain('{\\gamma}')
  expect(terms[1]).toContain('\\in')
  expect(html).toContain('chosen by fit')
  expect(html).toContain('(9x9 mean, reflect)')
  expect(equations(nodeLabel('p^gamma'))).toEqual(['p^{\\gamma}'])
 })
 it('keeps multi-index weights, products and matched controls intact',()=>{
  const html=richText('P_h = w_h*F_h + (1-w_h)*A7 + b_h; s_i = y_{i,argmax P_i} - P_{i,argmax P_i}',false,true)
  expect(equations(html)).toHaveLength(2)
  expect(html).not.toContain('<em>')
  expect(html).toContain('y_{i,\\operatorname{argmax} P_{i}}')
  expect(equations(nodeLabel('x*y*z, a_b'))).toEqual(['x\\ast y\\ast z','a_{b}'])
 })
 it('keeps named operands, indexed updates and inline function calls in their expressions',()=>{
  const terms=equations(richText('per-horizon w_h*F_h+(1-w_h)*anchor + bo, uplift u on argmax; P_{argmax F} += u',false,true))
  expect(terms[0]).toContain('\\mathrm{anchor} + \\mathrm{bo}')
  expect(terms[1]).toContain('\\mathrel{\\mathord{+}\\mathord{=}}')
  expect(equations(nodeLabel("p' = 0.35 p + 0.65 box3(p)"))[0]).toContain('\\mathrm{box3}(p)')
 })
 it('handles undelimited commands, existing delimiters, fenced code and Markdown together',()=>{
  const html=richText('\\frac{a_i}{b} + \\sqrt{x}。**Gain** $g^2$ and \\(z\\). \x60x_i\x60\n\n~~~python\ns=0.375\n~~~')
  expect(equations(html)).toHaveLength(3)
  expect(html).toContain('<strong>Gain</strong>')
  expect(html).toContain('<code>x_i</code>')
  expect(html).toContain('<code class="language-python">s=0.375')
 })
 it('leaves filenames, paths, identifiers, URLs, units and ordinary labels alone',()=>{
  for(const input of ['Top-1 89.75%, n = 3,669','n=55%', 'C:\\tools\\x_i\\save.py','./x_i.csv','a_b.py','guard_ok · U-D01-012', 'https://example.org/q?x=2&y=3','A/B comparison','2026-12-23 16:33','X-ray scan']){
   expect(richText(input)).not.toContain('class="katex"')
   expect(nodeLabel(input)).not.toContain('class="katex"')
  }
  expect(nodeLabel('foo_bar.py and mismatch_')).toBe('foo_bar.py and mismatch_')
 })
 it('keeps labels safe and treats unsupported commands as text',()=>{
  const label=nodeLabel('x_i <img src="fake"> [ref](https://example.org) \\href{javascript:alert}{bad}')
  expect(label).not.toMatch(/<img|<a |href="javascript/)
  expect(label).toContain('&lt;img')
  expect(richText('command \\badcmd{junk}')).toContain('\\badcmd')
 })
})
