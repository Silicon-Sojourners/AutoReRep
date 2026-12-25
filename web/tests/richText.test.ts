import {describe,it,expect} from 'vitest'
import {richText} from '../src/components/richText'

describe('research prose',()=>{
 it('keeps headers and renders table math',()=>{
  const out=richText('# Goal\n\n| **Task** | Error |\n|---|---:|\n| Fit | $x_i^2$ |')
  expect(out).toContain('<h1>Goal</h1>')
  expect(out).toContain('<table>')
  expect(out).toContain('<strong>Task</strong>')
  expect(out).toContain('class="katex"')
 })
 it('supports escaped parentheses, multi-line and fenced formulae',()=>{
  const out=richText('数值 \\(a+b\\)\n\n\\[\n\\frac{a}{b}\n\\]\n\n```latex\nX^TY\n```\n\n$$x^3$$')
  expect(out.match(/class="katex"/g)).toHaveLength(4)
  expect(out.match(/class="katex-display"/g)).toHaveLength(3)
 })
 it('preserves normal code and escaped currency literally',()=>{
  const out=richText('\\$3 and `$x$`\n\n```python\nprint("$a$")\n```')
  expect(out).toContain('<code>$x$</code>')
  expect(out).toContain('$a$')
  expect(out).not.toContain('katex')
 })
 it('does not embed content or trust HTML, URL or LaTeX instructions',()=>{
  const out=richText('<img onerror="foo"> [url](javascript:x) ![alt](https://file/) $\\href{javascript:a}{x}$ [ok](https://example.com/)')
  expect(out).not.toContain('<img')
  expect(out).not.toContain('href="javascript:')
  expect(out).toContain('rel="noopener noreferrer"')
 })
 it('preserves literal malformed expressions',()=>{
  expect(richText('$\\badcmd$')).toContain('class="math-source"')
  expect(richText('start \\(incomplete…',true)).not.toContain('incomplete')
 })
})
