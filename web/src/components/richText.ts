import MarkdownIt from 'markdown-it'
import katex from 'katex'
import {nextExpression} from './autoMath'

// Parse math at the token level so code samples, fenced programs and quoted
// Markdown cannot be replaced by placeholder text or interpreted as HTML.
const md=new MarkdownIt({html:false,breaks:true}).disable('image')
md.validateLink=url=>/^(https?:\/\/|mailto:|#)/i.test(url)
md.renderer.rules.link_open=(tokens,i,options,_env,self)=>{
  tokens[i].attrSet('target','_blank')
  tokens[i].attrSet('rel','noopener noreferrer')
  return self.renderToken(tokens,i,options)
}

function math(source:string,displayMode=false,raw?:unknown){
  const original=typeof raw==='string'?raw:undefined
  const fallback=()=>original?md.utils.escapeHtml(original):'<code class="math-source">'+md.utils.escapeHtml(source)+'</code>'
  if(source.length>8192)return fallback()
  try{
    // A literal numeric percent from an Agent would comment out the rest of
    // the comparison in TeX. Leave escaped percents and the raw record alone.
    const tex=source.replace(/(\d[ \t]*)%/g,'$1\\%')
    const html=katex.renderToString(tex,{displayMode,trust:false,throwOnError:true,strict:'ignore',maxExpand:500,maxSize:20})
    return original?'<span class="inferred-math" title="'+md.utils.escapeHtml(original)+'">'+html+'</span>':html
  }catch{return fallback()}
}

md.inline.ruler.before('text','implicit_equation',(state,silent)=>{
  const match=nextExpression(state.src,state.pos,state.posMax,!!state.env?.formula)
  if(!match)return false
  if(!silent){
    state.pending+=state.src.slice(state.pos,match.from)
    const token=state.push('equation','math',0)
    token.content=match.tex
    token.meta={original:state.src.slice(match.from,match.end)}
  }
  state.pos=match.end
  return true
})
md.inline.ruler.before('escape','equation',(state,silent)=>{
  const {src,pos,posMax}=state
  const start=src.slice(pos,pos+2)
  const end=start==='\\('? '\\)':start==='\\['?'\\]':start==='$$'?'$$':src[pos]==='$'?'$':''
  if(!end)return false
  const from=pos+end.length
  let close=src.indexOf(end,from)
  while(close>=0&&close<posMax&&src[close-1]==='\\')close=src.indexOf(end,close+1)
  if(close<=from||close+end.length>posMax)return false
  const content=src.slice(from,close)
  // Allow padded math, but keep a currency amount from consuming a later
  // dollar sign or a Markdown code span.
  if(end==='$'&&(!content.trim()||/[\n\x60]/.test(content)||/^\d[\d.,]*(?:\s+\p{L}+)*\s+$/u.test(content)||/\d/.test(src[close+1]||'')))return false
  if(!silent){
    const token=state.push('equation','math',0)
    token.content=content
    token.block=end==='$$'||end==='\\]'
  }
  state.pos=close+end.length
  return true
})
md.renderer.rules.equation=(tokens,i)=>math(tokens[i].content,tokens[i].block,tokens[i].meta?.original)

// Evidence nodes are buttons. Only inline equations may produce markup there.
export function nodeLabel(content:string){
  const children=md.parseInline(content,{})[0]?.children??[]
  if(!children.some(t=>t.type==='equation'))return md.utils.escapeHtml(content)
  return children.map(token=>
    token.type==='equation' ? math(token.content,false,token.meta?.original) :
    token.type.endsWith('break') ? ' ' : md.utils.escapeHtml(token.content)
  ).join('')
}

// Hide standalone retrieval annotations without stripping code samples.
md.block.ruler.before('paragraph','retrieval_annotation',(state,start,_end,silent)=>{
  const line=state.src.slice(state.bMarks[start]+state.tShift[start],state.eMarks[start]).trim()
  if(!line.startsWith('<!--')||line.indexOf('-->')!==line.length-3)return false
  if(!silent)state.line=start+1
  return true
},{alt:['paragraph']})

md.block.ruler.before('paragraph','display_equation',(state,start,end,silent)=>{
  const line=(k:number)=>state.src.slice(state.bMarks[k]+state.tShift[k],state.eMarks[k]).trim()
  const first=line(start)
  const env=first.match(/^\\begin\{(align\*?|equation\*?|gather\*?|aligned|cases|matrix|pmatrix|bmatrix)\}/)
  const close=env?'\\end{'+env[1]+'}':first.startsWith('$$')?'$$':first.startsWith('\\[')?'\\]':''
  if(!close)return false
  let last=start
  // Mixed text or multiple equations on a line belong to the inline rules.
  while(last<end){
    const text=line(last),at=text.indexOf(close,last===start?2:0)
    if(at>=0){
      if(at+close.length!==text.length)return false
      break
    }
    last++
  }
  if(last===end)return false
  if(silent)return true
  const raw=state.getLines(start,last+1,state.blkIndent,false).trim()
  const token=state.push('equation','math',0)
  token.content=env?raw:raw.slice(2,-2)
  token.block=true
  token.map=[start,last+1]
  state.line=last+1
  return true
},{alt:['paragraph']})
const fence=md.renderer.rules.fence!
md.renderer.rules.fence=(tokens,i,options,env,self)=>/^(latex|math|tex)$/i.test(tokens[i].info.trim())
  ?math(tokens[i].content.trim(),true):fence(tokens,i,options,env,self)

export function richText(content:string,excerpt=false,formula=false){
  let input=content.replace(/^---\r?\n[\s\S]*?\r?\n---(\r?\n|$)/,'').trim()
  if(excerpt&&input.endsWith('…')){
    for(const [open,close] of [['\\(','\\)'],['\\[','\\]']]){
      const pos=input.lastIndexOf(open)
      if(pos>0&&pos>input.lastIndexOf(close))input=input.slice(0,pos)+'…'
    }
  }
  return md.render(input,{formula})
}
