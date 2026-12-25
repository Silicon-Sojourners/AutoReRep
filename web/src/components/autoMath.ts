// Older research notes contain equations interleaved with prose. Identify only
// bounded runs of math tokens, leaving the surrounding text to Markdown.
const greek=new Set('alpha beta gamma delta epsilon eps zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega'.split(' '))
const operators=new Set('tr trace diag log ln exp min max argmin argmax mean sum sin cos tan det clip sqrt ceil floor abs norm softmax sigmoid'.split(' '))
const symbols:Record<string,string>={
  '<-':'\\leftarrow','->':'\\to','→':'\\to','←':'\\leftarrow','<=':'\\le','>=':'\\ge','!=':'\\ne',
  '·':'\\cdot','×':'\\times','−':'-','≤':'\\le','≥':'\\ge','∈':'\\in','≈':'\\approx','≠':'\\ne',
  '²':'^{2}','³':'^{3}','**':'^','*':'\\ast','in':'\\in','µ':'\\mu','√':'\\surd'
}
const start=/[a-zA-Z]+\d*|[0-9]+(?:\.\d+)?(?:[eE][+-]?\d+)?|[Α-Ωα-ωµℝℕℤℚℂ√]|\\[a-zA-Z]+|[!#$%&*+\-:<=>@[\]^_\x60{}~\\\n]/g
const token=/\\[a-zA-Z]+|\\[,!;: ]|[a-zA-Z]+\d*|[Α-Ωα-ωµℝℕℤℚℂ√]|[0-9]+(?:\.\d+)?(?:[eE][+-]?\d+)?|(?:<-|->|<=|>=|!=|[+\-*/]=|\*\*)|[(){}\[\],.:^_+\-*/=<>|′'²³·×−≤≥∈≈≠→←]/y
const pair:Record<string,string>={'(':')','{':'}','[':']'}
const mathChar=/^[Α-Ωα-ωµℝℕℤℚℂ√]$/
const identifier=/^[a-zA-Z]+\d*$/
const numeric=/^\d/
const isScript=(op:string)=>op==='_'||op==='^'||op==='**'

function texName(word:string){
  if(greek.has(word))return '\\'+(word==='eps'?'epsilon':word)+' '
  if(operators.has(word))return '\\operatorname{'+word+'}'
  if(identifier.test(word)&&word.length>1)return '\\mathrm{'+word+'}'
  return word
}

function readExpression(src:string,from:number,limit:number,formula:boolean){
  const stack:string[]=[]
  let prev='',tex='',end=from,save='',strong=false,command=false,variable=false
  for(let i=from;i<limit&&i-from<900;){
    token.lastIndex=i
    const match=token.exec(src)
    if(!match||token.lastIndex>limit)break
    const word=match[0],after=token.lastIndex
    let value=Object.hasOwn(symbols,word)?symbols[word]+' ':word
    const script=isScript(prev)
    if(/^[+\-*/]=$/.test(word)){
      strong=true
      value='\\mathrel{\\mathord{'+word[0]+'}\\mathord{=}}'
    }else if(word.startsWith('\\')){
      // Existing TeX commands keep their syntax, including command arguments.
      if(!/^\\[a-zA-Z]+$/.test(word)&&!command)break
      command=strong=true
      value=word+' '
    }else if(identifier.test(word)){
      if(word==='in'&&prev&&(stack.length||/^\s*[[{]/.test(src.slice(after,after+8))))strong=true
      else{
        const call=strong&&src[after]==='('
        const name=word.length===1||operators.has(word)||greek.has(word)||call
        const fieldName=formula&&(/^\s*[=_(<>]/.test(src.slice(after,after+6))||/^[A-Z][a-z0-9]?$/.test(word)||script||
          strong&&/^[+*/·×]$/.test(prev))
        if(!name&&!fieldName&&!(stack.length&&(formula||command||script)))break
        if(!stack.length&&prev&&identifier.test(prev)&&!operators.has(prev)&&!formula&&!command&&!/^[_^]/.test(src[after]))break
        if(operators.has(word)&&src[after]==='(')strong=true
        value=command&&stack.length?word:texName(word)
        variable=true
      }
    }else if(mathChar.test(word)){
      strong=variable=true
    }else if(numeric.test(word)){
      value=word.replace(/^(.+)[eE]([+-]?\d+)$/,'$1\\times 10^{$2}')
      if(value!==word)strong=variable=true
    }else if(Object.hasOwn(pair,word)){
      if(!stack.length&&!command&&prev!=='in'&&(
        /\s/.test(src[i-1])&&/[\w)\]]/.test(prev.at(-1)??'')||word==='['&&!formula
      ))break
      stack.push(pair[word])
    }else if(')]}'.includes(word)){
      if(stack.at(-1)!==word)break
      stack.pop()
    }else if(word===','||word===':'||word==='.'){
      if(!stack.length||word==='.')break
    }else if(word==='|'&&!formula)break
    else if(word==='**'&&!formula)break
    else if(isScript(word)||/[=²³·<>≤≥≈∈≠→←]/.test(word)||formula&&/[+*]/.test(word)
      ||word==='*'&&!/\s/.test(src[after]||'')&&!/\s/.test(src[i-1]))strong=true
    if(script&&word!=='{'&&word!=='('){
      if(word==='-'||word==='+'){
        const power=src.slice(after,limit).match(/^\d+(?:\.\d+)?/)
        if(!power)break
        value='{'+word+power[0]+'}'
        token.lastIndex+=power[0].length
      }else value='{'+value.trim()+'}'
    }
    tex+=value
    i=token.lastIndex
    const complete=identifier.test(word)&&word!=='in'||mathChar.test(word)&&word!=='√'||numeric.test(word)||
      /^[)\]}'′²³|]$/.test(word)||word.startsWith('\\')||script&&/^[+-]$/.test(word)
    if(!stack.length&&strong&&(variable||command)&&complete){
      end=i
      save=tex
    }
    if(/[ \t]/.test(src[i]||''))tex+=' '
    while(i<limit&&/[ \t]/.test(src[i]))i++
    prev=word
  }
  if(end===from||/[%\\]/.test(src[end]||'')||/^(?:\.[a-zA-Z]|,\d{3}\b|\/[\w.-]+\/)/.test(src.slice(end,end+80)))return
  if(!formula&&/^[\w.-]+\/[\w.-]+\//.test(src.slice(from,end)))return
  return {from,end,tex:save.trim().replace(/\|\|([^|]+)\|\|(\d+)\b/g,'\\lVert $1\\rVert_{$2}')}
}

export function nextExpression(src:string,pos:number,limit:number,formula:boolean){
  start.lastIndex=pos
  let match:RegExpExecArray|null
  while((match=start.exec(src))&&match.index<limit){
    const word=match[0],from=match.index
    // Stop before the next Markdown delimiter. Its own inline rule gets
    // first chance to consume escapes, code spans, links and explicit math.
    if(!/^[a-zA-Z0-9]|^\\[a-zA-Z]/.test(word)&&!mathChar.test(word))break
    const drive=word.startsWith('\\')&&/^[a-zA-Z]:$/.test(src.slice(Math.max(0,from-2),from))
    if(!drive&&!/[a-zA-Z0-9_./\\@?&]/.test(src[from-1]||'')){
      const expr=readExpression(src,from,limit,formula)
      if(expr)return expr
    }
    if(word.startsWith('\\'))break
  }
}
