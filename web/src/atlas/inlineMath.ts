// Older method cards use bare parentheses around inline TeX. Only annotate
// balanced, command-bearing expressions in prose. Keep the source intact.
export function methodDisplay(source:string){
 let closing=''
 return source.split('\n').map(line=>{
  const text=line.trim()
  if(closing){
   if(text.endsWith(closing))closing=''
   return line
  }
  const fence=text.match(/^(~{3,}|\x60{3,})/)?.[0]
  const env=text.match(/^\\begin\{([^}]+)\}/)?.[1]
  const end=fence||(env?'\\end{'+env+'}':text.startsWith('\\[')?'\\]':text.startsWith('$$')?'$$':'')
  if(end){
   if(fence||text===end||!text.endsWith(end))closing=end
   return line
  }
  if(/^(?: {4}|\t)|[\x60$]|\\[()[\]]|\]\(/.test(line)||!line.includes('\\'))return line
  let depth=0,start=0,last=0,out=''
  for(let i=0;i<line.length;i++){
   if(line[i]==='('&&depth++===0)start=i
   if(line[i]!==')')continue
   if(--depth<0)return line
   if(depth)continue
   const expression=line.slice(start,i+1)
   if(/\\[a-zA-Z]{2,}/.test(expression)&&!/[^\x20-\x7e]|[<>]|[A-Za-z]:\\/.test(expression)){
    out+=line.slice(last,start)+'\\('+expression+'\\)'
    last=i+1
   }
  }
  return depth?line:out+line.slice(last)
 }).join('\n')
}
