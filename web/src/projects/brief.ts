// Long model summaries sometimes arrive as one unformatted paragraph.
// Preserve the original Markdown and delimited math when already structured.
export function briefText(text:string){
 if(text.length<135||/[\n$\x60\\]|!\[|\]\(|\*\*|^[-#>]/.test(text))return text
 const pieces=text.split(/(?<=。)(?=[^\s”」）])|(?<=[.!?])\s+(?=[A-Z])/u)
 if(pieces.length<2)return text
 const heading=/^(?:[\p{Script=Han}]{2,9}：|[A-Z][a-zA-Z -]{1,22}:)(?=\s|\p{Script=Han})/u
 const paragraphs:string[]=[]
 for(const part of pieces){
  const last=paragraphs.at(-1)
  if(!last||heading.test(part)||last.length>=90)paragraphs.push(part)
  else paragraphs[paragraphs.length-1]+=(last.endsWith('。')?'':' ')+part
 }
 return paragraphs.map(value=>value.replace(heading,'**$&** ')).join('\n\n')
}
