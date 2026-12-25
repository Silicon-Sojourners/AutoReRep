import type {Trial} from './model'

export function independentFile(trial:Pick<Trial,'id'|'files'>,version?:number){
 if(!version||!/^E\d+$/.test(trial.id))return
 const name=trial.id+'.v'+version+'.independent.py'
 return trial.files?.find(file=>file===name)
}

// Lex for presentation only. The source is always rendered as text nodes.
export function pythonLines(source:string) {
 const pattern=/(#[^\n]*)|((?:[rfub]{1,2})?(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'))|(\b(?:def|import|from|in|for|as|return|if|else|elif|while|class|pass|try|except|with|True|False|None|and|or|is|not|break|continue|raise|lambda)\b)|(\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)|([A-Za-z_]\w*(?=\())/g
 return source.split(/\r?\n/).map(line=>{
   const pieces:{text:string,kind:string}[]=[]
   let start=0
   for(const match of line.matchAll(pattern)){
    if(start<match.index!)pieces.push({text:line.slice(start,match.index),kind:''})
    const type=match.slice(1).findIndex(Boolean)
    pieces.push({text:match[0],kind:['comment','literal','keyword','number','call'][type]})
    start=match.index!+match[0].length
   }
   if(start<line.length)pieces.push({text:line.slice(start),kind:''})
   return pieces
 })
}
