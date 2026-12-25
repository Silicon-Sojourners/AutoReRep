export interface Change {path:string,kind:'add'|'edit'|'delete',add:number,remove:number,lines:string[]}
export function splitDiff(text:string){
  const changes:Change[]=[]
  const lines=text.replace(/\n$/,'').split('\n')
  let current:Change|undefined
  for(let i=0;i<lines.length;i++){
    const line=lines[i]
    if(/^--- (a\/|\/dev\/null$)/.test(line)&&/^\+\+\+ (b\/|\/dev\/null$)/.test(lines[i+1])&&/^@@ /.test(lines[i+2])){
      const before=line.slice(4),after=lines[++i].slice(4)
      const kind=before==='/dev/null'?'add':after==='/dev/null'?'delete':'edit'
      current={kind,path:(kind==='delete'?before:after).slice(2),add:0,remove:0,lines:[]}
      changes.push(current)
    }else if(current){
      current.lines.push(line)
      if(line.startsWith('+'))current.add++
      else if(line.startsWith('-'))current.remove++
    }
  }
  return changes
}
export function visibleFile(files:string[],selected:string){
  if(selected&&files.includes(selected))return selected
  return files.find(p=>/^readme(\.md|\.rst|\.txt)?$/i.test(p))??files.find(p=>p.endsWith('.py'))??files[0]??''
}
export interface FileNode {title:string,key:string,isLeaf:boolean,children?:FileNode[]}
export function fileTree(files:string[]){
  const roots:FileNode[]=[],dirs=new Map<string,FileNode[]>()
  for(const path of files){
    const segments=path.split('/')
    let parent=roots,key=''
    for(const title of segments.slice(0,-1)){
      key+=title+'/'
      if(!dirs.has(key)){
        const children:FileNode[]=[]
        parent.push({title,key,isLeaf:false,children})
        dirs.set(key,children)
      }
      parent=dirs.get(key)!
    }
    parent.push({title:segments.at(-1)!,key:path,isLeaf:true})
  }
  for(const group of [roots,...dirs.values()]){
    group.sort((a,b)=>Number(a.isLeaf)-Number(b.isLeaf)||a.title.localeCompare(b.title))
  }
  return {roots,folders:Array.from(dirs.keys())}
}
