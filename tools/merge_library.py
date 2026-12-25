"""Combine reviewed research additions with a read-only local catalog in a new directory."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import yaml
from autorerep.knowledge import KnowledgeBase


def rows(root, kind):
    path = root / 'catalog' / f'{kind}.jsonl'
    return [json.loads(line) for line in path.read_text('utf-8-sig').splitlines() if line.strip()]


def merge(base, additions, target):
    base, additions, target = (Path(p).resolve() for p in (base, additions, target))
    if target.exists():
        raise ValueError('请选择新的输出目录，以保留现有知识库。')
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        work = Path(temp) / 'combined'
        for folder in ['catalog', 'config', 'papers', 'methods']:
            (work / folder).mkdir(parents=True)
        taxonomy = {}
        for root in [base, additions]:
            src = root / 'config/taxonomy.yaml'
            if not src.exists():
                continue
            groups = yaml.safe_load(src.read_text('utf-8-sig'))
            for group in ['method_families', 'paper_domains']:
                for item in groups.get(group, []):
                    sections = taxonomy.setdefault(group, {})
                    if sections.setdefault(item['id'], item['name']) != item['name']:
                        raise ValueError(f"分类名称冲突 {item['id']}")
        data = {k: [dict(id=i, name=v) for i,v in names.items()] for k,names in taxonomy.items()}
        (work/'config/taxonomy.yaml').write_text(yaml.safe_dump(data, allow_unicode=True), encoding='utf8')
        for kind in ['papers', 'methods', 'sources', 'relations']:
            seen = set()
            with (work/'catalog'/f'{kind}.jsonl').open('w',encoding='utf8') as handle:
                for source in [base, additions]:
                    if source == additions and kind == 'methods' and not (source/'catalog/methods.jsonl').exists():
                        continue
                    for item in rows(source, kind):
                        identifier = item['id']
                        if identifier in seen:
                            raise ValueError('编号重复 ' + identifier)
                        seen.add(identifier)
                        if kind in ('papers','methods'):
                            field = 'analysis_path' if kind=='papers' else 'card_path'
                            src = (source/item[field]).resolve()
                            dest = (work/kind/f'{identifier}.md').resolve()
                            if not (src.is_relative_to(source) and src.suffix=='.md' and dest.parent==work/kind):
                                raise ValueError('卡片路径不在目录中')
                            dest.write_bytes(src.read_bytes())
                            item[field]=dest.relative_to(work).as_posix()
                        if kind=='sources':
                            item={k:item[k] for k in ('id','paper_id','source_url','landing_url','version','oa_status','page_count') if k in item}
                        handle.write(json.dumps(item,ensure_ascii=False)+'\n')
        stats = KnowledgeBase(work).stats()
        work.rename(target)
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base')
    parser.add_argument('additions')
    parser.add_argument('target')
    print(merge(**vars(parser.parse_args())))
