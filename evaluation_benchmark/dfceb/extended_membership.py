"""Registry-driven FF-domain method plans, independent of directory availability."""
from pathlib import Path
from .io import read,bind
from .layer_protocol import canonical_method
from .protocol import validate_membership


def build_method_plan(roots,registry):
    pairs=read(Path(roots['ffpp'])/'test.json');ids={s for p in pairs for s in p};directions={a+'_'+b for a,b in pairs}|{b+'_'+a for a,b in pairs}
    methods=registry['methods'];names=[canonical_method(r['name']) for r in methods]
    if len(set(names))!=len(names):raise ValueError('Duplicate method aliases in registry')
    groups={s:'ff:'+':'.join(sorted(pair)) for pair in pairs for s in pair};units=[];report=[]
    for entry,display in zip(methods,names):
        path=Path(entry['index_file']);index=read(path)[entry['index_key']]
        real=[v['test'] for key,v in index.items() if key.endswith('_Real')];fake=[v['test'] for key,v in index.items() if key.endswith('_Fake')]
        if len(real)!=1 or len(fake)!=1 or set(real[0])!=ids:raise ValueError('Per-method REAL source pool must be verified, not assumed')
        fake_ids=set(fake[0]);binding=bind(path)
        for name in sorted(ids):units.append(dict(unit_id=f'df40_ff/REAL/{display}/{name}',dataset='df40_ff',method=display,label='REAL',root='ffpp',relative_path=f'original_sequences/youtube/c23/frames/{name}',group_id=groups[name],domain='ff',shared_real_id='ffpp/youtube/'+name,label_source='per-method Real index equals official FFPP Test',reference_index=binding))
        for name in sorted(directions):units.append(dict(unit_id=f'df40_ff/FAKE/{display}/{name}',dataset='df40_ff',method=display,label='FAKE',root=entry['root'],relative_path=entry['relative_prefix'].rstrip('/')+'/'+name,group_id=groups[name.split('_')[0]],domain='ff',official_index_contains_id=name in fake_ids,index_member_missing=name not in fake_ids,label_source='official method Fake Test index' if name in fake_ids else 'expected paired protocol slot, unverified/unavailable index member; never inferred from an arbitrary image',reference_index=binding))
        report.append(dict(method=display,index=binding,shared_real_reference_count=len(ids),expected_fake_pairs=len(directions),indexed_fake_test=len(fake_ids),excluded_non_test_pair_ids=sorted(fake_ids-directions),missing_expected_ids=sorted(directions-fake_ids)))
    validate_membership(units,'cross_method');return units,report
