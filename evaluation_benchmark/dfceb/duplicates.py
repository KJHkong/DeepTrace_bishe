"""Content-equivalence grouping without relabeling or silently changing membership."""
import collections,hashlib,json


def annotate_equivalence(units):
    rows=[dict(row) for row in units]
    signatures=collections.defaultdict(list)
    parent={row.get('group_id') or row['unit_id']:row.get('group_id') or row['unit_id'] for row in rows}
    def find(key):
        while parent[key]!=key:
            parent[key]=parent[parent[key]];key=parent[key]
        return key
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    for row in rows:
        row['unique_content_representative']=True
        if row['status']!='VALID':continue
        values=[(f['width'],f['height'],f['pixel_sha256']) for f in row['frames']]
        signature=hashlib.sha256(json.dumps(values,separators=(',',':')).encode()).hexdigest()
        row['decoded_selected_sequence_sha256']=signature
        signatures[signature].append(row)
    duplicates=[]
    for signature,group in signatures.items():
        if len(group)<2:continue
        if len({row['label'] for row in group})>1:
            raise ValueError('Mixed-label identical selected sequence; investigate before release')
        first=group[0].get('group_id') or group[0]['unit_id']
        slices=collections.defaultdict(list)
        for row in group:
            union(first,row.get('group_id') or row['unit_id'])
            slices[(row['dataset'],row.get('method') if row['dataset']=='df40_ff' else None)].append(row)
        for same_slice in slices.values():
            ordered=sorted(same_slice,key=lambda row:row['unit_id'])
            for duplicate in ordered[1:]:
                duplicate['unique_content_representative']=False
                duplicate['duplicate_representative_unit_id']=ordered[0]['unit_id']
        duplicates.append(dict(signature=signature,units=[r['unit_id'] for r in group],label=group[0]['label']))
    for row in rows:
        original=row.get('group_id') or row['unit_id'];row['original_group_id']=original;row['group_id']=find(original)
    return rows,dict(equivalence='shape-bound RGB hashes, ordered selected frames only; not raw-video/identity proof',duplicate_groups=duplicates,mixed_label_groups=0,nonrepresentative_within_slice=sum(not r['unique_content_representative'] for r in rows),publisher_membership_preserved=True)
