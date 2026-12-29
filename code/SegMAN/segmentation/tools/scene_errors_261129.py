"""Aggregate the published SegMAN checkpoint's official validation errors by scene condition and class."""
import csv
import json
from collections import Counter, defaultdict

from dino_maritime_261129 import PARENT, ROOT, RUN
from train_maritime_261129 import write_json


def main():
    root = ROOT/'val'
    scene = json.loads((root/'image_annotations.json').read_text())['annotations']
    classes = {o['id']:o['name'] for o in json.loads((root/'panoptic_annotations.json').read_text())['categories']}
    with (PARENT.parent/'frames_20261128.csv').open() as f:
        rows = {o['image']:o for o in csv.DictReader(f)}
    tagged = defaultdict(Counter)
    for a in scene:
        name = a['file_name'].rsplit('.',1)[0]
        labels = a['labels']
        tags = [f"{key}/{labels[key]}" for key in ('lighting','waves','reflections','scene_type')]
        tags.extend('special/'+k for k,v in labels['special'].items() if v)
        for key in tags:
            tagged[key]['frames'] += 1
            for t in ['TP','FP','FN']:
                tagged[key][t] += int(rows[name][t])
    segments = json.loads((PARENT.parent/'segments_20261128.json').read_text())
    by_class = defaultdict(Counter)
    for frame in segments.get('frames',[]) if isinstance(segments,dict) else segments:
        for o in frame['segment_data']:
            if o['type'] in ('TP','FN'):
                by_class[classes[o['category_id']]][o['type']] += 1
    assert sum(v['FN'] for v in by_class.values()) == sum(int(v['FN']) for v in rows.values())
    write_json(RUN/'conditions_261129.json',dict(official_val_frames=len(rows),categories=by_class,conditions=tagged))
    print('categories',dict(by_class))
    print('conditions',{k:v for k,v in tagged.items() if k in ['special/glitter','reflections/heavy','special/wakes','special/fog','lighting/night_like','waves/rough']})


if __name__=='__main__':
    main()
