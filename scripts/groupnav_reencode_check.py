#!/usr/bin/env python3
"""
Attribute replay differences: is it ROS or the extra JPEG pass?

Sends recorded episode frames, decoded and re-encoded at JPEG q90 exactly as the groupnav
backend does, straight to the LightNav server (no ROS), and counts how often the raw tokens equal
(a) the recorded run and (b) the ROS replay of the same frames. (b) = 100 % means the ROS path
adds nothing beyond the re-encode.

    python3 scripts/groupnav_reencode_check.py <replay report.json> <episodes dir>
"""

import base64, glob, io, json, sys
from PIL import Image
from websockets.sync.client import connect
REPORT, FRAMES = sys.argv[1], sys.argv[2]
ros = {e['episode']: e['steps'] for e in json.load(open(REPORT))['episodes']}
tot = same_ref = same_ros = 0
for d in sorted(glob.glob(f'{FRAMES}/*')):
    name = d.split('/')[-1]
    meta = json.load(open(f'{d}/meta.json')); steps = [json.loads(l) for l in open(f'{d}/steps.jsonl')]
    ws = connect('ws://127.0.0.1:8053', max_size=64 << 20)
    for m in ({'action': 'login', 'data': {'clientId': 'reencode_check'}}, {'action': 'reset', 'data': {}}):
        ws.send(json.dumps(m)); ws.recv()
    for k, r in enumerate(ros[name]):
        img = Image.open(f'{d}/rgb/{k:04d}.jpg').convert('RGB')
        buf = io.BytesIO(); img.save(buf, format='JPEG', quality=90)
        ws.send(json.dumps({'action': 'next', 'data': {'seq': k, 'image': base64.b64encode(buf.getvalue()).decode(), 'instruction': meta['instruction']}}))
        raw = json.loads(ws.recv())['data'].get('raw_text')
        tot += 1; same_ref += raw == steps[k]['raw']; same_ros += raw == r['raw']
    ws.close()
    print(name, tot, same_ref, same_ros, flush=True)
print(f'steps {tot}: re-encoded client == direct run {same_ref} ({100*same_ref/tot:.1f}%), == ROS replay {same_ros} ({100*same_ros/tot:.1f}%)')
