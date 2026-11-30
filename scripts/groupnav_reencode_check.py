#!/usr/bin/env python3
"""
Compare a LightNav server's answers with a ROS replay of the same frames.

Sends each recorded episode's frames, decoded and re-encoded at JPEG q90 exactly
as the groupnav backend does, straight to a LightNav server (no ROS), and
compares every step with
  (a) the recorded run (steps.jsonl raw: the evaluation's own server), and
  (b) the ROS replay of the same frames (groupnav_replay.py report).
Both this client and the ROS replay re-encode, so (b) compares like with like.

Uses:
* attribution: same server as the replay -> (b) = 100 % means the ROS path adds
  nothing beyond the re-encode (2026-11-30: 1080/1080);
* quantization check: point --url at an int8 server; (b) then measures what the
  quantization changes against the bf16 model on identical inputs.

    python3 scripts/groupnav_reencode_check.py <replay report.json> <episodes dir> \
        [--url ws://127.0.0.1:8053] [--out result.json]
"""

import argparse
import base64
import glob
import io
import json
import os
import statistics

from PIL import Image
from websockets.sync.client import connect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('report')
    ap.add_argument('frames')
    ap.add_argument('--url', default='ws://127.0.0.1:8053')
    ap.add_argument('--out')
    a = ap.parse_args()
    ros = {e['episode']: e['steps'] for e in json.load(open(a.report))['episodes']}
    rows, per_ep = [], []
    for d in sorted(glob.glob(f'{a.frames}/*')):
        name = os.path.basename(d)
        if name not in ros:
            continue
        meta = json.load(open(f'{d}/meta.json'))
        steps = [json.loads(line) for line in open(f'{d}/steps.jsonl')]
        ws = connect(a.url, max_size=64 << 20, open_timeout=60)
        for m in ({'action': 'login', 'data': {'clientId': 'reencode_check'}},
                  {'action': 'reset', 'data': {}}):
            ws.send(json.dumps(m))
            ws.recv()
        ep_rows = []
        for k, r in enumerate(ros[name]):
            img = Image.open(f'{d}/rgb/{k:04d}.jpg').convert('RGB')
            buf = io.BytesIO()
            img.save(buf, format='JPEG', quality=90)
            ws.send(json.dumps({'action': 'next', 'data': {
                'seq': k, 'image': base64.b64encode(buf.getvalue()).decode(),
                'instruction': meta['instruction']}}))
            data = json.loads(ws.recv(timeout=120))['data']
            acts = (data.get('actions') or {}).get('actions') or [[0.0, 0.0, 0.0]]
            ep_rows.append(dict(
                k=k, raw=data.get('raw_text'), raw_rec=steps[k].get('raw'), raw_ros=r['raw'],
                stop=bool(data.get('stop')), stop_ros=bool(r['stop']),
                wp=acts[0], wp_ros=r['wp'], server_ms=data.get('latency_ms')))
        ws.close()
        first = lambda key: next((x['k'] for x in ep_rows if x[key]), None)  # noqa: E731
        per_ep.append(dict(episode=name, steps=len(ep_rows),
                           same_ros=sum(x['raw'] == x['raw_ros'] for x in ep_rows),
                           first_stop=first('stop'), first_stop_ros=first('stop_ros')))
        print(json.dumps(per_ep[-1]), flush=True)
        rows += ep_rows
    n = len(rows)
    dx = [abs(x['wp'][0] - x['wp_ros'][0]) for x in rows]
    dyaw = [abs(x['wp'][2] - x['wp_ros'][2]) for x in rows]   # both metric (replay wp = trajectory * scales)
    summary = dict(
        url=a.url, episodes=len(per_ep), steps=n,
        raw_equal_recorded=sum(x['raw'] == x['raw_rec'] for x in rows),
        raw_equal_ros=sum(x['raw'] == x['raw_ros'] for x in rows),
        action_tokens_equal_ros=sum((x['raw'] or '').split('>', 2)[-1] == (x['raw_ros'] or '').split('>', 2)[-1]
                                    for x in rows),
        stop_flag_equal_ros=sum(x['stop'] == x['stop_ros'] for x in rows),
        first_stop_equal=sum(e['first_stop'] == e['first_stop_ros'] for e in per_ep),
        wp_fwd_absdiff_mean_m=round(statistics.mean(dx), 4), wp_fwd_absdiff_max_m=round(max(dx), 3),
        wp_yaw_absdiff_mean_rad=round(statistics.mean(dyaw), 4), wp_yaw_absdiff_max_rad=round(max(dyaw), 3),
        server_ms_median=round(statistics.median(x['server_ms'] for x in rows if x['server_ms']), 1),
    )
    print('SUMMARY', json.dumps(summary), flush=True)
    if a.out:
        json.dump(dict(summary=summary, episodes=per_ep, steps=rows), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
