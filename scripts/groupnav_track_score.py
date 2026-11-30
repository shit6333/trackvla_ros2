#!/usr/bin/env python3
"""
Score closed-loop tracking rollouts on groupfpv_track_v1 episodes, EVT style.

Rules follow groupnav/isaac_track/make_track.py evt_score() (EVT-Bench rules as
used to accept the expert episodes):
  Collision  robot-target distance < 0.5 m (ends the episode)
  following  d <= 3.0 m and target "visible"
  Lost       not following and d > 4.0 m for more than 2 s (ends the episode)
  success    Normal (no collision / lost), the target arrived (track.arrived_s
             set), and at the episode's end (end_s: arrival + settle tail, the
             expert episode's last row) 1.0 <= d <= 3.0 m and target visible
  TR         following steps / evaluated steps
Differences from evt_score [our choice]:
  * rows are the policy's 4 Hz steps (Lost after > 8 steps = 2 s), not 10 Hz;
  * "visible" = the target centre is inside the camera's horizontal FOV
    (episode robot.hfov_deg); no occlusion test, so it is an upper bound;
  * rollouts run to --horizon; success is read at the step nearest end_s,
    the time evt_score's `last` row has in the expert episode, and Collision
    / Lost are only checked up to end_s.

Pure Python (the host has no numpy).

    python3 scripts/groupnav_track_score.py <eval run dir> <episodes dir> [--out FILE]
"""

import argparse
import json
import math
import os

COLLIDE_M, FOLLOW_M, LOST_M, LOST_S = 0.5, 3.0, 4.0, 2.0
SUCCESS_BAND = (1.0, 3.0)
PEOPLE_FPS = 30.0


def score(run_ep, ep):
    steps = [json.loads(line) for line in open(f'{run_ep}/steps.jsonl')]
    member = ep['groups'][ep['target_group']]['members'][0]
    txy = member['track']['xy']
    half = math.radians(ep['robot']['hfov_deg']) / 2
    dt = steps[1]['t'] - steps[0]['t'] if len(steps) > 1 else 0.25
    lost_steps = int(round(LOST_S / dt))
    arrived = ep['track'].get('arrived_s')
    end_s = float(ep['end_s'])
    rows = []
    for s in steps:
        if s['t'] > end_s + 1e-6:
            break
        i = min(int(round(s['t'] * PEOPLE_FPS)), len(txy) - 1)
        dx, dy = txy[i][0] - s['x'], txy[i][1] - s['y']
        d = math.hypot(dx, dy)
        bearing = math.atan2(dy, dx) - math.radians(s['yaw_deg'])
        bearing = (bearing + math.pi) % (2 * math.pi) - math.pi
        rows.append(dict(t=s['t'], d=d, vis=abs(bearing) <= half, stop=bool(s.get('stop')),
                         blocked=bool(s.get('blocked'))))
    status, follow, lost_cnt, n = 'Normal', 0, 0, 0
    for r in rows:
        n += 1
        if r['d'] < COLLIDE_M:
            status = 'Collision'
            break
        f = r['d'] <= FOLLOW_M and r['vis']
        follow += f
        if f:
            lost_cnt = 0
        elif r['d'] > LOST_M:
            lost_cnt += 1
            if lost_cnt > lost_steps:
                status = 'Lost'
                break
    evaluated = rows[:n]
    at = evaluated[-1]
    if arrived is None or abs(at['t'] - end_s) > dt:
        at = None                           # no arrival, or the rollout ended early
    success = (status == 'Normal' and at is not None
               and SUCCESS_BAND[0] <= at['d'] <= SUCCESS_BAND[1] and at['vis'])
    ds = sorted(r['d'] for r in evaluated)
    return dict(
        episode=os.path.basename(run_ep), mode=ep['track']['mode'], instruction=ep['prompt']['text'],
        status=status, success=bool(success), tr=round(follow / max(n, 1), 3),
        d_p50=round(ds[len(ds) // 2], 2), d_min=round(ds[0], 2),
        d_at_end=round(at['d'], 2) if at else None, steps=n,
        model_stops=sum(r['stop'] for r in evaluated), blocked=sum(r['blocked'] for r in evaluated),
        expert=dict((k, ep['qc'].get(k)) for k in ('status', 'success', 'tr', 'd_p50', 'd_min')),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('episodes_dir')
    ap.add_argument('--out')
    a = ap.parse_args()
    out = []
    for name in sorted(os.listdir(a.run_dir)):
        d = os.path.join(a.run_dir, name)
        if not os.path.isfile(f'{d}/meta.json'):
            continue
        ep = json.load(open(f'{a.episodes_dir}/{name}.json'))
        r = score(d, ep)
        out.append(r)
        print(json.dumps(r), flush=True)
    n = len(out)
    if n:
        summary = dict(n=n, SR=round(100 * sum(r['success'] for r in out) / n, 1),
                       TR=round(100 * sum(r['tr'] for r in out) / n, 1),
                       CR=round(100 * sum(r['status'] == 'Collision' for r in out) / n, 1),
                       lost=round(100 * sum(r['status'] == 'Lost' for r in out) / n, 1))
        print('SUMMARY', json.dumps(summary))
        if a.out:
            json.dump(dict(summary=summary, episodes=out), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
