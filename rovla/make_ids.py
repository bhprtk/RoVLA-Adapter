import json, csv
c = json.load(open('/workspace/LIBERO-plus/libero/libero/benchmark/task_classification.json'))['libero_goal']
cats = ['Camera Viewpoints', 'Light Conditions', 'Background Textures', 'Sensor Noise']
D = '/workspace/liberoplus_ids/'
with open(D + 'goal_classification.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['task_index', 'name', 'category', 'difficulty'])
    for x in c: w.writerow([x['id'] - 1, x['name'], x['category'], x['difficulty_level']])
ids = [x['id'] - 1 for x in c if x['category'] in cats]
open(D + 'visual_all.txt', 'w').write('\n'.join(map(str, ids)))
for k in range(3):
    open(D + f'visual_shard{k}.txt', 'w').write('\n'.join(map(str, ids[k::3])))
smoke = []
for cat in cats:
    smoke += [x['id'] - 1 for x in c if x['category'] == cat][:2]
open(D + 'smoke.txt', 'w').write('\n'.join(map(str, smoke)))
print('visual tasks:', len(ids), '| shards:', [len(ids[k::3]) for k in range(3)], '| smoke:', smoke)
