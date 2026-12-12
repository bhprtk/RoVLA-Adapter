p = '/workspace/VLA-Adapter/experiments/robot/libero/run_libero_eval.py'
s = open(p).read()
if 'task_ids_file' in s:
    print('already patched'); raise SystemExit
s = s.replace(
    '    num_trials_per_task: int = 50                    # Number of rollouts per task\n',
    '    num_trials_per_task: int = 50                    # Number of rollouts per task\n'
    '    task_ids_file: str = ""                          # [RoVLA] optional file of task indices to run\n'
    '    results_csv: str = ""                            # [RoVLA] optional per-episode results CSV\n')
s = s.replace(
    '    for task_id in tqdm.tqdm(range(num_tasks)):\n        total_episodes, total_successes = run_task(',
    '    task_ids = list(range(num_tasks))\n'
    '    if cfg.task_ids_file:\n'
    '        task_ids = [int(l) for l in open(cfg.task_ids_file).read().split()]\n'
    '    for task_id in tqdm.tqdm(task_ids):\n'
    '        prev_eps, prev_succ = total_episodes, total_successes\n'
    '        total_episodes, total_successes = run_task(')
s = s.replace(
    '            cfg.save_version\n        )\n\n    # Calculate final success rate',
    '            cfg.save_version\n        )\n'
    '        if cfg.results_csv:\n'
    '            with open(cfg.results_csv, "a") as f:\n'
    '                f.write(f"{task_id},{total_episodes - prev_eps},{total_successes - prev_succ}\\n")\n\n'
    '    # Calculate final success rate')
open(p, 'w').write(s)
print('patched:', s.count('[RoVLA]') == 2 and 'prev_eps' in s and 'results_csv, "a"' in s)
