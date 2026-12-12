## Step 1 – Reproduction (LIBERO-Goal, 50 trials/task)
MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false python experiments/robot/libero/run_libero_eval.py \
  --use_proprio True --num_images_in_input 2 --use_film False \
  --pretrained_checkpoint outputs/LIBERO-Goal --task_suite_name libero_goal \
  --use_pro_version False --num_trials_per_task 50
