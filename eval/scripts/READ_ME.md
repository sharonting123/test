# 在运行前指定模型

export MODEL=qwen3-8b-instruct
bash /mnt/workspace/AIprojects/codes/eval/scripts/run_eval_seed42.sh

# 脚本默认会先跑 benchmark 并自动合并进报告；
# 如需跳过：
# export SKIP_BENCHMARK=1