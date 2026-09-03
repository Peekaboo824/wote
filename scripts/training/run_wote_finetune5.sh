# Define
export PYTHONPATH=/vepfs-mlp2/c20250505/240906016/jjy/WoTE_copy/

# Fix Ray socket path length issue
export RAY_TMPDIR=/tmp/ray_$(whoami)
mkdir -p $RAY_TMPDIR

export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="/vepfs-mlp2/c20250505/240906016/jjy/WoTE_copy/dataset/maps"
export NAVSIM_EXP_ROOT="/vepfs-mlp2/c20250505/240906016/jjy/WoTE_copy/exp"
export NAVSIM_DEVKIT_ROOT="/vepfs-mlp2/c20250505/240906016/jjy/WoTE_copy"
export OPENSCENE_DATA_ROOT="/vepfs-mlp2/c20250505/240906016/jjy/WoTE_copy/dataset"


CONFIG_NAME=default
CKPT=/vepfs-mlp2/c20250505/240906016/jjy/WoTE_copy/exp/WoTE/default/epoch=29-step=19950.ckpt

# training: 基于已有权重冷启动(finetune), 仅加载模型权重, 不恢复 optimizer/scheduler/epoch
# python ./navsim/planning/script/run_training.py \
# agent=WoTE_agent \
# agent.config._target_=navsim.agents.WoTE.configs.${CONFIG_NAME}.WoTEConfig \
# experiment_name=WoTE/${CONFIG_NAME}_finetune5 \
# scene_filter=navtrain \
# dataloader.params.batch_size=64 \
# dataloader.params.num_workers=8 \
# trainer.params.max_epochs=5 \
# +trainer.params.devices=2 \
# ++trainer.params.strategy=ddp_find_unused_parameters_true \
# 'agent.checkpoint_path="/vepfs-mlp2/c20250505/240906016/jjy/WoTE_copy/exp/WoTE/default/epoch=29-step=19950.ckpt"' \
# +agent.resume_from_checkpoint=true \
# +agent.config.max_epochs=5 \
# +agent.config.warmup_epochs=1 \
# +agent.config.min_lr=1e-6 \
# agent.lr=1e-5 \
# split=trainval

# evaluation (训练完成后再取消注释运行, 注意 experiment_name 与上面一致)
python ./navsim/planning/script/run_pdm_score.py \
agent=WoTE_agent \
'agent.checkpoint_path="/vepfs-mlp2/c20250505/240906016/jjy/WoTE_copy/exp/WoTE/default_finetune5/lightning_logs/version_1/checkpoints/epoch=4-step=3325.ckpt"' \
agent.config._target_=navsim.agents.WoTE.configs.${CONFIG_NAME}.WoTEConfig \
experiment_name=eval/WoTE/${CONFIG_NAME}_finetune5/ \
split=test \
scene_filter=navtest \
