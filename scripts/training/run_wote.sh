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

# training
# python ./navsim/planning/script/run_training.py \
# agent=WoTE_agent \
# agent.config._target_=navsim.agents.WoTE.configs.${CONFIG_NAME}.WoTEConfig \
# experiment_name=WoTE/${CONFIG_NAME} \
# scene_filter=navtrain \
# dataloader.params.batch_size=64 \
# dataloader.params.num_workers=8 \
# trainer.params.max_epochs=50 \
# +trainer.params.devices=2 \
# ++trainer.params.strategy=ddp_find_unused_parameters_true \
# ++trainer.params.gradient_clip_val=1.0 \
# ++trainer.params.gradient_clip_algorithm=norm \
# # ++trainer.params.precision=32 \
# # ++trainer.params.detect_anomaly=true \
# split=trainval

# evaluation (训练完成后再取消注释运行)
python ./navsim/planning/script/run_pdm_score.py \
agent=WoTE_agent \
'agent.checkpoint_path="/vepfs-mlp2/c20250505/240906016/jjy/WoTE_copy/exp/WoTE/default/lightning_logs/version_13/checkpoints/epoch=epoch=029-step=step=19950.ckpt"' \
agent.config._target_=navsim.agents.WoTE.configs.${CONFIG_NAME}.WoTEConfig \
experiment_name=eval/WoTE/${CONFIG_NAME}/ \
split=test \
scene_filter=navtest \
