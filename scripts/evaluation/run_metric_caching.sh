SPLIT=test
# SPLIT=trainval

# Fix Ray socket path length issue
export RAY_TMPDIR=/tmp/ray_$(whoami)
mkdir -p $RAY_TMPDIR

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_metric_caching.py \
split=$SPLIT \
worker.threads_per_node=64 \
cache.cache_path='/vepfs-mlp2/c20250505/240906016/jjy/WoTE/exp/metric_cache' \
scene_filter.frame_interval=1 \
