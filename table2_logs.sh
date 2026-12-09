set -euo pipefail
mkdir -p outputs/table2

for task in \
  coco-qa visual-genome vqa-v2 a-okvqa st-vqa ok-vqa tally-qa \
  paragraph-caption vqa-e fsvqa coco-caption-previous
do
  extra_overrides=()
  extra_overrides+=(
    data.split_val=true
    early_stop=true
    checkpoint=./checkpoints/mindllm-base.ckpt
    lr=1e-4
    data.batch_size=1
    trainer.accumulate_grad_batches=48
    trainer.logger=false
    "+trainer.default_root_dir=outputs/table2/$task"
  )

  if [[ "$task" == "a-okvqa" ]]; then
    extra_overrides+=(lr=5e-4)
  fi

  if [[ "$task" == "coco-caption-previous" ]]; then
    extra_overrides+=(data.group_by_coco=false)
  fi

  python main.py \
    "data.task=$task" \
    "${extra_overrides[@]}" \
    2>&1 | tee "outputs/table2/$task.log"
done