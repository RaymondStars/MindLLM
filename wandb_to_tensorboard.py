import os
import sys
import glob
import json
from tensorboardX import SummaryWriter
from wandb.sdk.internal.datastore import DataStore
from wandb.proto import wandb_internal_pb2

def convert_wandb_binary_to_tb(run_dir, tb_log_dir):
    # Find the .wandb file directly
    wandb_files = [
        f for f in glob.glob(os.path.join(run_dir, "*.wandb"))
        if not f.endswith(".synced")
    ]
    if not wandb_files:
        print(f"❌ No .wandb file found in {run_dir}")
        return

    wandb_path = wandb_files[0]
    print(f"📂 Reading: {wandb_path}")

    os.makedirs(tb_log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_log_dir)

    ds = DataStore()
    ds.open_for_scan(wandb_path)

    step_count = 0
    metric_count = 0
    logged_keys = set()

    while True:
        try:
            # scan_data() is the official method that returns raw protobuf bytes
            data = ds.scan_data()
        except Exception as e:
            print(f"⚠️ Reached truncated/unflushed end of log ({type(e).__name__}: {e}). Stopping scan cleanly.")
            break

        if data is None:
            break

        record = wandb_internal_pb2.Record()
        try:
            record.ParseFromString(data)
        except Exception:
            continue

        if record.WhichOneof("record_type") == "history":
            history = record.history
            step = history.step.num

            # Also check if _step is inside the items
            for item in history.item:
                if item.key == "_step" and item.value_json:
                    try:
                        step = int(json.loads(item.value_json))
                    except Exception:
                        pass

            for item in history.item:
                key = item.key
                if key.startswith("_"):
                    continue

                if item.value_json:
                    try:
                        v = json.loads(item.value_json)
                        if isinstance(v, (int, float)):
                            writer.add_scalar(key, float(v), step)
                            metric_count += 1
                            logged_keys.add(key)
                    except Exception:
                        pass

            step_count += 1

    # Fallback: Also check wandb-summary.json if the run was very short
    summary_path = os.path.join(run_dir, "files", "wandb-summary.json")
    if os.path.exists(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
            step = summary.get("_step", step_count)
            for k, v in summary.items():
                if not k.startswith("_") and isinstance(v, (int, float)):
                    writer.add_scalar(f"summary/{k}", float(v), step)
                    logged_keys.add(f"summary/{k}")
        except Exception:
            pass

    writer.close()
    print(f"✅ Done! Converted {metric_count} data points across {step_count} history steps.")
    print(f"📊 Metrics written: {sorted(list(logged_keys))}")
    print(f"📁 Saved to: {tb_log_dir}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python wandb_to_tensorboard.py <path_to_offline_run_folder>")
        sys.exit(1)

    offline_folder = sys.argv
    run_name = os.path.basename(os.path.normpath(offline_folder))
    target_tb_dir = os.path.join("./outputs/tensorboard_logs", run_name)
    convert_wandb_binary_to_tb(offline_folder, target_tb_dir)
