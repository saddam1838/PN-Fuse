"""
YOLOv5 Downstream Detection - Synopsis §6.17
Trains YOLOv5 on:
  - Original IR images
  - Original VIS images
  - SFDFuse-fused images
  - PN-Fuse-fused images
Reports mAP@0.5 for each.
"""
import os, sys, json, shutil, random
from ultralytics import YOLO
import yaml

# M3FD classes
CLASSES = ['People', 'Car', 'Bus', 'Motorcycle', 'Lamp', 'Truck']
NC = len(CLASSES)

# Paths
M3FD_BASE = "/workspace/Thesis/DataSets/M3FD_Detection"
IR_DIR = f"{M3FD_BASE}/Ir"
VIS_DIR = f"{M3FD_BASE}/Vis"
LABELS_DIR = f"{M3FD_BASE}/YOLO_Labels"
RESULTS_DIR = "/workspace/Thesis/Code/PN-Fuse/Results/detection"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Image sources for comparison
IMAGE_SOURCES = {
    'IR': IR_DIR,
    'VIS': VIS_DIR,
    'SFDFuse': f"{M3FD_BASE}/Fused_sdfuse",
    'PNFuse': f"{M3FD_BASE}/Fused_pnfuse",
}


def prepare_yolo_dataset(image_source_name, image_dir, output_base, train_ratio=0.8, val_ratio=0.1):
    """Prepare YOLO dataset with 80/10/10 train/val/test split"""
    dataset_dir = f"{output_base}/{image_source_name}"
    os.makedirs(f"{dataset_dir}/images/train", exist_ok=True)
    os.makedirs(f"{dataset_dir}/images/val", exist_ok=True)
    os.makedirs(f"{dataset_dir}/images/test", exist_ok=True)
    os.makedirs(f"{dataset_dir}/labels/train", exist_ok=True)
    os.makedirs(f"{dataset_dir}/labels/val", exist_ok=True)
    os.makedirs(f"{dataset_dir}/labels/test", exist_ok=True)
    
    # Get all image files
    img_extensions = ('.png', '.jpg', '.jpeg', '.bmp')
    all_images = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(img_extensions)])
    
    # Filter: only keep images that have corresponding labels
    valid_images = []
    for img_name in all_images:
        base_name = os.path.splitext(img_name)[0]
        label_path = os.path.join(LABELS_DIR, f"{base_name}.txt")
        if os.path.exists(label_path) and os.path.getsize(label_path) > 0:
            valid_images.append(img_name)
    
    print(f"📊 {image_source_name}: {len(valid_images)} valid images with labels")
    
    # Random split (fixed seed for reproducibility)
    random.seed(42)
    random.shuffle(valid_images)
    n = len(valid_images)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    
    splits = {
        'train': valid_images[:n_train],
        'val': valid_images[n_train:n_train + n_val],
        'test': valid_images[n_train + n_val:]
    }
    
    # Copy files to YOLO structure
    for split_name, split_images in splits.items():
        for img_name in split_images:
            base_name = os.path.splitext(img_name)[0]
            # Copy image
            src_img = os.path.join(image_dir, img_name)
            dst_img = f"{dataset_dir}/images/{split_name}/{base_name}.png"
            # Convert to PNG if needed
            import cv2
            img = cv2.imread(src_img)
            if img is not None:
                cv2.imwrite(dst_img, img)
            # Copy label
            src_label = os.path.join(LABELS_DIR, f"{base_name}.txt")
            dst_label = f"{dataset_dir}/labels/{split_name}/{base_name}.txt"
            shutil.copy(src_label, dst_label)
    
    # Create data.yaml
    data_yaml = {
        'path': os.path.abspath(dataset_dir),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'nc': NC,
        'names': CLASSES
    }
    yaml_path = f"{dataset_dir}/data.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    print(f"✅ {image_source_name} dataset prepared:")
    print(f"   Train: {len(splits['train'])} | Val: {len(splits['val'])} | Test: {len(splits['test'])}")
    print(f"   data.yaml: {yaml_path}")
    
    return yaml_path


def train_yolo(data_yaml, source_name, epochs=100, batch=16, imgsz=640):
    """Train YOLOv5 on a dataset"""
    print(f"\n🚀 Training YOLOv5 on {source_name}...")
    
    model = YOLO('yolov5m.pt')  # Use YOLOv5m for good balance of speed/accuracy
    
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        project=f"{RESULTS_DIR}/yolo_runs",
        name=source_name,
        exist_ok=True,
        verbose=True,
        patience=20  # Early stopping
    )
    
    # Extract metrics
    metrics = {
        'mAP50': float(results.results_dict.get('metrics/mAP50(B)', 0.0)),
        'mAP50-95': float(results.results_dict.get('metrics/mAP50-95(B)', 0.0)),
        'precision': float(results.results_dict.get('metrics/precision(B)', 0.0)),
        'recall': float(results.results_dict.get('metrics/recall(B)', 0.0)),
    }
    
    print(f"✅ {source_name} training complete:")
    for k, v in metrics.items():
        print(f"   {k}: {v:.4f}")
    
    return metrics


def run_detection_pipeline():
    """Run complete detection pipeline for all image sources"""
    print("=" * 70)
    print("PHASE 4: YOLOv5 Downstream Detection (Synopsis §6.17)")
    print("=" * 70)
    
    all_results = {}
    
    for source_name, image_dir in IMAGE_SOURCES.items():
        if not os.path.exists(image_dir):
            print(f"⚠️  {source_name} directory not found: {image_dir}")
            print(f"   Skipping. (Run fuse_m3fd.py first for fused images)")
            continue
        
        # Prepare dataset
        data_yaml = prepare_yolo_dataset(source_name, image_dir, RESULTS_DIR)
        
        # Train YOLO
        metrics = train_yolo(data_yaml, source_name, epochs=100, batch=16, imgsz=640)
        metrics['source'] = source_name
        all_results[source_name] = metrics
    
    # Save results
    results_path = f"{RESULTS_DIR}/detection_results.json"
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Save as CSV for easy thesis import
    import csv
    csv_path = f"{RESULTS_DIR}/detection_results.csv"
    with open(csv_path, 'w', newline='') as f:
        if all_results:
            writer = csv.DictWriter(f, fieldnames=['source', 'mAP50', 'mAP50-95', 'precision', 'recall'])
            writer.writeheader()
            for source, metrics in all_results.items():
                writer.writerow(metrics)
    
    print(f"\n{'=' * 70}")
    print("🎉 DETECTION PIPELINE COMPLETE")
    print(f"{'=' * 70}")
    print(f"📊 Results summary:")
    print(f"{'Source':<15} {'mAP@0.5':<12} {'mAP@0.5:0.95':<15} {'Precision':<12} {'Recall':<12}")
    print("-" * 70)
    for source, metrics in all_results.items():
        print(f"{source:<15} {metrics['mAP50']:<12.4f} {metrics['mAP50-95']:<15.4f} "
              f"{metrics['precision']:<12.4f} {metrics['recall']:<12.4f}")
    print(f"\n💾 Results saved to:")
    print(f"   JSON: {results_path}")
    print(f"   CSV:  {csv_path}")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    run_detection_pipeline()
