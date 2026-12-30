"""
Convert M3FD Pascal VOC XML annotations to YOLO format.
M3FD classes: People, Car, Bus, Motorcycle, Lamp, Truck (6 classes)
Image size: 1024 x 768 (mostly)
"""
import os
import xml.etree.ElementTree as ET
from tqdm import tqdm

# M3FD class mapping (0-indexed for YOLO)
CLASS_MAP = {
    'People': 0,
    'Car': 1,
    'Bus': 2,
    'Motorcycle': 3,
    'Lamp': 4,
    'Truck': 5
}

ANNOTATION_DIR = "/workspace/Thesis/DataSets/M3FD_Detection/Annotation"
OUTPUT_DIR = "/workspace/Thesis/DataSets/M3FD_Detection/YOLO_Labels"
DEFAULT_IMG_W = 1024
DEFAULT_IMG_H = 768


def convert_bbox_to_yolo(size, box):
    """Convert (xmin, ymin, xmax, ymax) to YOLO format (x_center, y_center, width, height) normalized"""
    img_w, img_h = size
    xmin, ymin, xmax, ymax = box
    
    # Clamp to image bounds
    xmin = max(0, min(xmin, img_w))
    xmax = max(0, min(xmax, img_w))
    ymin = max(0, min(ymin, img_h))
    ymax = max(0, min(ymax, img_h))
    
    # YOLO format: x_center, y_center, width, height (all normalized)
    x_center = (xmin + xmax) / 2.0 / img_w
    y_center = (ymin + ymax) / 2.0 / img_h
    w = (xmax - xmin) / img_w
    h = (ymax - ymin) / img_h
    
    return (x_center, y_center, w, h)


def parse_xml(xml_file):
    """Parse a single XML annotation file"""
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    # Get image size
    size = root.find('size')
    if size is not None:
        img_w = int(size.find('width').text)
        img_h = int(size.find('height').text)
    else:
        img_w, img_h = DEFAULT_IMG_W, DEFAULT_IMG_H
    
    bboxes = []
    for obj in root.findall('object'):
        class_name = obj.find('name').text
        if class_name not in CLASS_MAP:
            print(f"⚠️  Unknown class '{class_name}' in {xml_file}")
            continue
        
        class_id = CLASS_MAP[class_name]
        bbox = obj.find('bndbox')
        xmin = float(bbox.find('xmin').text)
        ymin = float(bbox.find('ymin').text)
        xmax = float(bbox.find('xmax').text)
        ymax = float(bbox.find('ymax').text)
        
        yolo_bbox = convert_bbox_to_yolo((img_w, img_h), (xmin, ymin, xmax, ymax))
        bboxes.append((class_id, *yolo_bbox))
    
    return bboxes, (img_w, img_h)


def convert_all():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    xml_files = sorted([f for f in os.listdir(ANNOTATION_DIR) if f.endswith('.xml')])
    print(f"✅ Found {len(xml_files)} XML annotation files")
    
    total_labels = 0
    total_objects = 0
    
    for xml_file in tqdm(xml_files, desc="Converting"):
        xml_path = os.path.join(ANNOTATION_DIR, xml_file)
        try:
            bboxes, (img_w, img_h) = parse_xml(xml_path)
            
            # Save YOLO label file
            base_name = os.path.splitext(xml_file)[0]
            label_path = os.path.join(OUTPUT_DIR, f"{base_name}.txt")
            
            with open(label_path, 'w') as f:
                for bbox in bboxes:
                    class_id, x_center, y_center, w, h = bbox
                    f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")
            
            total_labels += len(bboxes)
            total_objects += 1
        except Exception as e:
            print(f"⚠️  Error parsing {xml_file}: {e}")
    
    print(f"\n{'=' * 60}")
    print(f"✅ Conversion complete:")
    print(f"   XML files processed: {len(xml_files)}")
    print(f"   Total objects: {total_objects}")
    print(f"   Total labels: {total_labels}")
    print(f"   Output dir: {OUTPUT_DIR}")
    print(f"   Classes: {CLASS_MAP}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    convert_all()
