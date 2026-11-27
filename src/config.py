"""
Central settings for the Driver Distraction Detection System.
Change values here instead of hunting through the code.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "train"                 # folders c0 ... c9 live here
DRIVER_CSV = ROOT / "data" / "driver_imgs_list.csv"  # optional (State Farm dataset)
OUTPUT_DIR = ROOT / "outputs"

IMG_SIZE = 224          # input size for the network (224 x 224)
SEED = 42
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# State Farm "Distracted Driver Detection" classes
CLASS_NAMES = {
    "c0": "Safe driving",
    "c1": "Texting - right hand",
    "c2": "Talking on phone - right hand",
    "c3": "Texting - left hand",
    "c4": "Talking on phone - left hand",
    "c5": "Operating the radio",
    "c6": "Drinking",
    "c7": "Reaching behind",
    "c8": "Hair and makeup",
    "c9": "Talking to passenger",
}
CLASS_CODES = sorted(CLASS_NAMES.keys())            # ['c0', ..., 'c9']
NUM_CLASSES = len(CLASS_CODES)
SAFE_CLASS_INDEX = 0                                # c0 = safe driving

# ImageNet statistics (needed because we use ImageNet-pretrained backbones)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
