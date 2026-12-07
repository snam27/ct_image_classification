"""프로젝트 설정값을 한곳에 모아둔 파일"""

from pathlib import Path

# ── 경로 ──
ROOT = Path(__file__).resolve().parents[2]   
DATA_DIR = ROOT / "organsmnist_project"
NPZ_PATH = DATA_DIR / "organsmnist_128.npz"            
SPLIT_DIR = DATA_DIR / "splits"                        # train.csv, val.csv, test.csv
OUTPUT_DIR = ROOT / "outputs"                          # 학습 결과(모델,기록,그래프)저장                        

SPLITS = ["train", "val", "test"]

# ── 클래스 ──
CLASS_NAMES = [
    "bladder", "femur-left", "femur-right", "heart", "kidney-left", "kidney-right",
    "liver", "lung-left", "lung-right", "pancreas", "spleen",
]
NUM_CLASSES = len(CLASS_NAMES)

# ── 전처리 ──
# Scratch/Transfer 모두 아래 값을 똑같이 사용함
IMG_SIZE = 224                        # 사전학습 ResNet18 입력 크기(128로 두면 학습이 더 빠름)
MEAN = [0.485, 0.456, 0.406]          # ImageNet 평균(정규화에 사용)
STD = [0.229, 0.224, 0.225]           # ImageNet 표준편차(정규화에 사용)

# ── 기타 ──
BATCH_SIZE = 64
SEED = 42
