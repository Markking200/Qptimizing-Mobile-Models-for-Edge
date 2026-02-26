import argparse
import logging
from pathlib import Path
import json
import numpy as np

from download_model import cmd_download
from dynamic_quant import dynamic_quantize
from static_quant import static_download
from qat import qat_download
from context import Context
from download_model import cmd_infer
import sys
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]  # FirstZoo/
sys.path.insert(0, str(ROOT))
from accuracy_benchmark.accuracy_benchmark import main as accracy_benchmark    

import argparse
import json
import logging
import platform
from pathlib import Path
from typing import Callable, List, Tuple, Dict
import textwrap

import torch
from torchvision import models, transforms



"""
    Recommendation System for Edge Devices.
    This system filters models based on user preferences and hardware specifications
    and provides the best model recommendation based on given priorities.

    Example Usage for recommendation:
    python main.py recom --input input.json

    Example Usage for dowload of mobilenetv2 static quantization:

    python main.py download --model mobilenet_v2 --modeldir ../opt/models --static True

    ###
    # conda activate mobilemlzoo
    ###

"""


TASK_CLASSIFICATION = "classification"
DS_IMAGENET1K = "ImageNet-1K"
DS_IMAGENET1K_SWAG = "ImageNet-1K (SWAG pretrain)"

MODEL_REGISTRY: Dict[str, Tuple[Callable[..., torch.nn.Module], str, str, str]] = {
    # AlexNet
    "alexnet": (models.alexnet, "AlexNet_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),

    # ConvNeXt
    "convnext_tiny":  (models.convnext_tiny,  "ConvNeXt_Tiny_Weights.IMAGENET1K_V1",  TASK_CLASSIFICATION, DS_IMAGENET1K),
    "convnext_small": (models.convnext_small, "ConvNeXt_Small_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "convnext_base":  (models.convnext_base,  "ConvNeXt_Base_Weights.IMAGENET1K_V1",  TASK_CLASSIFICATION, DS_IMAGENET1K),
    "convnext_large": (models.convnext_large, "ConvNeXt_Large_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),

    # DenseNet
    "densenet121": (models.densenet121, "DenseNet121_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "densenet161": (models.densenet161, "DenseNet161_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "densenet169": (models.densenet169, "DenseNet169_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "densenet201": (models.densenet201, "DenseNet201_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),

    # EfficientNet
    "efficientnet_b0": (models.efficientnet_b0, "EfficientNet_B0_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "efficientnet_b1": (models.efficientnet_b1, "EfficientNet_B1_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "efficientnet_b2": (models.efficientnet_b2, "EfficientNet_B2_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "efficientnet_b3": (models.efficientnet_b3, "EfficientNet_B3_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "efficientnet_b4": (models.efficientnet_b4, "EfficientNet_B4_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "efficientnet_b5": (models.efficientnet_b5, "EfficientNet_B5_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "efficientnet_b6": (models.efficientnet_b6, "EfficientNet_B6_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "efficientnet_b7": (models.efficientnet_b7, "EfficientNet_B7_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),

    # EfficientNetV2
    "efficientnet_v2_s": (models.efficientnet_v2_s, "EfficientNet_V2_S_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "efficientnet_v2_m": (models.efficientnet_v2_m, "EfficientNet_V2_M_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "efficientnet_v2_l": (models.efficientnet_v2_l, "EfficientNet_V2_L_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),

    # GoogLeNet / InceptionV3
    "googlenet":   (models.googlenet,   "GoogLeNet_Weights.IMAGENET1K_V1",   TASK_CLASSIFICATION, DS_IMAGENET1K),
    "inception_v3": (models.inception_v3, "Inception_V3_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),

    # MaxVit
    "maxvit_t": (models.maxvit_t, "MaxVit_T_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),

    # MNASNet
    "mnasnet0_5":  (models.mnasnet0_5,  "MNASNet0_5_Weights.IMAGENET1K_V1",  TASK_CLASSIFICATION, DS_IMAGENET1K),
    "mnasnet0_75": (models.mnasnet0_75, "MNASNet0_75_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "mnasnet1_0":  (models.mnasnet1_0,  "MNASNet1_0_Weights.IMAGENET1K_V1",  TASK_CLASSIFICATION, DS_IMAGENET1K),
    "mnasnet1_3":  (models.mnasnet1_3,  "MNASNet1_3_Weights.IMAGENET1K_V1",  TASK_CLASSIFICATION, DS_IMAGENET1K),

    # MobileNetV2 / V3
    "mobilenet_v2":       (models.mobilenet_v2,       "MobileNet_V2_Weights.IMAGENET1K_V1",       TASK_CLASSIFICATION, DS_IMAGENET1K),
    "mobilenet_v3_small": (models.mobilenet_v3_small, "MobileNet_V3_Small_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "mobilenet_v3_large": (models.mobilenet_v3_large, "MobileNet_V3_Large_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),

    # RegNet
    "regnet_x_400mf": (models.regnet_x_400mf, "RegNet_X_400MF_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "regnet_x_800mf": (models.regnet_x_800mf, "RegNet_X_800MF_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "regnet_x_1_6gf": (models.regnet_x_1_6gf, "RegNet_X_1_6GF_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "regnet_x_3_2gf": (models.regnet_x_3_2gf, "RegNet_X_3_2GF_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "regnet_x_8gf":   (models.regnet_x_8gf,   "RegNet_X_8GF_Weights.IMAGENET1K_V1",   TASK_CLASSIFICATION, DS_IMAGENET1K),
    "regnet_x_16gf":  (models.regnet_x_16gf,  "RegNet_X_16GF_Weights.IMAGENET1K_V1",  TASK_CLASSIFICATION, DS_IMAGENET1K),
    "regnet_x_32gf":  (models.regnet_x_32gf,  "RegNet_X_32GF_Weights.IMAGENET1K_V1",  TASK_CLASSIFICATION, DS_IMAGENET1K),

    "regnet_y_400mf": (models.regnet_y_400mf, "RegNet_Y_400MF_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "regnet_y_800mf": (models.regnet_y_800mf, "RegNet_Y_800MF_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "regnet_y_1_6gf": (models.regnet_y_1_6gf, "RegNet_Y_1_6GF_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "regnet_y_3_2gf": (models.regnet_y_3_2gf, "RegNet_Y_3_2GF_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "regnet_y_8gf":   (models.regnet_y_8gf,   "RegNet_Y_8GF_Weights.IMAGENET1K_V1",   TASK_CLASSIFICATION, DS_IMAGENET1K),
    "regnet_y_16gf":  (models.regnet_y_16gf,  "RegNet_Y_16GF_Weights.IMAGENET1K_V1",  TASK_CLASSIFICATION, DS_IMAGENET1K),
    "regnet_y_32gf":  (models.regnet_y_32gf,  "RegNet_Y_32GF_Weights.IMAGENET1K_V1",  TASK_CLASSIFICATION, DS_IMAGENET1K),

    # Special case: SWAG -> ImageNet-1K fine-tune
    "regnet_y_128gf": (models.regnet_y_128gf, "RegNet_Y_128GF_Weights.IMAGENET1K_SWAG_E2E_V1", TASK_CLASSIFICATION, DS_IMAGENET1K_SWAG),

    # ResNet
    "resnet18":  (models.resnet18,  "ResNet18_Weights.IMAGENET1K_V1",  TASK_CLASSIFICATION, DS_IMAGENET1K),
    "resnet34":  (models.resnet34,  "ResNet34_Weights.IMAGENET1K_V1",  TASK_CLASSIFICATION, DS_IMAGENET1K),
    "resnet50":  (models.resnet50,  "ResNet50_Weights.IMAGENET1K_V1",  TASK_CLASSIFICATION, DS_IMAGENET1K),
    "resnet101": (models.resnet101, "ResNet101_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "resnet152": (models.resnet152, "ResNet152_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),

    # ResNeXt
    "resnext50_32x4d":  (models.resnext50_32x4d,  "ResNeXt50_32X4D_Weights.IMAGENET1K_V1",  TASK_CLASSIFICATION, DS_IMAGENET1K),
    "resnext101_32x8d": (models.resnext101_32x8d, "ResNeXt101_32X8D_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "resnext101_64x4d": (models.resnext101_64x4d, "ResNeXt101_64X4D_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),

    # ShuffleNetV2
    "shufflenet_v2_x0_5": (models.shufflenet_v2_x0_5, "ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "shufflenet_v2_x1_0": (models.shufflenet_v2_x1_0, "ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "shufflenet_v2_x1_5": (models.shufflenet_v2_x1_5, "ShuffleNet_V2_X1_5_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "shufflenet_v2_x2_0": (models.shufflenet_v2_x2_0, "ShuffleNet_V2_X2_0_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),

    # SqueezeNet
    "squeezenet1_0": (models.squeezenet1_0, "SqueezeNet1_0_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "squeezenet1_1": (models.squeezenet1_1, "SqueezeNet1_1_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),

    # Swin Transformer (v1 + v2)
    "swin_t":    (models.swin_t,    "Swin_T_Weights.IMAGENET1K_V1",    TASK_CLASSIFICATION, DS_IMAGENET1K),
    "swin_s":    (models.swin_s,    "Swin_S_Weights.IMAGENET1K_V1",    TASK_CLASSIFICATION, DS_IMAGENET1K),
    "swin_b":    (models.swin_b,    "Swin_B_Weights.IMAGENET1K_V1",    TASK_CLASSIFICATION, DS_IMAGENET1K),
    "swin_v2_t": (models.swin_v2_t, "Swin_V2_T_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "swin_v2_s": (models.swin_v2_s, "Swin_V2_S_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "swin_v2_b": (models.swin_v2_b, "Swin_V2_B_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),

    # VGG
    "vgg11":    (models.vgg11,    "VGG11_Weights.IMAGENET1K_V1",    TASK_CLASSIFICATION, DS_IMAGENET1K),
    "vgg11_bn": (models.vgg11_bn, "VGG11_BN_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "vgg13":    (models.vgg13,    "VGG13_Weights.IMAGENET1K_V1",    TASK_CLASSIFICATION, DS_IMAGENET1K),
    "vgg13_bn": (models.vgg13_bn, "VGG13_BN_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "vgg16":    (models.vgg16,    "VGG16_Weights.IMAGENET1K_V1",    TASK_CLASSIFICATION, DS_IMAGENET1K),
    "vgg16_bn": (models.vgg16_bn, "VGG16_BN_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "vgg19":    (models.vgg19,    "VGG19_Weights.IMAGENET1K_V1",    TASK_CLASSIFICATION, DS_IMAGENET1K),
    "vgg19_bn": (models.vgg19_bn, "VGG19_BN_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),

    # VisionTransformer (ViT)
    "vit_b_16": (models.vit_b_16, "ViT_B_16_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "vit_b_32": (models.vit_b_32, "ViT_B_32_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "vit_l_16": (models.vit_l_16, "ViT_L_16_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "vit_l_32": (models.vit_l_32, "ViT_L_32_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
    "vit_h_14": (models.vit_h_14, "ViT_H_14_Weights.IMAGENET1K_SWAG_E2E_V1", TASK_CLASSIFICATION, DS_IMAGENET1K_SWAG),

    # Wide ResNet
    "wide_resnet50_2":  (models.wide_resnet50_2,  "Wide_ResNet50_2_Weights.IMAGENET1K_V1",  TASK_CLASSIFICATION, DS_IMAGENET1K),
    "wide_resnet101_2": (models.wide_resnet101_2, "Wide_ResNet101_2_Weights.IMAGENET1K_V1", TASK_CLASSIFICATION, DS_IMAGENET1K),
}

# MODEL_REGISTRY: Dict[str, Tuple[Callable[..., torch.nn.Module], str]] = {
#     "mobilenet_v2":        (models.mobilenet_v2,       "MobileNet_V2_Weights.IMAGENET1K_V1", "classification","ImageNet-1K"),
#     "mobilenet_v3_small":  (models.mobilenet_v3_small, "MobileNet_V3_Small_Weights.IMAGENET1K_V1"),
#     "mobilenet_v3_large":  (models.mobilenet_v3_large, "MobileNet_V3_Large_Weights.IMAGENET1K_V1"),
#     "shufflenet_v2_x0_5":  (models.shufflenet_v2_x0_5, "ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1"),
#     "shufflenet_v2_x1_0":  (models.shufflenet_v2_x1_0, "ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1"),
#     "mnasnet0_5":          (models.mnasnet0_5,         "MNASNet0_5_Weights.IMAGENET1K_V1"),
#     "mnasnet1_0":          (models.mnasnet1_0,         "MNASNet1_0_Weights.IMAGENET1K_V1"),
#     "squeezenet1_0":       (models.squeezenet1_0,      "SqueezeNet1_0_Weights.IMAGENET1K_V1"),
#     "efficientnet_b0":     (models.efficientnet_b0,    "EfficientNet_B0_Weights.IMAGENET1K_V1"),
# }


def recomStart(ctx: object, args: argparse.Namespace):
    """
    Recommendation Engine für Edge AI Modelle.
    Verwendet Hardware-Aware Matching, Constraint Filtering und TOPSIS Scoring.
    """

    logger.info("Starting recommendation process based on user preferences.")
    logger.info("="*80)

    path = Path(args.inputfile).expanduser().resolve()

    # 1. Input Daten laden
    logger.info(f"Loading input data from {path}...")
    with path.open("r", encoding="utf-8") as f:
        inputdata = json.load(f)

    logger.info("Input data loaded successfully.")
    
    # Extrahiere Basis-Präferenzen für Logging und Filter
    hw_input = inputdata["hardware"]
    model_input = inputdata["model"]
    metrics_input = inputdata["metrics"]
    constraints_input = inputdata.get("constraints", {}) # Fallback falls leer
    
    logger.info("Preferences extracted.")
    logger.info(f"Target Device: {hw_input.get('DEVICE_NAME', 'Unknown')}")
    logger.info(f"Constraints: {constraints_input}")
    logger.info("="*80)

    # 2. Benchmark Datenbank laden
    logger.info("Loading model benchmark database...")
    db_path = Path("utility_files/modelbenchmark_db.json") # Pfad ggf. anpassen utility_files/modelbenchmark_db.json     /home/marceldavis/University/BA/FirstZoo/third_prot/utility_files/4_proof_of_concept_bench.json
    with db_path.open("r", encoding="utf-8") as f:
        benchDB = json.load(f)

    logger.info(f"Loaded {len(benchDB)} entries from benchmark database.")
    logger.info("="*80)

    # --- HILFSFUNKTIONEN ---

    def parse_numeric(val):
        """Extrahiert Zahlen aus Strings wie '4.7 GHz', '16GB', '20'."""
        if isinstance(val, (int, float)):
            return float(val)
        if not val or val == "None":
            return 0.0
        # Entfernt alles außer Ziffern und Dezimalpunkt
        clean = re.sub(r'[^\d.]', '', str(val))
        try:
            return float(clean)
        except ValueError:
            return 0.0

    def calculate_ratio_score(val_user, val_bench):
        """
        Berechnet, wie nah zwei numerische Werte beieinander liegen (0.0 bis 1.0).
        1.0 = Exakter Match.
        """
        v_u = parse_numeric(val_user)
        v_b = parse_numeric(val_bench)
        
        if v_u == 0 or v_b == 0:
            return 0.0
            
        # Verhältnis berechnen (kleiner / großer Wert)
        return min(v_u, v_b) / max(v_u, v_b)

    # --- HAUPTFUNKTION FÜR SIMILARITY ---

    def calculate_hardware_similarity(user_hw, bench_hw):
        """
        Berechnet einen detaillierten Ähnlichkeits-Score basierend auf Specs.
        Berücksichtigt CPU (Cores, Clock), GPU (VRAM, Cores) und TPU (TOPS).
        """
        score = 0.0
        
        # 1. Architektur Check (Fundament)
        # Wenn Architektur nicht passt (x86 vs ARM), ist Vergleich fast sinnlos
        user_arch = user_hw["CPU"].get("architecture", "").lower()
        bench_arch = bench_hw["CPU"].get("architecture", bench_hw.get("arch", "")).lower()
        
        if user_arch and bench_arch and user_arch == bench_arch:
            score += 10
        elif user_arch in bench_arch or bench_arch in user_arch:
            score += 5
            
        # --- ENTSCHEIDUNG: WELCHER BESCHLEUNIGER WIRD VERGLICHEN? ---
        
        # Logik: Wir vergleichen nur die Komponente, die für die Inferenz genutzt wird.
        
        # Prüfen was der User will
        user_wants_gpu = (not user_hw.get("CPU_ONLY", False)) and (not user_hw["GPU"].get("filter", False))
        user_wants_tpu = user_hw["TPU"].get("filter", False) # Angenommen TPU filter=True heißt "Ich will TPU"
        
        # Prüfen was der Benchmark genutzt hat
        # Fallback auf alte Struktur falls neue Keys fehlen
        bench_used_cuda = bench_hw["GPU"].get("cuda_cores", 0) > 0 or bench_hw.get("used_cuda", False)
        bench_used_tpu = bench_hw["TPU"].get("accelerator", False) or bench_hw.get("device_name", "").lower().find("tpu") != -1
        bench_cpu_only = not bench_used_cuda and not bench_used_tpu

        # --- VERGLEICHSLOGIK ---

        # A. GPU VERGLEICH (Gewicht: Hoch)
        if user_wants_gpu and bench_used_cuda:
            score += 30 # Basis-Match: Beide nutzen GPU
            
            u_gpu = user_hw["GPU"]
            b_gpu = bench_hw["GPU"]
            
            # 1. VRAM Match (Wichtigster Faktor für Machbarkeit)
            # Wir nehmen 8GB User vs 8GB Bench -> Score 1.0
            vram_sim = calculate_ratio_score(u_gpu.get("vram"), b_gpu.get("vram"))
            score += 20 * vram_sim
            
            # 2. Compute Power (CUDA Cores)
            cuda_sim = calculate_ratio_score(u_gpu.get("cuda_cores"), b_gpu.get("cuda_cores"))
            score += 15 * cuda_sim
            
            # 3. AI Power (Tensor Cores) - Falls vorhanden
            tensor_sim = calculate_ratio_score(u_gpu.get("tensor_cores"), b_gpu.get("tensor_cores"))
            score += 10 * tensor_sim

        # B. TPU VERGLEICH
        elif user_wants_tpu and bench_used_tpu:
            score += 40 # Basis-Match
            
            u_tpu = user_hw["TPU"]
            b_tpu = bench_hw["TPU"]
            
            # TOPS Vergleich (Trillion Operations Per Second)
            tops_sim = calculate_ratio_score(u_tpu.get("performance_tops"), b_tpu.get("performance_tops"))
            score += 35 * tops_sim

        # C. CPU VERGLEICH (Fallback oder explizit gewünscht)
        # Wir vergleichen CPU Specs IMMER leicht (als System-Basis), 
        # aber gewichten sie HOCH wenn CPU_ONLY genutzt wird.
        else:
            # Fall: Beide sind CPU-Only oder Mismatch (User GPU vs Bench CPU)
            cpu_weight_factor = 1.0
            
            if (not user_wants_gpu) and bench_cpu_only:
                score += 30 # Basis-Match: Beide CPU Only
                cpu_weight_factor = 2.0 # CPU Specs sind jetzt doppelt wichtig
            
            u_cpu = user_hw["CPU"]
            b_cpu = bench_hw["CPU"]
            
            # 1. Core Count
            cores_sim = calculate_ratio_score(u_cpu.get("cores"), b_cpu.get("cores"))
            score += (10 * cpu_weight_factor) * cores_sim
            
            # 2. Clock Speed (Max Clock)
            clock_sim = calculate_ratio_score(u_cpu.get("max_clock"), b_cpu.get("max_clock"))
            score += (10 * cpu_weight_factor) * clock_sim

        return score

    def select_best_benchmarks(bench_db, user_hw):
        """
        Gruppiert Benchmarks nach Modell und wählt pro Modell den Eintrag,
        der der User-Hardware am ähnlichsten ist.
        """
        grouped = {}
        for entry in bench_db:
            name = entry["model_name"]
            if name not in grouped:
                grouped[name] = []
            grouped[name].append(entry)
        
        selected = []
        for name, entries in grouped.items():
            best_entry = None
            best_score = -1
            
            for entry in entries:
                sim_score = calculate_hardware_similarity(user_hw, entry["hardware"])
                if sim_score > best_score:
                    best_score = sim_score
                    best_entry = entry
            
            if best_entry:
                # Metadaten hinzufügen für Debugging
                best_entry["_similarity_score"] = best_score
                selected.append(best_entry)
                logger.debug(f"Selected benchmark for '{name}' with hardware similarity: {best_score}")
        
        return selected

    def check_constraints(model, constraints):
        """
        Prüft Hard-Constraints. Gibt False zurück, wenn Constraint verletzt wird.
        """
        bench = model["benchmark"]
        artifact = model["artifact"]
        
        # 1. Accuracy (Min)
        if "accuracy" in constraints and constraints["accuracy"] is not None:
            # Achtung: Benchmark ist oft 0.0-1.0, User Input oft 0-100. Normalisieren.
            acc_val = bench["accuracy_top1"]
            if acc_val <= 1.0: acc_val *= 100 # Skalieren auf Prozent
            if acc_val < float(constraints["accuracy"]):
                return False, f"Accuracy too low ({acc_val:.2f} < {constraints['accuracy']})"

        # 2. Latency (Max)
        if "latency" in constraints and constraints["latency"] is not None:
            if bench["latency_ms_per_sample"] > float(constraints["latency"]):
                return False, f"Latency too high ({bench['latency_ms_per_sample']:.2f} > {constraints['latency']})"

        # 3. Throughput (Min)
        if "throughput" in constraints and constraints["throughput"] is not None:
            if bench["throughput_fps"] < float(constraints["throughput"]):
                return False, f"Throughput too low ({bench['throughput_fps']:.2f} < {constraints['throughput']})"

        # 4. Storage (Max) - Optional
        if "storage" in constraints and constraints["storage"] is not None:
             # Annahme: Constraint ist in MB oder GB? Gehen wir von MB aus passend zur DB
             # Falls Input z.B. 1 (GB) ist und DB 100 (MB), muss man aufpassen.
             # Hier Annahme: Constraint Einheit = Benchmark Einheit (MB)
             if artifact["disk_size_mb"] > float(constraints["storage"]):
                 return False, f"Model too large ({artifact['disk_size_mb']:.2f} > {constraints['storage']})"
                 
        return True, "OK"

    # --- HAUPTABLAUF ---

    # SCHRITT 1: Hardware Matching
    # Wir filtern die Datenbank nicht sofort, sondern suchen erst die passenden Benchmarks
    logger.info("Step 1: Matching benchmarks to user hardware...")
    matched_models = select_best_benchmarks(benchDB, hw_input)
    logger.info(f"Selected {len(matched_models)} best-matching benchmark entries.")


    # SCHRITT 2: Basis-Filter (Input Specs)
    logger.info("Step 2: Applying basic model filters...")
    filtered_list = matched_models
    
    # Filter: Precision
    if model_input.get("precision"):
        filtered_list = [m for m in filtered_list if model_input["precision"] in m["precision"]]
    
    # Filter: Quantization
    if model_input.get("quantization"):
        filtered_list = [m for m in filtered_list if m["quantization"]["type"] == model_input["quantization"]]

    # Filter: Specific Model Name
    if model_input.get("filter") and model_input.get("name"):
        filtered_list = [m for m in filtered_list if m["model_name"] == model_input["name"]]

    logger.info(f"Models after basic filtering: {len(filtered_list)}")


    # SCHRITT 3: Constraint Checking (Gatekeeper)
    valid_models = []
    logger.info("Step 3: Checking hard constraints...")
    
    for m in filtered_list:
        is_valid, reason = check_constraints(m, constraints_input)
        if is_valid:
            valid_models.append(m)
        else:
            logger.debug(f"Model {m['model_name']} rejected: {reason}")
            
    logger.info(f"Models passing constraints: {len(valid_models)}")

    if not valid_models:
        logger.warning("No models found that satisfy all constraints!")
        return # Oder leer zurückgeben

    # SCHRITT 4: TOPSIS Scoring
    logger.info("Step 4: Calculating TOPSIS scores...")

    # A. Datenmatrix aufbauen
    # Spalten: [Accuracy (+), Latency (-), Storage (-), Throughput (+)]
    # (+) = Benefit (mehr ist besser), (-) = Cost (weniger ist besser)
    data_matrix = []
    for m in valid_models:
        data_matrix.append([
            m["benchmark"]["accuracy_top1"],
            m["benchmark"]["latency_ms_per_sample"],
            m["artifact"]["disk_size_mb"],
            m["benchmark"]["throughput_fps"]
        ])
    
    X = np.array(data_matrix, dtype=np.float64)

    # B. Vektor-Normalisierung
    # Vermeidet Division durch Null mit np.clip oder eps
    column_norms = np.sqrt(np.sum(X**2, axis=0))
    column_norms[column_norms == 0] = 1.0 # Safety
    X_norm = X / column_norms

    # C. Gewichtung
    # Weights normalisieren (Summe = 1)
    raw_weights = [
        float(metrics_input["accuracy"]),
        float(metrics_input["inference_speed"]),     # für Latency
        float(metrics_input["storage_consumption"]), # für Storage
        float(metrics_input["throughput"])
    ]
    total_weight = sum(raw_weights)
    if total_weight == 0: total_weight = 1 # Safety
    weights = np.array(raw_weights) / total_weight

    X_weighted = X_norm * weights

    # D. Ideal Best und Ideal Worst definieren
    # Acc (0): Max is Best
    # Lat (1): Min is Best
    # Stor (2): Min is Best
    # Thr (3): Max is Best
    
    ideal_best = [
        np.max(X_weighted[:, 0]), # Max Acc
        np.min(X_weighted[:, 1]), # Min Lat
        np.min(X_weighted[:, 2]), # Min Size
        np.max(X_weighted[:, 3])  # Max Thr
    ]
    
    ideal_worst = [
        np.min(X_weighted[:, 0]), # Min Acc
        np.max(X_weighted[:, 1]), # Max Lat
        np.max(X_weighted[:, 2]), # Max Size
        np.min(X_weighted[:, 3])  # Min Thr
    ]

    # E. Euklidische Distanzen berechnen
    # axis=1 summiert über die Spalten (Kriterien) für jede Zeile (Modell)
    dist_best = np.sqrt(np.sum((X_weighted - ideal_best)**2, axis=1))
    dist_worst = np.sqrt(np.sum((X_weighted - ideal_worst)**2, axis=1))

    # F. TOPSIS Score berechnen
    # Score = Dist_Worst / (Dist_Best + Dist_Worst)
    # Nahe 1 = Nahe am Ideal, Fern vom Worst
    topsis_scores = dist_worst / (dist_best + dist_worst + 1e-9) # Epsilon für Stabilität

    # Ergebnisse zusammenführen
    final_results = []
    for i, model in enumerate(valid_models):
        final_results.append({
            "model": model["model_name"],
            "score": topsis_scores[i],
            "benchmark_used": model["benchmark"], # Info für den User
            "hardware_context": model["hardware"]["DEVICE_NAME"] # Woher stammen die Daten?
        })

    # Sortieren
    results_sorted = sorted(final_results, key=lambda x: x['score'], reverse=True)

    # Output
    logger.info(f"Top recommended models (TOPSIS Ranked):")
    logger.info("-" * 80)
    
    for i, entry in enumerate(results_sorted[:5]): # Top 5
        logger.info(f"{i+1}. | {entry['model']}")
        logger.info(f"    Score: {entry['score']:.4f}")
        logger.info(f"    Hardware Match: {entry['hardware_context']}")
        logger.info(f"    Metrics: Acc={entry['benchmark_used']['accuracy_top1']:.2f}, "
                    f"Lat={entry['benchmark_used']['latency_ms_per_sample']:.2f}ms, "
                    f"FPS={entry['benchmark_used']['throughput_fps']:.1f}")
        logger.info("-" * 40)

def inferece(ctx: Context, args: argparse.Namespace):
    logger.info("Starting inference process...")
    logger.info("="*80)
    cmd_infer(ctx) 

def download(ctx: Context, args: argparse.Namespace):
    #download for all models
    #ctx.logger.info(args.all)
    args = ctx.args
    if args.all:
        logger.info("Download requested for all models.")
        logger.info("="*80)
        for model in ctx.MODEL_REGISTRY.keys():
            logger.info(f"Download requested for model: {model}")
            ctx.args.model = model
            if args.dynamic == True:
                logger.info(f"Starting dynamic quantization download for model: {model}")
                logger.info("="*50)
                dynamic_quantize(ctx)
                logger.info("="*50)
            if args.static == True:
                logger.info(f"Starting static quantization download for model: {model}")
                logger.info("="*50)
                static_download(ctx)
                logger.info("="*50)
            if args.qat == True:
                logger.info(f"Starting QAT download for model: {model}")
                logger.info("="*50)
                qat_download(ctx)
                logger.info("="*50)
            if args.normal == True:
                logger.info(f"Starting normal download for model: {model}")
                logger.info("="*50)
                cmd_download(ctx)
                logger.info("="*50)

        return   
        
    ctx.logger.info(f"Download requested for model: {args.model}")
    #normal download for one model
    if args.dynamic == True:
        logger.info("="*50)
        logger.info(f"Starting dynamic quantization download for model: {args.model}")
        dynamic_quantize(ctx)
        logger.info("="*50)
    if args.static == True:
        logger.info("="*50)
        logger.info(f"Starting static quantization download for model: {args.model}")
        static_download(ctx)
        logger.info("="*50)
    if args.qat == True:
        logger.info("="*50)
        logger.info(f"Starting QAT download for model: {args.model}")
        qat_download(ctx)
        logger.info("="*50)
    if args.normal == True:
        logger.info("="*50)
        logger.info(f"Starting normal download for model: {args.model}")
        cmd_download(ctx)
        logger.info("="*50)

def get_models(ctx: Context, args: argparse.Namespace):
    #wenn --model und --all gesetzt ist dann abbrechen denn es darf nur eins gesetzt sein
    pass

def test(ctx: Context,args: argparse.Namespace):
    print(ctx.logger)
    print(ctx.MODEL_REGISTRY)
    print(ctx.args)

def setup_logging():
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(message)s',
        level=logging.INFO,
        handlers=[
            logging.StreamHandler(),
            #logging.FileHandler('app.log') 
        ]
    )

    logger = logging.getLogger(__name__)
    return logger


def benchmark_accuracy(ctx: Context, args: argparse.Namespace):
    ctx.logger.info("Benchmarking accuracy...")
    ctx.logger.info("="*80)
    accracy_benchmark(ctx)


logger = setup_logging()

def build_parser(ctx:Context) -> argparse.ArgumentParser:
    epilog_text = textwrap.dedent(f"""{ctx.MODEL_REGISTRY}""")
    p = argparse.ArgumentParser(description="Description", epilog=epilog_text,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="count", default=0, help="-v=INFO, -vv=DEBUG")

    sub = p.add_subparsers(dest="command", required=True)

    # -------------------- recommendation system --------------------
    p_dl = sub.add_parser("recom", help="recommend")
    p_dl.add_argument("--inputfile",type=str,required=True,help="")
    p_dl.set_defaults(func=recomStart)

    # -------------------- inference on image --------------------
    p_inf = sub.add_parser("infer", help="Führt Inferenz auf einem Bild aus")
    p_inf.add_argument("--model", type=str, required=True, help="")
    p_inf.add_argument("--dir", type=str, required=True, help="")
    #p_inf.add_argument("--image", type=str, required=True, help="Pfad zu einem Bild (jpg/png)")
    #p_inf.add_argument("--topk", type=int, default=5, help="Top-K Ergebnisse (default: 5)")
    #p_inf.add_argument("--cpu", action="store_true", help="Erzwinge CPU auch wenn CUDA verfügbar ist")
    #p_inf.add_argument("--force-state-dict", action="store_true", help="Ignoriere TorchScript und lade state_dict + Architektur")
    p_inf.set_defaults(func=inferece)


    # -------------------- download specified model --------------------
    p_inf = sub.add_parser("download", help="")
    # for now required = False because there is only one model
    p_inf.add_argument("--model", type=str, required=False, help="")
    p_inf.add_argument("--modeldir", type=str, required=False, help="")
    p_inf.add_argument("--all", type=str, required=False,default=False, help="")

    p_inf.add_argument("--normal", type=bool, default=False, help="")
    p_inf.add_argument("--static", type=bool, default=False, help="")
    p_inf.add_argument("--dynamic",type=bool,default=False, help="")
    p_inf.add_argument("--qat",type=bool,default=False, help="")
    p_inf.set_defaults(func=download)

    # -------------------- fetch all models from server (for edge device testing) --------------------
    p_inf = sub.add_parser("get", help="")
    # for now required = False because there is only one model
    p_inf.add_argument("--model", type=str, required=True, help="")
    p_inf.add_argument("--all", type=str, required=False,default=False, help="")
    p_inf.set_defaults(func=get_models)

    # -------------------- dev testing purposes (delete later) --------------------
    p_inf = sub.add_parser("test", help="")
    # for now required = False because there is only one model
    p_inf.add_argument("--model", type=str, required=False, help="")
    p_inf.add_argument("--all", type=str, required=False,default=False, help="")
    p_inf.set_defaults(func=test)

    # ---------------------------benchmark accuracy--------------------------------------
    p_inf = sub.add_parser("accbenchmark", help="")
    p_inf.add_argument("--modeldir", type=str, required=False, help="")
    p_inf.add_argument("--logpath", type=str, required=False, help="")
    p_inf.add_argument("--samplesize", type=int, required=False, help="")
    p_inf.add_argument("--all", type=bool, required=False,default=False, help="")
    p_inf.set_defaults(func=benchmark_accuracy)

    return p

def main():
    ctx = Context(logger= setup_logging(), registry= MODEL_REGISTRY)
    parser = build_parser(ctx)
    args = parser.parse_args()
    #setup_logging(args.verbose)
    ctx.args=args
    args.func(ctx, args)

if __name__ == "__main__":
    main()