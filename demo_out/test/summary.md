# Demo summary: test

- Images / frames: **212**  |  device: **NVIDIA GeForce RTX 3050 Laptop GPU**
- Confidence threshold: **0.38** (peak of M2's F1 curve on the test set (mean F1 0.816 at conf 0.38))
- Image size: 960  |  a detection counts as correct at IoU >= 0.5 with the right class

## Speed (average per image)

| model | preprocess ms | inference ms | postprocess ms | model total ms | wall-clock ms | FPS |
|---|---|---|---|---|---|---|
| M0 | 6.88 | 32.61 | 4.03 | 43.52 | 44.46 | 22.5 |
| M2 | 6.39 | 31.33 | 3.74 | 41.46 | 42.14 | 23.7 |

## Correct, wrong and missed detections

Ground truth: 440 Helmet + 424 No-Helmet boxes.

| model | class | correct (TP) | wrong (FP) | missed (FN) | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| M0 | Helmet | 0 | 0 | 440 | 0.0 | 0.0 | 0.0 |
| M0 | No-Helmet | 0 | 0 | 424 | 0.0 | 0.0 | 0.0 |
| M0 | all | 0 | 0 | 864 | 0.0 | 0.0 | 0.0 |
| M2 | Helmet | 398 | 77 | 42 | 0.838 | 0.905 | 0.87 |
| M2 | No-Helmet | 283 | 36 | 141 | 0.887 | 0.667 | 0.762 |
| M2 | all | 681 | 113 | 183 | 0.858 | 0.788 | 0.821 |

M2 Helmet/No-Helmet swaps (box in the right place, wrong class): 54
M0 has no Helmet / No-Helmet class, so it misses every box by design.

## What M0 detects instead (COCO classes)

person 830, motorcycle 561, car 239, truck 70, bottle 39, backpack 35, chair 28, potted plant 20, handbag 19, bench 5, bowl 5, bicycle 4, sports ball 2, cell phone 1, bus 1, refrigerator 1

## Test-set metrics from eval_test.py (conf 0.001, standard mAP evaluation)

# Test-set evaluation (212 images, test_set_v4)

conf=0.001, iou=0.7, batch=4. M0 = COCO yolo26s, has no Helmet/No-Helmet classes -> 0.

| model | all_P | all_R | all_mAP50 | all_mAP50-95 | Helmet_P | Helmet_R | Helmet_mAP50 | Helmet_mAP50-95 | No-Helmet_P | No-Helmet_R | No-Helmet_mAP50 | No-Helmet_mAP50-95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| M1 | 0.7433 | 0.7051 | 0.7483 | 0.5078 | 0.7681 | 0.9045 | 0.9075 | 0.6717 | 0.7185 | 0.5056 | 0.5892 | 0.3439 |
| M2 | 0.8580 | 0.7876 | 0.8370 | 0.5669 | 0.8401 | 0.9077 | 0.9172 | 0.6778 | 0.8759 | 0.6675 | 0.7568 | 0.4561 |
| M2_seed1 | 0.8544 | 0.7800 | 0.8475 | 0.5734 | 0.8599 | 0.9114 | 0.9325 | 0.6987 | 0.8488 | 0.6486 | 0.7626 | 0.4481 |
| M2-M1 (abs) | 0.1147 | 0.0825 | 0.0887 | 0.0592 | 0.0721 | 0.0031 | 0.0097 | 0.0061 | 0.1574 | 0.1618 | 0.1677 | 0.1122 |
| M2-M1 (%) | 15.4351 | 11.6977 | 11.8490 | 11.6496 | 9.3811 | 0.3465 | 1.0669 | 0.9105 | 21.9068 | 32.0045 | 28.4569 | 32.6242 |
| M2 mean±diff (seed0,seed1) | 0.8562±0.0018 | 0.7838±0.0038 | 0.8423±0.0053 | 0.5702±0.0032 | 0.8500±0.0099 | 0.9095±0.0018 | 0.9248±0.0076 | 0.6882±0.0104 | 0.8624±0.0135 | 0.6580±0.0094 | 0.7597±0.0029 | 0.4521±0.0040 |

## Speed (NVIDIA GeForce RTX 3050 Laptop GPU, ms per image)

| model | imgsz | pre | inference | post | total | FPS |
|---|---|---|---|---|---|---|
| M1 | 640 | 1.48 | 11.30 | 2.60 | 15.39 | 65.0 |
| M2 | 960 | 5.86 | 19.54 | 2.78 | 28.17 | 35.5 |
| M2_seed1 | 960 | 2.94 | 19.67 | 2.82 | 25.42 | 39.3 |

## M0 detections over the test set (conf 0.25)

{'person': 938, 'motorcycle': 654, 'car': 276, 'truck': 95, 'bottle': 50, 'backpack': 49, 'chair': 38, 'potted plant': 35, 'handbag': 32, 'bowl': 10, 'bench': 7, 'bicycle': 6, 'bus': 4, 'cell phone': 3, 'sports ball': 2, 'cup': 1, 'refrigerator': 1, 'sandwich': 1}

## M2 error analysis (E3_best, conf=0.380 = max mean F1 0.816, IoU 0.5)

- FN_missed_Helmet_large: 9
- FN_missed_Helmet_medium(<96^2): 23
- FN_missed_Helmet_small(<32^2): 7
- FN_missed_No-Helmet_large: 35
- FN_missed_No-Helmet_medium(<96^2): 63
- FN_missed_No-Helmet_small(<32^2): 5
- FN_swap_gt_Helmet: 3
- FN_swap_gt_No-Helmet: 38
- FP_background: 38
- FP_duplicate: 4
- FP_localization: 19
- FP_swap_pred_Helmet: 48
- FP_swap_pred_No-Helmet: 6
- TP: 681

