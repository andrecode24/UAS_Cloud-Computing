# Test-set evaluation (246 images, test_set_v4)

conf=0.001, iou=0.7, batch=4. M0 = COCO yolo26s, has no Helmet/No-Helmet classes -> 0.

| model | all_P | all_R | all_mAP50 | all_mAP50-95 | Helmet_P | Helmet_R | Helmet_mAP50 | Helmet_mAP50-95 | No-Helmet_P | No-Helmet_R | No-Helmet_mAP50 | No-Helmet_mAP50-95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| M1 | 0.7383 | 0.7039 | 0.7392 | 0.5041 | 0.7681 | 0.9044 | 0.9053 | 0.6742 | 0.7085 | 0.5035 | 0.5731 | 0.3341 |
| M2 | 0.8532 | 0.7788 | 0.8255 | 0.5612 | 0.8356 | 0.9044 | 0.9148 | 0.6743 | 0.8708 | 0.6533 | 0.7362 | 0.4481 |
| M2_seed1 | 0.8515 | 0.7786 | 0.8411 | 0.5715 | 0.8597 | 0.9104 | 0.9332 | 0.6991 | 0.8434 | 0.6469 | 0.7489 | 0.4440 |
| M2-M1 (abs) | 0.1149 | 0.0749 | 0.0863 | 0.0571 | 0.0675 | 0.0000 | 0.0095 | 0.0001 | 0.1623 | 0.1498 | 0.1631 | 0.1140 |
| M2-M1 (%) | 15.5653 | 10.6382 | 11.6738 | 11.3216 | 8.7928 | 0.0000 | 1.0468 | 0.0195 | 22.9077 | 29.7462 | 28.4610 | 34.1263 |
| M2 mean±diff (seed0,seed1) | 0.8524±0.0008 | 0.7787±0.0001 | 0.8333±0.0078 | 0.5664±0.0052 | 0.8476±0.0120 | 0.9074±0.0030 | 0.9240±0.0092 | 0.6867±0.0124 | 0.8571±0.0137 | 0.6501±0.0032 | 0.7426±0.0064 | 0.4461±0.0021 |

## Speed (NVIDIA GeForce RTX 3050 Laptop GPU, ms per image)

| model | imgsz | pre | inference | post | total | FPS |
|---|---|---|---|---|---|---|
| M1 | 640 | 2.56 | 11.23 | 2.96 | 16.76 | 59.7 |
| M2 | 960 | 6.87 | 19.04 | 3.54 | 29.45 | 34.0 |
| M2_seed1 | 960 | 2.86 | 18.91 | 2.71 | 24.47 | 40.9 |

## M0 detections over the test set (conf 0.25)

{'person': 1056, 'motorcycle': 751, 'car': 302, 'truck': 99, 'potted plant': 65, 'backpack': 65, 'bottle': 50, 'chair': 46, 'handbag': 37, 'bench': 18, 'bowl': 10, 'bicycle': 6, 'bus': 4, 'cell phone': 4, 'sports ball': 2, 'cup': 1, 'suitcase': 1, 'refrigerator': 1, 'sandwich': 1}

## M2 error analysis (E3_best, conf=0.380 = max mean F1 0.809, IoU 0.5)

- FN_missed_Helmet_large: 10
- FN_missed_Helmet_medium(<96^2): 28
- FN_missed_Helmet_small(<32^2): 7
- FN_missed_No-Helmet_large: 44
- FN_missed_No-Helmet_medium(<96^2): 67
- FN_missed_No-Helmet_small(<32^2): 6
- FN_swap_gt_Helmet: 3
- FN_swap_gt_No-Helmet: 45
- FP_background: 45
- FP_duplicate: 5
- FP_localization: 26
- FP_swap_pred_Helmet: 57
- FP_swap_pred_No-Helmet: 6
- TP: 765
