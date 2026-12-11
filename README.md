# Fire and Smoke Detection with YOLO26n

Fine-tuned YOLO26n (Ultralytics) that detects **fire** and **smoke** in images and video, with a Gradio app that raises an alert when detections are consistent over several frames.

**Author:** Rafeeq Shah

<!--- GitHub: https://github.com/RafeeqShah/fire-smoke-detection-yolo26
#- Hugging Face Space: add your Hugging Face Space link here-->

## Dataset
Smoke-Fire-Detection-YOLO on Kaggle (`sayedgamal99/smoke-fire-detection-yolo`), based on the D-Fire dataset: YOLO-format images with classes 0 = smoke, 1 = fire. It also contains images without any fire or smoke, which helps reduce false alarms.

| split   |   images |   with fire |   with smoke |   both |   neither (no fire/smoke) |   fire boxes |   smoke boxes |
|:--------|---------:|------------:|-------------:|-------:|--------------------------:|-------------:|--------------:|
| train   |    14122 |        3828 |         6894 |   3058 |                      6458 |         9638 |          7794 |
| val     |     3099 |         879 |         1550 |    705 |                      1375 |         2176 |          1756 |
| test    |     4306 |        1115 |         2081 |    895 |                      2005 |         2878 |          2315 |

![dataset overview](results/dataset_overview.png)
![sample images](results/sample_images_with_boxes.png)

## Training
- Model: pretrained `yolo26n.pt`, fine-tuned with Ultralytics
- Image size 640, batch 16, 30 epochs, GPU: Kaggle
- Training time: 82 minutes
- Best weights: `models/best.pt`

![training curves](results/training_curves.png)

## Results on the test set
| Class      |   Precision |   Recall |   mAP@50 |   mAP@50-95 |
|:-----------|------------:|---------:|---------:|------------:|
| smoke      |       82.94 |     76.6 |    82.69 |       51.06 |
| fire       |       72.56 |     61.6 |    70.18 |       36.79 |
| ALL (mean) |       77.75 |     69.1 |    76.43 |       43.92 |

Precision and recall are reported at the confidence that maximises F1 (Ultralytics convention). Inference speed per image (ms): {'preprocess': 0.5, 'inference': 2.55, 'loss': 0.0, 'postprocess': 0.38}.

**Fire:** precision 72.56%, recall 61.6%, mAP@50 70.18%, mAP@50-95 36.79%.
**Smoke:** precision 82.94%, recall 76.6%, mAP@50 82.69%, mAP@50-95 51.06%.
**Overall:** mAP@50 76.43%, mAP@50-95 43.92%.

![confusion matrices](results/confusion_matrices.png)
![PR and F1 curves](results/pr_f1_curves.png)
![test predictions](results/test_predictions.png)

### False alarms (images without fire or smoke)
Image-level check at different confidence thresholds. At the alert threshold (0.35) the model raised a false alarm on 1.0% of images that contain no fire or smoke.

|   Confidence |   Fire images detected (%) |   Smoke images detected (%) |   False alarms on images with no fire/smoke (%) |   Alert precision (%) |
|-------------:|---------------------------:|----------------------------:|------------------------------------------------:|----------------------:|
|         0.25 |                       93   |                        92.5 |                                             1.8 |                  98.3 |
|         0.35 |                       88.5 |                        86.2 |                                             1   |                  98.9 |
|         0.5  |                       70.6 |                        73.4 |                                             0.2 |                  99.8 |

## App
`app.py` is a Gradio app with three features:
1. **Image detection:** upload an image, see fire and smoke boxes with confidence scores, a detections table and an alert message.
2. **Video detection:** upload a video, frames are processed and shown with detections, a timeline of confidences and a table of alert events.
3. **Alert system:** an alert is raised for fire or smoke when the class is detected (confidence at least 0.35) in at least 5 of the last 10 processed frames. The window, the number of hits, the alert confidence and the frame step can all be changed in the app to reduce false alarms.

![alert timeline](results/alert_timeline.png)

Run it locally:
```bash
pip install -r requirements.txt
python app.py
```

## Repository
- `app.py`: Gradio app
- `models/best.pt`: trained weights
- `results/`: tables and figures
- `examples/`: example images and a short demo clip
- `notebooks/`: the training notebook (put the .ipynb you ran on Kaggle here)

## Credits
Dataset: D-Fire (GAIA solutions) and the Kaggle version by sayedgamal99. Model and training: Ultralytics YOLO26 (AGPL-3.0). App: Gradio.
