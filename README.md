# HEMA Blade Tracker

A computer vision tool I am building to analyse my own HEMA (historical European martial arts) sabre training. It finds the sword in video, tracks the fencer's body at the same time, and draws the path of the blade so I can look back at my cuts, guards and timing.

It is a personal project and still a work in progress.

## What it does

- **Blade detection:** a YOLOv8s model I trained to find four parts of the sabre in each frame: the guard, the front of the blade, the middle of the blade and the tip.
- **Pose tracking:** MediaPipe pose (heavy model) tracks the fencer's skeleton at the same time.
- **Smoothing:** gaps in the blade detections are filled in, then the grip, middle and tip paths are smoothed with a Gaussian filter run forwards and backwards so there is no lag.
- **Output:** an annotated video with the skeleton, the blade and a trail showing the path of the tip.
- **Hit logging:** an early version that saves the frame and time when a hit is detected.

## How I built the model

1. **Filming:** `capture_training_video.py` records my own training at 100 fps on a USB camera, with manual exposure so the blade is not too blurred. I also used online sparring videos.
2. **Frames:** `video_frame_extractor.py` pulls frames out of the videos and skips blurry ones.
3. **Labelling:** I labelled nearly 4,000 frames with my own tools:
   - `blade_dataset_labeler.py`: click the tip, middle, guard and pommel and it works out the boxes from a calibrated blade shape (`blade_calibration.json`, made with `blade_shape_calibrator.py` and `blade_color_picker.py`).
   - `blade_speed_labeler.py`: runs the current model on new frames, highest confidence first, so I only have to accept, fix or reject its boxes.
4. **Training:** `blade_model_trainer.py` for local runs, and `kaggle_pretrain_script.py` and `kaggle_training_script.py` to train on a free Kaggle T4 GPU, resuming from checkpoints if the session times out.
5. **Running it:** `pose_detector_video.py` records a session and then analyses it in three passes (detect, smooth, render).

## Things I learned along the way

- A blade is a hard thing to detect: thin, shiny, fast and often blurred, and the guard and blade sections look alike. Augmentation for rotation, scale, shear, exposure and mixup helped.
- One class (the back of the blade) had no examples in the labels and was dragging accuracy down, so I removed it.
- Freezing the backbone with too high a learning rate made the averaged weights blow up, so checkpoints silently stopped saving. Training with no frozen layers and a lower learning rate fixed it.
- Only zipping the labelled frames (not all 16,000) took the Kaggle upload from about 9.6 GB to under 1 GB.

## Running it

```
pip install -r requirements.txt
python pose_detector_video.py                            # record, then analyse
python pose_detector_video.py --video path/to/video.mp4  # analyse an existing video
python pose_detector_video.py --hand left --sigma 6
```

The trained blade model is in `models/blade_detector.pt`. The MediaPipe pose models are downloaded automatically the first time. The YOLOv8 base weights (`yolov8n.pt`, `yolov8s.pt`) are downloaded by Ultralytics when needed.

The training images and videos are not included because of their size and because some are not mine to share.

## Next steps

- Better hit detection and scoring.
- A second camera angle.
- Adding a wrist motion sensor (IMU) and combining it with the video for blade speed.
