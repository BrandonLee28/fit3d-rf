# Biomechanical Stress Analysis

**Georgia Tech machine learning group project · 2025**

This project explored how exercise-video pose tracks can be used to estimate a movement-based stress score and identify the joint with the highest estimated stress. The recovered code includes the pose-to-feature pipeline, a two-stage random-forest baseline, and evaluation plots.

## How it works

| Stage | Approach |
| --- | --- |
| Pose extraction | Read the frame rate with OpenCV and extract 2D body keypoints with YOLOv8-Pose. |
| Feature engineering | Normalize keypoints by hip width. Summarize joint angles, angular velocity and acceleration, range of motion, and left–right asymmetry per clip. |
| Regression | Fit a scikit-learn random forest per joint to estimate its continuous stress proxy. |
| Classification | Train a second random forest to identify the highest-scoring joint using motion features and out-of-fold predictions from the regressors. |

- [Feature engineering and training notebook](proj_files/randomforest.ipynb)
- [Evaluation plots notebook](proj_files/visuals.ipynb)

## Run the synthetic demo

From the repository root, use Python 3.13. The demo generates 120 synthetic keypoint tracks and runs feature engineering, training, and plotting. It needs no videos or pose model weights.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/make_demo_keypoints.py
cd proj_files
jupyter nbconvert --to notebook --execute --stdout --ExecutePreprocessor.timeout=180 randomforest.ipynb > /dev/null
jupyter nbconvert --to notebook --execute --stdout visuals.ipynb > /dev/null
```

Training writes metrics, predictions, and fitted models under `proj_files/models/`. Run `visuals.ipynb` in a notebook editor to view the per-joint R² chart and the classifier confusion matrix. On a second run, reuse the generated keypoint CSV and skip the generator.

## Use local video

Install `ultralytics`, place authorized clips at `proj_files/fit3d/<clip-id>/source.mp4`, and enable `RUN_POSE` in the training notebook. Pose extraction writes the same input CSV used by the demo, so save any existing keypoint file first. [Fit3D dataset and access terms](https://fit3d.imar.ro/legal)

## Results and limitations

The course report records **84% classification accuracy** for predicting the highest-scoring joint in an early random-forest run that the team later identified as having a preprocessing error. The original dataset split and run artifacts are unavailable, so the figure is historical and has not been reproduced.

The recovered notebook derives its default target scores from motion features that also serve as predictors. It standardizes those scores before the train/test split, so the reported fit reflects proxy reconstruction with shared preprocessing. Measuring real joint loading or injury risk would require independent labels and evaluation on held-out participants. The report also describes neural-network and K-means experiments. Their implementations were unavailable in the recovered archive.

## Credits

Group 20 included Brandon Davidson, Nishanth Mitte, Parth Ahuja, Tisha Thakkar, and Shreshtha Mahurkar. Brandon contributed to preprocessing, random-forest and neural-network implementation, and model comparison.

[Brandon Davidson’s portfolio](https://brandondavidson.live/projects)
