# Sign Language translation
inspired by [Nick Nochnack](https://github.com/nicknochnack). Extended number of classes to 7 with own collected data. added words: 'yes', 'no', 'help', 'eat'

# Setup
1. Install UV - `pip install uv`
2. Install all the dependencies `uv sync`


**Note:** The original pretrained model (3 classes) is automatically downloaded from Hugging Face Hub on first run and cached locally.

# Running
To run in real time, run :</br> 
`uv run src/realtime.py --pretrained 0` for the pretrained model (3 classes)</br>
or </br>
`uv run src/realtime.py --pretrained 1` (or just `uv run src/realtime.py`) for trained model (7 classes)</br>

**Note:** Models are automatically downloaded from Hugging Face Hub on first run if not available locally:
- 3-class model: `MagicAyyub/signdetr-pretrained`
- 7-class model: `MagicAyyub/signdetr-7classes`

<strong>N.B.</strong> you might need need to update your camera parameter in cv2.VideoCapture() to get the right webcam for your machine.

# Training your own model

## Collecting images 
1. Update classes in `src/utils/collect_images.py`
2. Run the script `uv run src/utils/collect_images.py`

## Labelling them 
1. Make sure label-studio is installed `uv pip list | grep label-studio`
2. Run the labelling tool `uv run label-studio`
3. Create new project, setup 
4. Labelling shortcuts CTRL + Enter submit, enter number per label 

## Training
1. Create a checkpoints folder `mkdir checkpoints`
2. Run the training pipeline `uv run src/train.py`
