# Labbis: Somali market clothing classifier

Online: https://final-project-dataset-somali-cloth-dataset-using-ml-nliyzdayul.streamlit.app

The app takes one or more photos and shows the garment class, the percentage, information in Somali, and the part of the photo that decided the answer. It says so when a photo is not one of the six classes. When several faces are visible, each person's upper body gets its own answer. It never identifies people.

- Windows: double-click `FUR_APP.bat`.
- Any computer: `pip install -r requirements.txt`, then `streamlit run app.py`.

How it works:

1. `faces.py` looks for visible faces, only to know where the clothes are.
2. Photo with people: `checker.py` looks at the chest and the neck area below each face (and the legs when they show). Hats, glasses, the face and the background are left out. `skin.py` compares the chest with the skin of the same face; a bare chest gets no class. A collar or lapels with a tie under an outer layer is called a suit.
3. Photo of a garment: `checker.py` decides whether it is one of the six classes. The project SVM (`model.npz`, `features.py`) adds 40% of the vote, only when the photo looks like the project's own photos.
4. The red area is the class activation map of `checker.py`.

| Test on held-out images | Result |
|---|---|
| Project SVM alone, 693 project images | 87.9% |
| App, same images | 91.6% |
| Objects that are not garments, rejected (513 images) | 98% |
| People: right class first (166 photos, upper-body classes) | 71% |
| People: right class in the first two | 92% |
| People with clothes, wrongly called bare (120 photos) | 2 of 120 |

The bare-chest check was fitted on skin and clothing areas of Clothing Co-Parsing and tried on only a few photos of bare chests. It misses people seen from the side. The 71% and 92% were measured before this check was added.

The layer for garment photos was also trained with changed colours, zoomed parts and flipped copies of the training photos. A pink folded shirt in 26 colour versions was read as Shaati 23 times.

After these tests the layers were trained again with all outside images; the project's validation and test images were never used for training.

Outside data: EfficientNet-Lite0 weights (efficientnet_lite0_pytorch_model, Apache 2.0); MTCNN face detector weights (facenet-pytorch, MIT); Clothing dataset and its small version by Alexey Grigorev; Clothing Co-Parsing by Yang, Luo and Lin (Apache 2.0); ImageNet sample images (EliSchwartz on GitHub). No image from these sources is stored here.
