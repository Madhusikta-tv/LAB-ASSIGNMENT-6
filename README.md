# C301 · Siamese Neural Network Face Recognition

CSE 4192 — Machine Learning Projects with Python · **Lab Assignment 06**

**Group C301**

| Member | Regd. No. |
|---|---|
| Madhusikta Tanaya Singh | 2341019496 |
| Pree Om Priyadarshi Kamila | 2341011004 |
| P Om Prakash | 2341015006 |
| Aditya Hrudaya Samal | 2341019295 |

---

Face verification with a Siamese network: a shared CNN maps each face to a 128-d embedding,
the Euclidean distance between two embeddings is trained with contrastive loss, and a
distance threshold decides *same person / different person*. Faces are found with the
Viola–Jones Haar cascade, enrolled users are stored in SQLite, and a menu-driven app ties
registration and authentication together.

## Contents

```
Lab06_Siamese_Face_Recognition_C301.ipynb   full Colab run (writes the modules below, trains, evaluates, tests)
utils.py                    data loading, preprocessing (112x92 grayscale), pair generation, shared CNN,
                            Euclidean distance, contrastive loss
siamese_nn.py               build / train / evaluate; saves models/siamese_nn.h5, shared weights, threshold.json
face_detection.py           Viola–Jones detection + webcam capture (browser camera on Colab, cv2 locally)
database.py                 SQLite storage of enrolled users and their embeddings
face_recognition_system.py  embedding, distance to each user (mean of the 3 closest references), accept / reject
onboarding.py               user enrolment (captures several face images, stores their embeddings)
app.py                      menu application: register, recognise, list, delete
download_data.py            fetches the AT&T (ORL) faces dataset and creates the working folders
```

## Data

AT&T (ORL) Database of Faces — 40 people × 10 images. Identities are split **32 train / 8 test**,
so the test pairs contain people the network never saw. Each image yields 5 positive and
5 negative pairs.

## Run

**Colab (recommended):** open the notebook and run all cells. Webcam cells use the browser camera.

**Local:**
```bash
pip install -r requirements.txt
python download_data.py
python siamese_nn.py        # trains 10 epochs, writes models/ and the decision threshold
python app.py               # menu application (needs a webcam)
```

Results (ROC-AUC, threshold sweep, FAR/FRR, test cases) are in the lab report.
The outputs of the live-webcam cells were cleared in the published notebook because they contain real faces.
