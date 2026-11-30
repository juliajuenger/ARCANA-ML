
# Setup:
#   python3 -m pip install edge_impulse_linux python-osc opencv-python pyaudio
#   chmod +x model.eim
# Run:
#   python3 tarot_osc.py
import os
import cv2
from collections import deque, Counter
from edge_impulse_linux.image import ImageImpulseRunner
from pythonosc.udp_client import SimpleUDPClient

MODEL = "model.eim"    
CAMERA = 0            
THRESHOLD = 0.8       
WINDOW = 10           
MIN_VOTES = 8         


FOLDER = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(FOLDER, MODEL)


def fit_longest_axis(img, w, h):
    
    ih, iw = img.shape[:2]
    scale = min(w / iw, h / ih)                      
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    small = cv2.resize(img, (nw, nh))
    top = (h - nh) // 2
    left = (w - nw) // 2
    return cv2.copyMakeBorder(small, top, h - nh - top, left, w - nw - left,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


osc = SimpleUDPClient("127.0.0.1", 7000)

history = deque(maxlen=WINDOW)  
current = None                  

camera = cv2.VideoCapture(CAMERA)  
if not camera.isOpened():
    raise SystemExit(f"Could not open camera {CAMERA}. Try another number.")

with ImageImpulseRunner(MODEL) as runner:
    info = runner.init()
    labels = info["model_parameters"]["labels"]
    IN_W = info["model_parameters"]["image_input_width"]    
    IN_H = info["model_parameters"]["image_input_height"]   
    print("Card numbers for TouchDesigner:")
    for i, name in enumerate(labels):
        print(f"  {i} = {name}")

    while True:
        # grab one frame from webcam
        ok, frame = camera.read()
        if not ok:
            continue

       
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxed = fit_longest_axis(rgb, IN_W, IN_H)
        features, model_view = runner.get_features_from_image(boxed)


        #  score for every label
        res = runner.classify(features)
        scores = res["result"]["classification"]
        best = max(scores, key=scores.get)   # label with the highest score
        conf = scores[best]

        # store this frame's guess. Unsure frames are stored as None (= "no vote").
        history.append(best if conf >= THRESHOLD else None)

        # count the votes (last 10 frames)
        winner, votes = Counter(history).most_common(1)[0]

        # only switch if a card clearly wins the vote
        if winner is not None and votes >= MIN_VOTES and winner != current:
            current = winner
            print(f">>> switched to {current}")

        # send to TouchDesigner every frame
        if current is not None:
            osc.send_message("/card", labels.index(current))
        osc.send_message("/conf", float(conf))

        top3 = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:3]
        print("  ".join(f"{name} {score:.2f}" for name, score in top3), f"| votes for {winner}: {votes}/{WINDOW}")
