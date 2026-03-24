import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
import sounddevice as sd
import queue
import threading
import librosa
import soundfile as sf
from facenet_pytorch import MTCNN, InceptionResnetV1
import torch
import sqlite3

DB_PATH = 'face_db.sqlite'

# Initialize FaceNet and MTCNN

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
mtcnn = MTCNN(image_size=160, margin=0, min_face_size=20, device=device, keep_all=True)
facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

SOUND_DURATION = 2  # seconds
SOUND_SAMPLE_RATE = 22050
ALARM_FILE = 'alarm.wav'  # Path to alarm sound file (relative to this script)

# Face recognition helpers
def get_facenet_embedding(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    face = mtcnn(img_rgb)
    if face is not None:
        if isinstance(face, torch.Tensor):
            if face.ndim == 3 and face.shape[0] == 3:
                with torch.no_grad():
                    embedding = facenet(face.unsqueeze(0).to(device)).cpu().numpy()[0]
                return embedding
            elif face.ndim == 4 and face.shape[1] == 3:
                with torch.no_grad():
                    embedding = facenet(face[0:1].to(device)).cpu().numpy()[0]
                return embedding
    return None

def get_all_faces():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT name, encoding FROM faces')
    rows = c.fetchall()
    conn.close()
    names = []
    encodings = []
    for name, enc in rows:
        names.append(name)
        encodings.append(np.frombuffer(enc, dtype=np.float32))
    return names, encodings


# Sound authentication logic
def record_sound(duration=SOUND_DURATION, sample_rate=SOUND_SAMPLE_RATE):
    print("Recording sound...")
    recording = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
    sd.wait()
    return np.squeeze(recording)

def compare_sound_to_alarm(recorded, alarm_path=ALARM_FILE, sample_rate=SOUND_SAMPLE_RATE):
    try:
        alarm, alarm_sr = librosa.load(alarm_path, sr=sample_rate)
        # Extract MFCC features
        mfcc_alarm = librosa.feature.mfcc(y=alarm, sr=sample_rate, n_mfcc=13)
        mfcc_recorded = librosa.feature.mfcc(y=recorded, sr=sample_rate, n_mfcc=13)
        # Compare using DTW (Dynamic Time Warping)
        dist, _ = librosa.sequence.dtw(mfcc_alarm, mfcc_recorded)
        min_dist = dist[-1, -1]
        print(f"DTW distance to alarm: {min_dist}")
        # Threshold may need tuning; lower means more similar
        return min_dist < 5000
    except Exception as e:
        print(f"Error comparing sound: {e}")
        return False

# GUI logic
class AuthWindow:
    def __init__(self, master):
        self.master = master
        master.title('Face & Sound Authentication')
        self.label = tk.Label(master, text='Select an image for authentication:')
        self.label.pack(pady=10)
        self.select_btn = tk.Button(master, text='Select Image', command=self.select_image)
        self.select_btn.pack(pady=5)
        self.status_label = tk.Label(master, text='', fg='blue')
        self.status_label.pack(pady=10)

    def select_image(self):
        img_path = filedialog.askopenfilename(title='Select image', filetypes=[('Image Files', '*.jpg *.jpeg *.png *.bmp')])
        if not img_path:
            self.status_label.config(text='No image selected.')
            return
        img = cv2.imread(img_path)
        if img is None:
            self.status_label.config(text='Error loading image.')
            return
        boxes_img, _ = mtcnn.detect(img)
        names_db_img, encodings_db_img = get_all_faces()
        found_face = False
        label = 'Unknown'
        if boxes_img is not None and len(boxes_img) > 0:
            for i, box in enumerate(boxes_img):
                x1, y1, x2, y2 = [int(b) for b in box]
                face_img = img[y1:y2, x1:x2]
                embedding = get_facenet_embedding(face_img)
                if embedding is None:
                    continue
                found_face = True
                if encodings_db_img:
                    dists = [np.linalg.norm(embedding - db_enc) for db_enc in encodings_db_img if db_enc.shape == embedding.shape]
                    if dists:
                        best_match_index = int(np.argmin(dists))
                        min_dist = dists[best_match_index]
                        if min_dist < 1.0:
                            label = f'{names_db_img[best_match_index]} (Face OK)'
                        else:
                            label = 'Unknown/Morph!'
                    else:
                        label = 'No compatible embeddings in DB.'
                else:
                    label = 'No registered faces.'
                break
        if not found_face:
            self.status_label.config(text='No face found in image.')
            return
        # Sound detection
        self.status_label.config(text='Please play the alarm sound now...')
        self.master.update()
        recorded = record_sound()
        sound_ok = compare_sound_to_alarm(recorded)
        if label.endswith('(Face OK)') and sound_ok:
            messagebox.showinfo('Authentication', f'Authentication successful for {label} (Alarm detected)')
            self.status_label.config(text='Authentication successful!')
        elif label.endswith('(Face OK)') and not sound_ok:
            messagebox.showwarning('Authentication', 'Face matched, but alarm sound not detected. Authentication failed.')
            self.status_label.config(text='Face matched, but alarm sound not detected.')
        else:
            messagebox.showerror('Authentication', 'Authentication failed. Face not recognized.')
            self.status_label.config(text='Authentication failed.')

if __name__ == '__main__':
    root = tk.Tk()
    app = AuthWindow(root)
    root.mainloop()
