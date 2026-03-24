# Authentication logic: require both face and sound to match registered pair
def authenticate_face_and_sound(img_path, sample_rate=22050, face_threshold=1.0, sound_threshold=5000, alarm_path='alarm.wav'):
    import pickle
    img = cv2.imread(img_path)
    if img is None:
        print('Error loading image for authentication.')
        return False, 'Image error'
    boxes_img, _ = mtcnn.detect(img)
    if boxes_img is None or len(boxes_img) == 0:
        print('No face found in image for authentication.')
        return False, 'No face found'
    x1, y1, x2, y2 = [int(b) for b in boxes_img[0]]
    face_img = img[y1:y2, x1:x2]
    embedding = get_facenet_embedding(face_img)
    if embedding is None:
        print('Could not extract face embedding for authentication.')
        return False, 'No embedding'
    # Extract MFCC from internal alarm sound (not user recording)
    alarm, _ = librosa.load(alarm_path, sr=sample_rate)
    mfcc_alarm = librosa.feature.mfcc(y=alarm, sr=sample_rate, n_mfcc=SOUND_MFCC_DIM)
    # Load all registered faces and sound MFCCs
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT name, encoding, sound_mfcc FROM faces')
    rows = c.fetchall()
    conn.close()
    for name, enc, sound_mfcc_bytes in rows:
        if sound_mfcc_bytes is None:
            continue
        db_embedding = np.frombuffer(enc, dtype=np.float32)
        db_mfcc = pickle.loads(sound_mfcc_bytes)
        # Face match (require exact same image)
        face_dist = np.linalg.norm(embedding - db_embedding)
        # Sound match (DTW)
        dist, _ = librosa.sequence.dtw(db_mfcc, mfcc_alarm)
        sound_dist = dist[-1, -1]
        print(f'Checking {name}: face_dist={face_dist}, sound_dist={sound_dist}')
        if face_dist == 0.0 and sound_dist < sound_threshold:
            return True, f'Authenticated as {name}'
    return False, 'No matching face+sound pair found'
# Registration logic: select image, use internal alarm sound, store both in DB
def register_face_with_sound(name, img_path, alarm_path='alarm.wav', sample_rate=22050):
    img = cv2.imread(img_path)
    if img is None:
        print('Error loading image for registration.')
        return False
    boxes_img, _ = mtcnn.detect(img)
    if boxes_img is None or len(boxes_img) == 0:
        print('No face found in image for registration.')
        return False
    x1, y1, x2, y2 = [int(b) for b in boxes_img[0]]
    face_img = img[y1:y2, x1:x2]
    embedding = get_facenet_embedding(face_img)
    if embedding is None:
        print('Could not extract face embedding for registration.')
        return False
    # Extract MFCC from internal alarm sound
    alarm, _ = librosa.load(alarm_path, sr=sample_rate)
    mfcc_alarm = librosa.feature.mfcc(y=alarm, sr=sample_rate, n_mfcc=SOUND_MFCC_DIM)
    mfcc_bytes = pickle.dumps(mfcc_alarm)
    # Store in DB
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('INSERT INTO faces (name, encoding, sound_mfcc) VALUES (?, ?, ?)', (name, embedding.astype(np.float32).tobytes(), mfcc_bytes))
    conn.commit()
    conn.close()
    print(f'Registered {name} with face and alarm sound.')
    return True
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
import pickle

DB_PATH = 'face_db.sqlite'
SOUND_MFCC_DIM = 13


# Initialize FaceNet and MTCNN
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
mtcnn = MTCNN(image_size=160, margin=0, min_face_size=20, device=device, keep_all=True)
facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# Database schema update: add sound_mfcc BLOB
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS faces (
        id INTEGER PRIMARY KEY,
        name TEXT,
        encoding BLOB,
        sound_mfcc BLOB
    )''')
    conn.commit()
    conn.close()

SOUND_DURATION = 5  # seconds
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
        return min_dist < 320000
    except Exception as e:
        print(f"Error comparing sound: {e}")
        return False

# GUI logic
class AuthWindow:
    def __init__(self, master):
        self.master = master
        master.title('Face & Sound Authentication')
        self.label = tk.Label(master, text='Select an option:')
        self.label.pack(pady=10)
        self.register_btn = tk.Button(master, text='Register Face+Sound', command=self.register)
        self.register_btn.pack(pady=5)
        self.auth_btn = tk.Button(master, text='Authenticate', command=self.authenticate)
        self.auth_btn.pack(pady=5)
        self.status_label = tk.Label(master, text='', fg='blue')
        self.status_label.pack(pady=10)

    def register(self):
        name = tk.simpledialog.askstring('Register', 'Enter your name:')
        if not name:
            self.status_label.config(text='Registration cancelled.')
            return
        img_path = filedialog.askopenfilename(title='Select image for registration', filetypes=[('Image Files', '*.jpg *.jpeg *.png *.bmp')])
        if not img_path:
            self.status_label.config(text='No image selected for registration.')
            return
        ok = register_face_with_sound(name, img_path)
        if ok:
            self.status_label.config(text=f'Registration successful for {name}.')
        else:
            self.status_label.config(text='Registration failed.')

    def authenticate(self):
        img_path = filedialog.askopenfilename(title='Select image for authentication', filetypes=[('Image Files', '*.jpg *.jpeg *.png *.bmp')])
        if not img_path:
            self.status_label.config(text='No image selected for authentication.')
            return
        self.status_label.config(text='Authenticating with internal alarm sound...')
        self.master.update()
        ok, msg = authenticate_face_and_sound(img_path)
        if ok:
            messagebox.showinfo('Authentication', msg)
            self.status_label.config(text='Authentication successful!')
        else:
            messagebox.showerror('Authentication', msg)
            self.status_label.config(text='Authentication failed.')

if __name__ == '__main__':
    init_db()
    root = tk.Tk()
    app = AuthWindow(root)
    root.mainloop()
