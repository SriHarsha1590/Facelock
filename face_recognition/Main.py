import sys
import cv2
import sqlite3
import numpy as np
import os
from facenet_pytorch import MTCNN, InceptionResnetV1
import torch

# For file dialogs in image check/registration
import tkinter as tk
from tkinter import filedialog

DB_PATH = 'face_db.sqlite'

# Initialize FaceNet and MTCNN
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
# Use keep_all=True for group face detection
mtcnn = MTCNN(image_size=160, margin=0, min_face_size=20, device=device, keep_all=True)
facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

def get_facenet_embedding(img_bgr):
    if img_bgr is None:
        print('Error: Image not loaded.')
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    face = mtcnn(img_rgb)
    # face can be a tensor of shape (3, 160, 160) or (N, 3, 160, 160)
    if face is not None:
        if isinstance(face, torch.Tensor):
            if face.ndim == 3 and face.shape[0] == 3:
                # Single face
                with torch.no_grad():
                    embedding = facenet(face.unsqueeze(0).to(device)).cpu().numpy()[0]
                return embedding
            elif face.ndim == 4 and face.shape[1] == 3:
                # Multiple faces, return the first one
                with torch.no_grad():
                    embedding = facenet(face[0:1].to(device)).cpu().numpy()[0]
                return embedding
    return None

def list_registered_user_names():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT name FROM faces')
    names = [row[0] for row in c.fetchall()]
    conn.close()
    return names

def count_registered_users():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT COUNT(*) FROM faces')
    count = c.fetchone()[0]
    conn.close()
    return count

# Database functions
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS faces (id INTEGER PRIMARY KEY, name TEXT, encoding BLOB)''')
    conn.commit()
    conn.close()

def register_face(name, encoding):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('INSERT INTO faces (name, encoding) VALUES (?, ?)', (name, encoding.tobytes()))
    conn.commit()
    conn.close()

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

def main():
    video_capture = None
    for cam_index in range(10):
        temp_capture = cv2.VideoCapture(cam_index)
        if temp_capture.isOpened():
            print(f'Using camera index {cam_index}')
            video_capture = temp_capture
            break
        temp_capture.release()
    if video_capture is None or not video_capture.isOpened():
        print('No available camera found in indices 0-9.')
        return
    mode = 'idle'  # idle, register, verify
    name = ''
    failed_frames = 0
    status = 'Press r to register, v to verify, q to quit.'
    all_labels_printed = set()
    try:
        import time
        last_print_time = 0
        print_interval = 1.0  # seconds
        while True:
            ret, frame = video_capture.read()
            if not ret:
                failed_frames += 1
                if failed_frames > 20:
                    print('Error: Failed to read frames from camera 20 times in a row. Exiting.')
                    break
                continue
            failed_frames = 0

            # Detect faces using MTCNN and get embeddings
            boxes, _ = mtcnn.detect(frame)
            names_db, encodings_db = get_all_faces()
            labels = []
            if boxes is not None:
                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = [int(b) for b in box]
                    face_img = frame[y1:y2, x1:x2]
                    embedding = get_facenet_embedding(face_img)
                    label = f'Face {i+1}'
                    if embedding is not None and encodings_db:
                        # Compare with all registered embeddings
                        dists = [np.linalg.norm(embedding - db_enc) for db_enc in encodings_db if db_enc.shape == embedding.shape]
                        if dists:
                            best_match_index = int(np.argmin(dists))
                            min_dist = dists[best_match_index]
                            if min_dist < 1.0:  # FaceNet threshold (tune as needed)
                                label = f'{names_db[best_match_index]}'
                                if min_dist > 0.8:
                                    label += ' (Morph?)'
                                else:
                                    label += ' (OK)'
                            else:
                                label = 'Unknown/Morph!'
                        else:
                            label = 'No compatible embeddings in DB.'
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                    if label not in all_labels_printed:
                        print(label)
                        all_labels_printed.add(label)

            if mode == 'register' and boxes is not None and len(boxes) > 0:
                # Use the first detected face for registration
                x1, y1, x2, y2 = [int(b) for b in boxes[0]]
                face_img = frame[y1:y2, x1:x2]
                face_embedding = get_facenet_embedding(face_img)
                cv2.putText(frame, 'Press s to save, c to cancel', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
            elif mode == 'verify' and boxes is not None and len(boxes) > 0:
                x1, y1, x2, y2 = [int(b) for b in boxes[0]]
                face_img = frame[y1:y2, x1:x2]
                face_embedding = get_facenet_embedding(face_img)
                cv2.putText(frame, 'Press s to verify, c to cancel', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
            else:
                face_embedding = None

            cv2.putText(frame, status, (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.imshow('Face Recognition (OpenCV Only)', frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('u'):
                    names = list_registered_user_names()
                    if names:
                        print('Registered users:')
                        for n in names:
                            print('-', n)
                    else:
                        print('No users registered.')

            elif key == ord('t'):
                # Image check handler: no DummyFile, always show image
                root = tk.Tk()
                root.withdraw()
                img_path = filedialog.askopenfilename(title='Select image to check', filetypes=[('Image Files', '*.jpg *.jpeg *.png *.bmp')])
                root.destroy()
                if not img_path:
                    print('No image selected.')
                    continue
                img = cv2.imread(img_path)
                if img is None:
                    print(f'Error: Could not load image from {img_path}')
                    continue
                boxes_img, _ = mtcnn.detect(img)
                names_db_img, encodings_db_img = get_all_faces()
                display_img = img.copy()
                found_face = False
                embedding_extraction_failed = False
                if boxes_img is not None and len(boxes_img) > 0:
                    for i, box in enumerate(boxes_img):
                        x1, y1, x2, y2 = [int(b) for b in box]
                        face_img = img[y1:y2, x1:x2]
                        embedding = get_facenet_embedding(face_img)
                        if embedding is None:
                            print(f"Warning: Could not extract embedding for face {i+1}. Skipping.")
                            embedding_extraction_failed = True
                            continue
                        found_face = True
                        label = f'Face {i+1}'
                        if encodings_db_img:
                            dists = [np.linalg.norm(embedding - db_enc) for db_enc in encodings_db_img if db_enc.shape == embedding.shape]
                            if dists:
                                best_match_index = int(np.argmin(dists))
                                min_dist = dists[best_match_index]
                                if min_dist < 1.0:
                                    label = f'{names_db_img[best_match_index]}'
                                    if min_dist > 0.8:
                                        label += ' (Morph?)'
                                    else:
                                        label += ' (OK)'
                                else:
                                    label = 'Unknown/Morph!'
                            else:
                                label = 'No compatible embeddings in DB.'
                        cv2.rectangle(display_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(display_img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                        print(label)
                if not found_face:
                    if embedding_extraction_failed:
                        print('No valid face embedding could be extracted from the image.')
                    else:
                        print('No face found in the image.')
                if found_face:
                    cv2.imshow('Checked Image', display_img)
                    cv2.waitKey(0)
                    cv2.destroyWindow('Checked Image')

            elif key == ord('q'):
                break

            elif key == ord('r'):
                mode = 'register'
                name = input('Enter name for registration: ')
                status = f'Register mode: Show face and press s to save.'

            elif key == ord('i'):
                try:
                    root = tk.Tk()
                    root.withdraw()
                    img_path = filedialog.askopenfilename(title='Select image for registration', filetypes=[('Image Files', '*.jpg *.jpeg *.png *.bmp')])
                    root.destroy()
                    if not img_path:
                        print('No image selected.')
                        continue
                    name = input('Enter name for registration: ')
                    img = cv2.imread(img_path)
                    if img is None:
                        print(f'Error: Could not load image from {img_path}')
                        continue
                    # Detect face in the image and use the first face crop for registration
                    boxes_img, _ = mtcnn.detect(img)
                    if boxes_img is not None and len(boxes_img) > 0:
                        x1, y1, x2, y2 = [int(b) for b in boxes_img[0]]
                        face_img = img[y1:y2, x1:x2]
                        embedding = get_facenet_embedding(face_img)
                        if embedding is None:
                            print('No face found or could not encode face in the image.')
                            continue
                        register_face(name, embedding.astype(np.float32))
                        print(f'Face registered for {name} from image.')
                    else:
                        print('No face found in the image for registration.')
                except Exception as e:
                    print(f'Error registering from image: {e}')

            elif key == ord('l'):
                count = count_registered_users()
                print(f'Total registered users: {count}')

            elif key == ord('v'):
                mode = 'verify'
                status = f'Verify mode: Show face and press s to verify.'

            elif key == ord('c'):
                mode = 'idle'
                status = 'Press r to register, v to verify, q to quit.'

            elif key == ord('s') and mode == 'register' and face_embedding is not None:
                register_face(name, face_embedding.astype(np.float32))
                status = f'Face registered for {name}. Press r/v/q.'
                mode = 'idle'

            elif key == ord('s') and mode == 'verify' and face_embedding is not None:
                # Verification is now handled live for all faces
                status = 'Verification done. Press r/v/q.'
                mode = 'idle'

    except Exception as e:
        print(f'Exception in main loop: {e}')
    finally:
        video_capture.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()


