import cv2
import face_recognition
import sqlite3
import numpy as np

DB_PATH = 'face_db.sqlite'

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
        encodings.append(np.frombuffer(enc, dtype=np.float64))
    return names, encodings

def capture_face_from_cam():
    video_capture = cv2.VideoCapture(0)
    instructions = 'Press "s" to save face, "q" to quit.'
    face_encoding = None
    while True:
        ret, frame = video_capture.read()
        if not ret:
            continue
        rgb_frame = frame[:, :, ::-1]
        face_locations = face_recognition.face_locations(rgb_frame)
        if face_locations:
            for (top, right, bottom, left) in face_locations:
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            # Only encode the first face found
            encodings = face_recognition.face_encodings(rgb_frame, face_locations)
            if encodings:
                face_encoding = encodings[0]
                cv2.putText(frame, 'Face detected', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        else:
            cv2.putText(frame, 'No face detected', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        cv2.putText(frame, instructions, (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.imshow('Face Registration/Verification', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s') and face_encoding is not None:
            break
        elif key == ord('q'):
            face_encoding = None
            break
    video_capture.release()
    cv2.destroyAllWindows()
    return face_encoding

def verify_face():
    print('Show your face to the camera for verification...')
    encoding = capture_face_from_cam()
    if encoding is None:
        print('No face captured.')
        return
    names, encodings = get_all_faces()
    if not encodings:
        print('No faces registered in database.')
        return
    matches = face_recognition.compare_faces(encodings, encoding)
    face_distances = face_recognition.face_distance(encodings, encoding)
    best_match_index = np.argmin(face_distances)
    if matches[best_match_index]:
        print(f'Person recognized: {names[best_match_index]}')
        if face_distances[best_match_index] > 0.6:
            print('Warning: This may be a morphed or altered image!')
        else:
            print('Person is correct.')
    else:
        print('Unknown or morphed face detected!')

def main():
    init_db()
    while True:
        print('\n1. Register new face')
        print('2. Verify face')
        print('3. Exit')
        choice = input('Enter choice: ')
        if choice == '1':
            name = input('Enter name for registration: ')
            print('Show your face to the camera...')
            encoding = capture_face_from_cam()
            if encoding is not None:
                register_face(name, encoding)
                print(f'Face registered for {name}.')
            else:
                print('No face captured.')
        elif choice == '2':
            verify_face()
        elif choice == '3':
            break
        else:
            print('Invalid choice.')

if __name__ == '__main__':
    main()
