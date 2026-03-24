import tkinter as tk
from tkinter import messagebox, filedialog, simpledialog
from PIL import Image, ImageTk
import cv2
import face_recognition
import sqlite3
import numpy as np
import threading
import os
import shutil
import sys
import platform
if platform.system() == 'Windows':
    import winsound


DB_PATH = 'face_db.sqlite'
# Change this to 1 or 2 if your camera is not detected at 0
CAMERA_INDEX = 0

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
        encodings.append(np.frombuffer(enc, dtype=np.float64))
    return names, encodings

class FaceApp:
    def __init__(self, root):
        self.root = root
        self.root.title('Face Registration & Verification')
        self.video_capture = cv2.VideoCapture(CAMERA_INDEX)
        self.current_frame = None
        self.face_encoding = None
        self.mode = None  # 'register' or 'verify'
        self.running = True
        self.create_widgets()
        self.update_frame()

    def create_widgets(self):
        self.canvas = tk.Label(self.root)
        self.canvas.pack()

        self.name_label = tk.Label(self.root, text='Name:')
        self.name_label.pack()
        self.name_entry = tk.Entry(self.root)
        self.name_entry.pack()

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=10)
        self.register_btn = tk.Button(btn_frame, text='Register Face', command=self.start_register)
        self.register_btn.pack(side=tk.LEFT, padx=5)
        self.verify_btn = tk.Button(btn_frame, text='Verify Face', command=self.start_verify)
        self.verify_btn.pack(side=tk.LEFT, padx=5)
        self.list_btn = tk.Button(btn_frame, text='List Users', command=self.list_users)
        self.list_btn.pack(side=tk.LEFT, padx=5)
        self.export_btn = tk.Button(btn_frame, text='Export DB', command=self.export_db)
        self.export_btn.pack(side=tk.LEFT, padx=5)
        self.import_btn = tk.Button(btn_frame, text='Import DB', command=self.import_db)
        self.import_btn.pack(side=tk.LEFT, padx=5)
        self.theme_btn = tk.Button(btn_frame, text='Toggle Theme', command=self.toggle_theme)
        self.theme_btn.pack(side=tk.LEFT, padx=5)
        self.quit_btn = tk.Button(btn_frame, text='Quit', command=self.quit_app)
        self.quit_btn.pack(side=tk.LEFT, padx=5)

        self.status_label = tk.Label(self.root, text='', fg='blue')
        self.status_label.pack()

        self.dark_mode = False
        self.set_theme()

    def update_frame(self):
        if not self.running:
            return
        try:
            ret, frame = self.video_capture.read()
            if not ret or frame is None:
                self.status_label.config(text='Camera not available. Please check your webcam.', fg='red')
                self.root.after(500, self.update_frame)
                return
            # Reduce frame size for faster processing
            small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            rgb_small_frame = small_frame[:, :, ::-1]
            face_locations = face_recognition.face_locations(rgb_small_frame)
            print(f"Faces detected this frame: {len(face_locations)}")
            # Debug window for raw camera feed
            cv2.imshow('Raw Camera Feed (Debug)', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.quit_app()
                return
            encodings = []
            if face_locations:
                encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
                for i, (top, right, bottom, left) in enumerate(face_locations):
                    # Scale back up face locations for original frame
                    top *= 2
                    right *= 2
                    bottom *= 2
                    left *= 2
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                    cv2.putText(frame, f'Face {i+1}', (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                if encodings:
                    self.face_encoding = encodings[0]
                    cv2.putText(frame, 'Face(s) detected', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            else:
                self.face_encoding = None
                cv2.putText(frame, 'No face detected', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image=img)
            self.canvas.imgtk = imgtk
            self.canvas.configure(image=imgtk)
        except Exception as e:
            self.status_label.config(text=f'Error: {e}', fg='red')
        self.root.after(30, self.update_frame)
    def list_users(self):
        names, _ = get_all_faces()
        if not names:
            messagebox.showinfo('Registered Users', 'No users registered.')
        else:
            messagebox.showinfo('Registered Users', '\n'.join(names))

    def export_db(self):
        dest = filedialog.asksaveasfilename(defaultextension='.sqlite', filetypes=[('SQLite DB', '*.sqlite')])
        if dest:
            try:
                shutil.copy(DB_PATH, dest)
                messagebox.showinfo('Export DB', f'Database exported to {dest}')
            except Exception as e:
                messagebox.showerror('Export DB', f'Error: {e}')

    def import_db(self):
        src = filedialog.askopenfilename(filetypes=[('SQLite DB', '*.sqlite')])
        if src:
            try:
                shutil.copy(src, DB_PATH)
                messagebox.showinfo('Import DB', f'Database imported from {src}')
            except Exception as e:
                messagebox.showerror('Import DB', f'Error: {e}')

    def toggle_theme(self):
        self.dark_mode = not self.dark_mode
        self.set_theme()

    def set_theme(self):
        bg = '#222' if self.dark_mode else '#f0f0f0'
        fg = '#fff' if self.dark_mode else '#000'
        self.root.configure(bg=bg)
        for widget in self.root.winfo_children():
            try:
                widget.configure(bg=bg, fg=fg)
            except:
                pass

    def beep(self):
        try:
            if platform.system() == 'Windows':
                winsound.Beep(1000, 200)
            else:
                print('\a')
        except:
            pass

    def start_register(self):
        self.mode = 'register'
        name = self.name_entry.get().strip()
        if not name:
            self.status_label.config(text='Please enter a name for registration.', fg='red')
            self.beep()
            return
        if self.face_encoding is not None:
            register_face(name, self.face_encoding)
            self.status_label.config(text=f'Face registered for {name}.', fg='green')
            self.beep()
        else:
            self.status_label.config(text='No face detected for registration.', fg='red')
            self.beep()

    def start_verify(self):
        self.mode = 'verify'
        if self.face_encoding is None:
            self.status_label.config(text='No face detected for verification.', fg='red')
            self.beep()
            return
        names, encodings = get_all_faces()
        if not encodings:
            self.status_label.config(text='No faces registered in database.', fg='red')
            self.beep()
            return
        matches = face_recognition.compare_faces(encodings, self.face_encoding)
        face_distances = face_recognition.face_distance(encodings, self.face_encoding)
        best_match_index = np.argmin(face_distances)
        if matches[best_match_index]:
            msg = f'Person recognized: {names[best_match_index]}'
            if face_distances[best_match_index] > 0.6:
                msg += ' (Warning: Possible morphed/altered image!)'
                self.status_label.config(text=msg, fg='orange')
                self.beep()
            else:
                msg += ' (Person is correct)'
                self.status_label.config(text=msg, fg='green')
                self.beep()
        else:
            self.status_label.config(text='Unknown or morphed face detected!', fg='red')
            self.beep()

    def quit_app(self):
        self.running = False
        self.video_capture.release()
        self.root.destroy()

if __name__ == '__main__':
    init_db()
    root = tk.Tk()
    app = FaceApp(root)
    root.mainloop()
