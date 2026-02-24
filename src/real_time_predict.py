import cv2
import mediapipe as mp
import numpy as np
import joblib
import tkinter as tk
from tkinter import font as tkfont
from PIL import Image, ImageDraw, ImageFont, ImageTk

# ===== LOAD TRAINED MODEL =====
clf = joblib.load("nsl_model.pkl")
le = joblib.load("label_encoder.pkl")

# ===== MEDIA PIPE SETUP =====
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

MAX_HANDS = 2
LANDMARKS_PER_HAND = 21 * 3
FEATURE_LENGTH = MAX_HANDS * LANDMARKS_PER_HAND  # 126

# ===== LOAD FONT FOR DEVANAGARI (PIL) =====
try:
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 40)
except:
    try:
        font = ImageFont.truetype("/Library/Fonts/Arial Unicode.ttf", 40)
    except:
        font = ImageFont.load_default()


def put_unicode_text(img, text, position, font, color=(0, 255, 0)):
    """
    Put Unicode text on OpenCV image using PIL
    """
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def create_vertical_gradient(width, height, colors):
    """Create a vertical gradient PIL image using the list of colors."""
    gradient = Image.new('RGB', (width, height), color=0)
    draw = ImageDraw.Draw(gradient)
    # split into segments
    seg_h = height // (len(colors))
    for i, col in enumerate(colors):
        y0 = i * seg_h
        y1 = height if i == len(colors) - 1 else (i + 1) * seg_h
        draw.rectangle([0, y0, width, y1], fill=col)
    return gradient


class RealTimeApp:
    def __init__(self, root, width=800, height=600):
        self.root = root
        self.width = width
        self.height = height
        self.root.title('NSL Camera')

        # Color palette from the attached image (top -> bottom)
        self.palette = ['#fff8f8', '#fdeef0', '#f8d0d2', '#f4a7aa']

        # Header: use gradient background
        header_h = 80
        gradient_img = create_vertical_gradient(self.width, header_h, self.palette)
        self.header_bg = ImageTk.PhotoImage(gradient_img)
        self.header_label = tk.Label(root, image=self.header_bg)
        self.header_label.pack(fill='x')

        # Title text on header
        # Try to use Inter font if available, fallback to default
        available_fonts = list(tkfont.families())
        chosen_font = 'Inter' if 'Inter' in available_fonts else 'Helvetica'
        title_font = tkfont.Font(family=chosen_font, size=18, weight='bold')
        self.title = tk.Label(self.header_label, text='Nepali Sign Language Recognition System', bg=None, fg='white', font=title_font)
        # place centered in header
        self.title.place(relx=0.5, rely=0.5, anchor='center')

        # Video display area
        self.video_label = tk.Label(root)
        self.video_label.pack()

        # OpenCV capture
        self.cap = cv2.VideoCapture(0)

        # Start update loop
        self.root.protocol('WM_DELETE_WINDOW', self.on_closing)
        self.photo = None
        self.update_frame()

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            self.root.after(30, self.update_frame)
            return

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        landmarks = []
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

            if len(landmarks) < FEATURE_LENGTH:
                landmarks = np.pad(landmarks, (0, FEATURE_LENGTH - len(landmarks)), 'constant')

            landmarks = np.array(landmarks).reshape(1, -1)
            pred = clf.predict(landmarks)
            gesture_name = le.inverse_transform(pred)[0]

            # Draw gesture label using PIL to support Unicode
            frame = put_unicode_text(frame, f"Gesture: {gesture_name}", (10, 30), font, (0, 0, 0))

        # Convert to ImageTk
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img)
        # Resize to fit window width while keeping aspect
        img_pil = img_pil.resize((self.width, int(self.width * img_pil.height / img_pil.width)))
        self.photo = ImageTk.PhotoImage(image=img_pil)
        self.video_label.config(image=self.photo)

        self.root.after(10, self.update_frame)

    def on_closing(self):
        try:
            self.cap.release()
        except:
            pass
        try:
            hands.close()
        except:
            pass
        self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    app = RealTimeApp(root, width=900, height=700)
    root.mainloop()
