import cv2
import mediapipe as mp
import pygame
import numpy as np
import threading
import time

class DrowsinessDetector:
    def __init__(self):
        # Inisialisasi MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Inisialisasi MediaPipe Drawing
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Inisialisasi Pygame untuk audio
        pygame.mixer.init()
        
        # Variabel untuk tracking mata tertutup
        self.closed_eyes_counter = 0
        self.drowsiness_threshold = 15  # Minimal 15 frame berturut-turut
        self.ear_threshold = 0.25  # Threshold untuk menentukan mata tertutup
        self.is_drowsy = False
        self.alert_sound = None
        
        # Index landmark untuk mata kiri dan kanan (MediaPipe Face Mesh)
        # Mata kiri: 33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
        # Mata kanan: 362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
        self.left_eye_landmarks = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.right_eye_landmarks = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        
        # Titik-titik spesifik untuk menghitung EAR
        # Mata kiri: vertikal (159, 145), (158, 153), horizontal (33, 133)
        # Mata kanan: vertikal (386, 374), (385, 380), horizontal (362, 263)
        self.left_eye_points = {
            'horizontal': [33, 133],
            'vertical1': [159, 145],
            'vertical2': [158, 153]
        }
        self.right_eye_points = {
            'horizontal': [362, 263],
            'vertical1': [386, 374],
            'vertical2': [385, 380]
        }
        
    def calculate_ear(self, eye_points, landmarks):
        """
        Menghitung Eye Aspect Ratio (EAR) berdasarkan landmark mata
        EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
        """
        # Ambil koordinat titik-titik mata
        horizontal_dist = self.euclidean_distance(
            landmarks[eye_points['horizontal'][0]], 
            landmarks[eye_points['horizontal'][1]]
        )
        
        vertical_dist1 = self.euclidean_distance(
            landmarks[eye_points['vertical1'][0]], 
            landmarks[eye_points['vertical1'][1]]
        )
        
        vertical_dist2 = self.euclidean_distance(
            landmarks[eye_points['vertical2'][0]], 
            landmarks[eye_points['vertical2'][1]]
        )
        
        # Hitung EAR
        ear = (vertical_dist1 + vertical_dist2) / (2.0 * horizontal_dist)
        return ear
    
    def euclidean_distance(self, point1, point2):
        """Menghitung jarak euclidean antara dua titik"""
        return np.sqrt((point1.x - point2.x)**2 + (point1.y - point2.y)**2)
    
    def draw_eye_bounding_box(self, image, landmarks, eye_landmarks, color=(0, 255, 0)):
        """Menggambar bounding box di sekitar mata"""
        h, w = image.shape[:2]
        
        # Ambil koordinat semua landmark mata
        eye_points = []
        for landmark_idx in eye_landmarks:
            x = int(landmarks[landmark_idx].x * w)
            y = int(landmarks[landmark_idx].y * h)
            eye_points.append((x, y))
        
        # Hitung bounding box
        if eye_points:
            x_coords = [p[0] for p in eye_points]
            y_coords = [p[1] for p in eye_points]
            
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)
            
            # Gambar bounding box
            cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, 2)
            
            return (x_min, y_min, x_max, y_max)
        return None
    
    def play_alert_sound(self):
        """Memainkan suara alert dalam thread terpisah"""
        try:
            if self.alert_sound is None:
                self.alert_sound = pygame.mixer.Sound('alert.opus')
            self.alert_sound.play(-1)  # Loop infinit
        except pygame.error as e:
            print(f"Error playing alert sound: {e}")
            print("Pastikan file 'alert.opus' ada di folder project")
    
    def stop_alert_sound(self):
        """Menghentikan suara alert"""
        try:
            if self.alert_sound:
                self.alert_sound.stop()
        except pygame.error as e:
            print(f"Error stopping alert sound: {e}")
    
    def detect_drowsiness(self):
        """Fungsi utama untuk deteksi kantuk"""
        # Inisialisasi kamera
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Tidak dapat mengakses kamera!")
            return
        
        print("Deteksi kantuk dimulai. Tekan 'q' untuk keluar.")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Tidak dapat membaca frame dari kamera!")
                break
            
            # Flip frame horizontal untuk efek mirror
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            
            # Konversi BGR ke RGB untuk MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Deteksi face mesh
            results = self.face_mesh.process(rgb_frame)
            
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    landmarks = face_landmarks.landmark
                    
                    # Hitung EAR untuk mata kiri dan kanan
                    left_ear = self.calculate_ear(self.left_eye_points, landmarks)
                    right_ear = self.calculate_ear(self.right_eye_points, landmarks)
                    
                    # Rata-rata EAR kedua mata
                    avg_ear = (left_ear + right_ear) / 2.0
                    
                    # Gambar bounding box mata
                    left_bbox = self.draw_eye_bounding_box(frame, landmarks, self.left_eye_landmarks, (0, 255, 0))
                    right_bbox = self.draw_eye_bounding_box(frame, landmarks, self.right_eye_landmarks, (0, 255, 0))
                    
                    # Cek apakah mata tertutup
                    if avg_ear < self.ear_threshold:
                        self.closed_eyes_counter += 1
                        
                        # Jika mata tertutup selama threshold frame
                        if self.closed_eyes_counter >= self.drowsiness_threshold:
                            if not self.is_drowsy:
                                self.is_drowsy = True
                                # Mainkan suara alert dalam thread terpisah
                                alert_thread = threading.Thread(target=self.play_alert_sound)
                                alert_thread.daemon = True
                                alert_thread.start()
                            
                            # Tampilkan peringatan
                            cv2.putText(frame, "ANDA MENGANTUK!", (50, 50), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                            
                            # Ubah warna bounding box menjadi merah
                            if left_bbox:
                                cv2.rectangle(frame, (left_bbox[0], left_bbox[1]), 
                                            (left_bbox[2], left_bbox[3]), (0, 0, 255), 3)
                            if right_bbox:
                                cv2.rectangle(frame, (right_bbox[0], right_bbox[1]), 
                                            (right_bbox[2], right_bbox[3]), (0, 0, 255), 3)
                    else:
                        # Mata terbuka, reset counter
                        self.closed_eyes_counter = 0
                        
                        # Hentikan alert jika sedang drowsy
                        if self.is_drowsy:
                            self.is_drowsy = False
                            self.stop_alert_sound()
                    
                    # Tampilkan informasi EAR
                    cv2.putText(frame, f"EAR: {avg_ear:.3f}", (50, h - 50), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    
                    # Tampilkan counter mata tertutup
                    cv2.putText(frame, f"Closed Eyes: {self.closed_eyes_counter}", (50, h - 20), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    # Tampilkan threshold
                    cv2.putText(frame, f"Threshold: {self.ear_threshold:.2f}", (w - 200, h - 50), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Tampilkan frame
            cv2.imshow('Drowsiness Detector', frame)
            
            # Keluar jika tombol 'q' ditekan
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        self.stop_alert_sound()
        cap.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()

def main():
    """Fungsi main untuk menjalankan program"""
    print("="*50)
    print("DROWSINESS DETECTOR")
    print("="*50)
    print("Instruksi:")
    print("- Pastikan wajah Anda terlihat jelas di kamera")
    print("- Jika mata tertutup 15 frame berturut-turut, alarm akan berbunyi")
    print("- Tekan 'q' untuk keluar dari program")
    print("="*50)
    
    # Inisialisasi dan jalankan detector
    detector = DrowsinessDetector()
    
    try:
        detector.detect_drowsiness()
    except KeyboardInterrupt:
        print("\nProgram dihentikan oleh user.")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        print("Program selesai.")

if __name__ == "__main__":
    main()