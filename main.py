import cv2
import mediapipe as mp
import numpy as np
import os

# MediaPipe El Tespiti Kurulumu
mp_hands = mp.solutions.hands
# max_num_hands=1 ile tek el tespiti yaparak performansı artırıyoruz
hands = mp_hands.Hands(min_detection_confidence=0.8, min_tracking_confidence=0.8, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# 12 Farklı Renk Paleti (BGR Formatında)
colors = [
    (0, 0, 255),       # Kırmızı
    (0, 255, 0),       # Yeşil
    (255, 0, 0),       # Mavi
    (0, 255, 255),     # Sarı
    (255, 255, 0),     # Camgöbeği (Cyan)
    (255, 0, 255),     # Macenta
    (0, 165, 255),     # Turuncu
    (128, 0, 128),     # Mor
    (203, 192, 255),   # Pembe
    (0, 255, 127),     # Açık Yeşil (Lime)
    (139, 0, 0),       # Koyu Lacivert (Tema Rengi)
    (255, 255, 255)    # Silgi (Beyaz)
]

color_idx = 0
draw_color = colors[color_idx]

# Çizim yapılacak tuval ve fırça ayarları
canvas = None
xp, yp = 0, 0
brush_thickness = 25

# Kamera Başlatma (Gerçek zamanlı kamera işlemi)
cap = cv2.VideoCapture(0)
cap.set(3, 1280) # Genişlik
cap.set(4, 720)  # Yükseklik

# Arka planda boyanacak şablonu yükleme (Eğer klasörde varsa)
template_path = "sablon.jpg"
if os.path.exists(template_path):
    template_img = cv2.imread(template_path)
    template_img = cv2.resize(template_img, (1280, 720))
else:
    # Şablon yoksa beyaz bir sayfa oluştur
    template_img = np.ones((720, 1280, 3), np.uint8) * 255

while True:
    success, frame = cap.read()
    if not success:
        break
        
    # Kamerayı ayna efekti için yatay çeviriyoruz
    frame = cv2.flip(frame, 1)
    
    # Tuval (Canvas) ilk karede frame boyutlarına göre oluşturuluyor
    if canvas is None:
        canvas = np.zeros_like(frame)

    # MediaPipe RGB formatında çalıştığı için dönüştürme yapıyoruz
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    
    # Landmark koordinatlarını tutacağımız liste
    lm_list = []
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            for id, lm in enumerate(hand_landmarks.landmark):
                h, w, c = frame.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append([id, cx, cy])
                
    if len(lm_list) != 0:
        # İşaret parmağı (8) ve Orta parmak (12) uç koordinatları
        x1, y1 = lm_list[8][1:]
        x2, y2 = lm_list[12][1:]
        
        # Parmakların havada olup olmadığını kontrol etme
        fingers = []
        # Başparmak dışındaki parmaklar için havada olma durumu
        for id in [8, 12, 16, 20]:
            if lm_list[id][2] < lm_list[id - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)
                
        # 1. Seçim Modu: İşaret ve Orta parmak havadaysa (Çizim yapma, renk seç)
        if len(fingers) >= 2 and fingers[0] == 1 and fingers[1] == 1:
            xp, yp = 0, 0 # Çizim sürekliliğini sıfırla
            cv2.circle(frame, (x1, y1), 25, draw_color, cv2.FILLED)
            
            # Renk paleti alanında (y < 100) gezinme kontrolü
            if y1 < 100:
                # 1280 piksel genişliği 12 renge böldüğümüzde her kutu ~106 piksel
                box_width = 1280 // 12
                color_idx = x1 // box_width
                if color_idx < 12:
                    draw_color = colors[color_idx]
                    
        # 2. Çizim Modu: Sadece İşaret parmağı havadaysa
        if len(fingers) >= 2 and fingers[0] == 1 and fingers[1] == 0:
            cv2.circle(frame, (x1, y1), 15, draw_color, cv2.FILLED)
            
            # Eğer ilk kez çizime başlanıyorsa başlangıç noktasını ayarla
            if xp == 0 and yp == 0:
                xp, yp = x1, y1
                
            # Tuval üzerine çizim yapma
            if draw_color == (255, 255, 255):
                # Silgi ise daha kalın sil
                cv2.line(canvas, (xp, yp), (x1, y1), draw_color, brush_thickness * 3)
            else:
                cv2.line(canvas, (xp, yp), (x1, y1), draw_color, brush_thickness)
                
            xp, yp = x1, y1

    # Tuvali ve Şablonu birleştirme işlemleri
    canvas_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, img_inv = cv2.threshold(canvas_gray, 50, 255, cv2.THRESH_BINARY_INV)
    img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
    
    # Şablon resminin üzerine çizimleri entegre ediyoruz
    template_bg = cv2.bitwise_and(template_img, img_inv)
    template_bg = cv2.bitwise_or(template_bg, canvas)

    # Üst panele 12 rengin kutucuklarını çizme (Arayüz tasarımı)
    box_width = 1280 // 12
    # Premium görünüm için üst bar arka planı (Lacivert/Siyah tonları)
    cv2.rectangle(frame, (0, 0), (1280, 100), (40, 40, 40), cv2.FILLED) 
    
    for i, color in enumerate(colors):
        start_x = i * box_width
        end_x = (i + 1) * box_width
        # Seçili olan rengin kutusunu vurgula
        if draw_color == color:
            cv2.rectangle(frame, (start_x, 0), (end_x, 100), color, cv2.FILLED)
            cv2.rectangle(frame, (start_x, 0), (end_x, 100), (255, 255, 255), 3) # Seçiliye beyaz çerçeve
        else:
            cv2.rectangle(frame, (start_x+5, 5), (end_x-5, 95), color, cv2.FILLED)

    # --- TEK PENCERE BİRLEŞTİRME İŞLEMİ ---
    # Görüntüleri modern bir arayüzde yan yana göstermek için yarı boyutuna (640x360) küçültüyoruz
    frame_kucuk = cv2.resize(frame, (640, 360))
    template_kucuk = cv2.resize(template_bg, (640, 360))
    
    # Kamera ve şablonu yatay eksende (yan yana) birleştiriyoruz
    birlestirilmis_ekran = np.hstack((frame_kucuk, template_kucuk))

    # Ortaya çıkan arayüzü tek ve şık bir pencerede gösteriyoruz
    cv2.imshow("BL242 Goruntu Isleme Final Projesi", birlestirilmis_ekran)

    # 'q' tuşuna basıldığında çıkış yap
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()