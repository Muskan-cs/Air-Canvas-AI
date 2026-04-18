import cv2
import mediapipe as mp
import numpy as np
import os

# --- Setup ---
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1, min_detection_confidence=0.85, min_tracking_confidence=0.8)
mpDraw = mp.solutions.drawing_utils 

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# --- Background Setup ---
bg_image_path = 'background.jpg' 
if os.path.exists(bg_image_path):
    glitter_bg = cv2.imread(bg_image_path)
    glitter_bg = cv2.resize(glitter_bg, (1280, 720))
else:
    glitter_bg = np.zeros((720, 1280, 3), np.uint8)
    for i in range(720):
        glitter_bg[i, :] = [80 + (i // 10), 20 + (i // 20), 30 + (i // 15)] 

canvas = np.zeros((720, 1280, 3), np.uint8)
xp, yp = 0, 0
drawColor = (255, 0, 255) # Default Pink
brushThickness = 8
eraserThickness = 50 

while True:
    success, img = cap.read()
    if not success: break
    
    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    # Keyboard Controls Logic
    key = cv2.waitKey(1) & 0xFF
    if key == ord('1'): drawColor = (255, 0, 0)     # Blue
    elif key == ord('2'): drawColor = (255, 0, 255)   # Pink
    elif key == ord('3'): drawColor = (0, 0, 255)     # Red
    elif key == ord('4'): drawColor = (0, 0, 0)       # Eraser
    elif key == ord('c'): canvas = np.zeros((720, 1280, 3), np.uint8)
    elif key == ord('q'): break

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)
            lmList = []
            for id, lm in enumerate(handLms.landmark):
                cx, cy = int(lm.x * 1280), int(lm.y * 720)
                lmList.append([id, cx, cy])

            if len(lmList) != 0:
                x1, y1 = lmList[8][1:]
                index_up = lmList[8][2] < lmList[6][2]
                middle_up = lmList[12][2] < lmList[10][2]

                if index_up and not middle_up:
                    if xp == 0 and yp == 0: xp, yp = x1, y1
                    if drawColor == (0, 0, 0):
                        cv2.line(canvas, (xp, yp), (x1, y1), (0, 0, 0), eraserThickness)
                    else:
                        cv2.line(canvas, (xp, yp), (x1, y1), drawColor, brushThickness)
                    xp, yp = x1, y1
                else:
                    xp, yp = 0, 0

    # --- MERGING ---
    imgGray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, imgInv = cv2.threshold(imgGray, 10, 255, cv2.THRESH_BINARY_INV)
    imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR)
    combined = cv2.bitwise_and(glitter_bg, imgInv)
    combined = cv2.bitwise_or(combined, canvas)
    final_output = cv2.addWeighted(combined, 0.7, img, 0.3, 0)

    # --- NAYA FEATURE: ON-SCREEN UI GUIDE (LEGEND) ---
    # Ek semi-transparent box banayenge side mein
    overlay = final_output.copy()
    cv2.rectangle(overlay, (10, 10), (300, 220), (0, 0, 0), -1)
    final_output = cv2.addWeighted(overlay, 0.5, final_output, 0.5, 0)

    # Text likhenge taaki naye user ko sab pata chale
    cv2.putText(final_output, "CONTROLS:", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(final_output, "1: Blue Color", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 100), 1)
    cv2.putText(final_output, "2: Pink Color", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 255), 1)
    cv2.putText(final_output, "3: Red Color", (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 255), 1)
    cv2.putText(final_output, "4: Eraser Mode", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(final_output, "C: Clear Canvas", (30, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

    # Current Status indicator
    curr_mode = "ERASER" if drawColor == (0,0,0) else "PEN"
    cv2.rectangle(final_output, (1030, 10), (1260, 60), (255, 255, 255), -1)
    cv2.putText(final_output, f"MODE: {curr_mode}", (1045, 45), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 0, 0), 2)

    cv2.imshow("Air Canvas Pro Max", final_output)

cap.release()
cv2.destroyAllWindows()