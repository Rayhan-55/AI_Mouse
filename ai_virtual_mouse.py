import cv2 as cv
import mediapipe as mp
import numpy as np
import autopy
import time
import math

# MediaPipe setup
mphands = mp.solutions.hands
hands = mphands.Hands(max_num_hands=1)
mpdraw = mp.solutions.drawing_utils

tipIds = [4, 8, 12, 16, 20]

# Screen size
wscr, hscr = autopy.screen.size()

# Camera size
wcam, hcam = 640, 480
frameR=100 #frame reduction
#smooting
smoth=7
plockx,pcoky=0,0
clockx,clocky=0,0


cap = cv.VideoCapture(1)
cap.set(3, wcam)
cap.set(4, hcam)

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv.flip(img, 1)
    imgRGB = cv.cvtColor(img, cv.COLOR_BGR2RGB)

    results = hands.process(imgRGB)
    lmlist = []
    fingers = []   # ✅ RESET EVERY FRAME

    if results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:
            for id, lm in enumerate(hand.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmlist.append([id, cx, cy])

            mpdraw.draw_landmarks(img, hand, mphands.HAND_CONNECTIONS)
    #reducing the problem of area
    cv.rectangle(img,(frameR,frameR),(wcam-frameR,hcam-frameR),(255,0,255),2)
    if len(lmlist) != 0:
        x1, y1 = lmlist[8][1:]   # index finger
        x2, y2 = lmlist[12][1:]  # middle finger

        # Thumb
        if lmlist[4][1] > lmlist[3][1]:
            fingers.append(1)
        else:
            fingers.append(0)

        # Other fingers
        for i in range(1, 5):
            if lmlist[tipIds[i]][2] < lmlist[tipIds[i] - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)

        # 4.only index finger moving mode 
        
        if len(fingers) >= 3 and fingers[1] == 1 and fingers[2] == 0:
            cv.rectangle
            x3 = np.interp(x1, (frameR, wcam-frameR), (0, wscr))
            y3 = np.interp(y1, (frameR, hcam-frameR), (0, hscr))
            #5smooth mouse:
            clockx=plockx +(x3-plockx) / smoth
            clocky=pcoky +(y3-pcoky) / smoth


            #7.Move Mouse
            autopy.mouse.move(clockx,clocky)
            cv.circle(img,(x1,y1),15,(0,255,0),cv.FILLED)
            plockx,pcoky=clockx,clocky
        #6.mouse click
        if len(fingers) >= 3 and fingers[1] == 1 and fingers[2] == 1:
            x1, y1 = lmlist[8][1], lmlist[8][2]
            x2, y2 = lmlist[12][1], lmlist[12][2]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            cv.circle(img, (x1, y1), 10, (255, 0, 255), cv.FILLED)
            cv.circle(img, (x2, y2), 10, (255, 0, 255), cv.FILLED)
            cv.circle(img, (cx, cy), 10, (255, 0, 255), cv.FILLED)
            cv.line(img, (x1, y1), (x2, y2), (0, 255, 0), 3)

            length = math.hypot(x2 - x1, y2 - y1) 
            print (length)
            if length<40:
                cv.circle(img,(cx,cy),15,(0,255,0),cv.FILLED)
                autopy.mouse.click()


    cv.imshow("Virtual Mouse", img)
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
