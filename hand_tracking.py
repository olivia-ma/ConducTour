# https://www.youtube.com/watch?v=vQZ4IvB07ec

# hand tracking, really quick, can see detections IN REAL-TIME
import mediapipe as mp
# connect to webcam feed
import cv2
# working with outputs from mediapipe model
import numpy as np
# generate uuid for image name
import uuid
# os for python, allowing to work with different os systems
import os

# easier to render different landmarks/joints in hand
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands


# create output folder if it doesn't exist
if not os.path.exists("Output Images"):
    os.mkdir("Output Images")

# getting webcam feed
cap = cv2.VideoCapture(0)

# hands is working with this model
# setting how accurate model is(detection = initial detection, tracking = tracking after)
with mp_hands.Hands(min_detection_confidence=0.8, min_tracking_confidence=0.5) as hands:    
    # reading through each frame from webcam
    while cap.isOpened():
        ret, frame = cap.read() # read from webcam, frame represents image from webcam
        
        # detections
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # recolor frame from webcam, convert from BGR to RGB
        
        # flip horizontally 
        image = cv2.flip(image, 1)

        image.flags.writeable = False    # writeable flag = false
        results = hands.process(image)  # MAKING DETECTION
        image.flags.writeable = True    # writeable flag = true, allows us to render and draw on image
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) # recolored to BGR
        # print(results)  # print detection results
        
        h, w, _ = image.shape
        
        # check if any results in array
        if results.multi_hand_landmarks and results.multi_handedness:
            # loop through each result
            for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # draw landmarks
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                                          mp_drawing.DrawingSpec(color=(121, 22, 76), thickness = 2, circle_radius = 4,),  # landmark colors
                                          mp_drawing.DrawingSpec(color=(121, 44, 250), thickness = 2, circle_radius = 2,))  # line color
                
                # get handedness (left/right)
                handedness = results.multi_handedness[hand_idx].classification[0].label
                
                # choose index finger tip (landmark 8) for coordinates
                x = int(hand_landmarks.landmark[8].x * w)
                y = int(hand_landmarks.landmark[8].y * h)

                # draw coordinates text only if inside the image
                if 0 <= x < w and 0 <= y < h:
                    coord_text = f"{handedness}: ({x}, {y})"
                    cv2.putText(image, coord_text, (x, y - 20),
                                cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 0), 2)
                    
        # # saves image
        # cv2.imwrite(
        #     os.path.join(
        #         'Output Images', # store in output images folder
        #         '{}.jpg'.format(uuid.uuid1())), # naming image
        #     image)    
        
        cv2.imshow('Hand Tracking', image)  # render image  

        #   gracefully closes window 
        if cv2.waitKey(10) & 0xFF == ord('q'):  
            break
# release webcam
cap.release()
# closes frame
cv2.destroyAllWindows()
