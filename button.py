import cv2
from deepface import DeepFace
import serial
import time
import pandas as pd
from datetime import datetime

# Connect to Arduino
arduino = serial.Serial("COM5", 9600)  
time.sleep(2)

# Initialize webcam
cap = cv2.VideoCapture(0)
log_data = pd.DataFrame(columns=["timestamp", "emotion"])

print("Press 'q' to quit...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Try analyzing the face
    try:
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        emotion = result[0]['dominant_emotion']
        print("Detected emotion:", emotion)

        # Send signal to Arduino based on emotion
        if emotion == "happy":
            arduino.write(b'H')
        elif emotion == "sad":
            arduino.write(b'S')
        elif emotion == "angry":
            arduino.write(b'A')
        else:
            arduino.write(b'N')  # Neutral or others

        # Log emotion
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_data.loc[len(log_data)] = [timestamp, emotion]

        # Display text
        cv2.putText(frame, f"Emotion: {emotion}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    except Exception as e:
        print("Error:", e)
        arduino.write(b'N')

    cv2.imshow("Emotion Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

arduino.write(b'N')
arduino.close()
cap.release()
cv2.destroyAllWindows()
log_data.to_csv("emotion_log.csv", index=False)
print("✅ Emotion data saved to emotion_log.csv")
