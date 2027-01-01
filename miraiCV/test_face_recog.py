from picamera2 import Picamera2
import cv2

picam2 = Picamera2(1)
picam2.configure(picam2.create_preview_configuration(
    main={"format": "BGR888", "size": (1640, 1232)}
))
picam2.start()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

while True:
    frame = picam2.capture_array()
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.05, 3, minSize=(20, 20))
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    display = cv2.resize(frame, (820, 616))  # just for display
    cv2.imshow("Cam2 Capability Test", display)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break