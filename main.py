import cv2
import datetime
import time
from ultralytics import YOLO
import os

save_dir = 'media'
os.makedirs(save_dir, exist_ok=True)






model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture(1)

if not cap:
    print('Camera not found')
    exit()

classes = ['airplane', 'car', 'cat', 'dog']


counter = 0

while True:
    fps_start = time.time()

    ret, frame =cap.read()
    if not ret:
        print('Frame not found')
        break

    frame = cv2.resize(frame, (800, 600))

    result = model(frame, conf=0.3)

    boxes =result[0].boxes
    # cat_count = 0

    for n in boxes:
        cls = int(n.cls[0])
        label =model.names[cls]
        conf = round(float(n.conf[0]), 2)

        if label == 'cat':
            # cat_count += 1

            x, y, w, h = map(int, n.xyxy[0])
            cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 2)
            cv2.putText(frame, f'{label}, {conf:.2f}', (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)


    fps_end = time.time()
    fps = 1 / (fps_end - fps_start)
    cv2.putText(frame, f'FPS: {round(fps)}', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    cv2.putText(frame, f'Time: {datetime.datetime.now()}', (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(frame, 'AI-8-Baiel', (300, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        date_type = datetime.datetime.now().strftime('%d%m%Y_%H%M%S')
        image_name = f'{save_dir}/photo_{date_type}.jpg'
        cv2.imwrite(image_name, frame)
        counter += 1
        print(f'Number image {counter}')

        cv2.putText(frame, 'Saved', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)
        cv2.imshow('S for take a photo', frame)
        cv2.waitKey(300)

    elif key  == ord('v'):
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if frame_fps == 0:
            frame_fps = 30.0

        save_dir_video = 'video'
        os.makedirs(save_dir_video, exist_ok=True)

        video_data = datetime.datetime.now().strftime('%d%m%Y_%H%M%S')
        video_name = f'{save_dir_video}/test_video_{video_data}.mp4'

        type_video = cv2.VideoWriter_fourcc(*'mp4v')
        video = cv2.VideoWriter(video_name, type_video, frame_fps, (frame_width, frame_height))
        video.write(frame)


    else:
        cv2.imshow('Video', frame)


cap.release()
# out.release()
cv2.destroyAllWindows()