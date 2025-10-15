# windows_cam_stream.py
import cv2
import flask
from flask import Response

app = flask.Flask(__name__)
cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

@app.route('/video')
def video():
    def gen():
        while True:
            # Clear buffer by grabbing multiple frames
            for _ in range(3):
                cam.grab()
            ret, frame = cam.retrieve()
            if not ret:
                break
            
            # Resize early to reduce transmission size
            frame = cv2.resize(frame, (640, 480))
            
            # Lower JPEG quality for faster encoding
            _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
            yield (b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    return Response(gen(),
                    mimetype='multipart/x-mixed-replace; boundary=frame',
                    headers={
                        'Cache-Control': 'no-store, no-cache, must-revalidate, pre-check=0, post-check=0, max-age=0',
                        'Pragma': 'no-cache',
                        'Expires': '-1'
                    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=False)