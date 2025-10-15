import cv2
import time
import numpy as np
from mmpose.apis import MMPoseInferencer

# ---------------- CONFIG ----------------
VIDEO_SRC = 0  # 0 for default webcam
MODEL_NAME = 'rtmpose-m_8xb256-420e_coco-256x192'  # tiny model for speed
# MODEL_NAME = 'wholebody'
DEVICE = 'cuda'  # or 'cpu'
INFERENCE_SIZE = (256, 192)  # Model input size
SKIP_FRAMES = 1  # Process every Nth frame (1 = all frames)
WINDOW_NAME = 'RTMPose Live'
# ---------------------------------------

# Initialize pose inferencer
print("Loading model...")
infer = MMPoseInferencer(pose2d=MODEL_NAME, device=DEVICE)
print("Model loaded!")

# Verify GPU
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# COCO skeleton connections for drawing
SKELETON = [
    [15, 13], [13, 11], [16, 14], [14, 12], [11, 12],
    [5, 11], [6, 12], [5, 6], [5, 7], [6, 8], [7, 9],
    [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]
]

def draw_pose_fast(img, keypoints, conf_threshold=0.3):
    """Fast custom pose visualization."""
    h, w = img.shape[:2]
    vis_img = img.copy()
    
    # Convert keypoints to numpy array if needed
    if not isinstance(keypoints, np.ndarray):
        keypoints = np.array(keypoints)
    
    # Handle different keypoint shapes
    if len(keypoints.shape) == 1:
        keypoints = keypoints.reshape(-1, 3)
    
    # Draw skeleton connections
    for connection in SKELETON:
        pt1_idx, pt2_idx = connection
        if pt1_idx < len(keypoints) and pt2_idx < len(keypoints):
            pt1 = keypoints[pt1_idx]
            pt2 = keypoints[pt2_idx]
            
            # Check if we have confidence scores (3rd value)
            if len(pt1) >= 3 and len(pt2) >= 3:
                if pt1[2] > conf_threshold and pt2[2] > conf_threshold:
                    # Scale keypoints from inference size to display size
                    x1, y1 = int(pt1[0] * w / INFERENCE_SIZE[0]), int(pt1[1] * h / INFERENCE_SIZE[1])
                    x2, y2 = int(pt2[0] * w / INFERENCE_SIZE[0]), int(pt2[1] * h / INFERENCE_SIZE[1])
                    cv2.line(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # Draw keypoints
    for kpt in keypoints:
        if len(kpt) >= 3 and kpt[2] > conf_threshold:
            x, y = int(kpt[0] * w / INFERENCE_SIZE[0]), int(kpt[1] * h / INFERENCE_SIZE[1])
            cv2.circle(vis_img, (x, y), 4, (0, 0, 255), -1)
    
    return vis_img

# Open webcam
cap = cv2.VideoCapture(VIDEO_SRC)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError(f"Cannot open webcam {VIDEO_SRC}")

print(f"\n✅ Starting pose detection. Press 'q' to quit.\n")

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

frame_counter = 0
t_prev = time.time()
inference_times = []

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_counter += 1
    
    # Skip frames if configured
    if frame_counter % SKIP_FRAMES != 0:
        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue
    
    # Resize for inference
    inference_frame = cv2.resize(frame, INFERENCE_SIZE)
    
    # Run inference with timing
    t_inf_start = time.time()
    res = next(infer(inference_frame, show=False, return_vis=True,  # Changed to True
                    no_save=True, batch_size=1, kpt_thr=0.3))
    t_inf_end = time.time()
    
    inference_time = (t_inf_end - t_inf_start) * 1000
    inference_times.append(inference_time)
    
    # Print stats periodically
    if len(inference_times) >= 30:
        avg_inf_time = sum(inference_times) / len(inference_times)
        print(f"Avg inference: {avg_inf_time:.1f}ms ({1000/avg_inf_time:.1f} FPS)")
        if torch.cuda.is_available():
            print(f"GPU Memory: {torch.cuda.memory_allocated(0)/1e9:.2f}GB")
        inference_times = []
    
    # Get visualization from MMPose
    vis_result = res.get('visualization', [None])[0]
    
    if vis_result is not None:
        # MMPose returns RGB, convert to BGR for OpenCV
        if vis_result.dtype != np.uint8:
            vis_result = np.clip(vis_result * 255, 0, 255).astype('uint8')
        vis = cv2.cvtColor(vis_result, cv2.COLOR_RGB2BGR)
        
        # Resize back to original frame size if needed
        if vis.shape[:2] != frame.shape[:2]:
            vis = cv2.resize(vis, (frame.shape[1], frame.shape[0]))
    else:
        vis = frame
    
    # Calculate and display FPS
    fps = 1.0 / (time.time() - t_prev)
    t_prev = time.time()
    
    vis = cv2.flip(vis, 1)  # Mirror image
    cv2.putText(vis, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Show frame
    cv2.imshow(WINDOW_NAME, vis)
    
    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\n❌ Stopped.")