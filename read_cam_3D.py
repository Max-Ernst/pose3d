import cv2
import time
import numpy as np
from collections import deque
import torch
from mmpose.apis import MMPoseInferencer
from VideoPose3D.common.model import TemporalModel

# ---------------- CONFIG ----------------
VIDEO_SRC = 0  # 0 = default webcam
MODEL_NAME = 'rtmpose-m_8xb256-420e_coco-256x192'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
INFERENCE_SIZE = (256, 192)
WINDOW_NAME = 'RTMPose 2D Pose'
SKIP_FRAMES = 1
BUFFER_SIZE = 81  # VideoPose3D temporal window
CONF_THRESH = 0.2  # Lowered threshold
# ---------------------------------------

# ---------- Initialize models ----------
print("Loading RTMPose...")
infer = MMPoseInferencer(pose2d=MODEL_NAME, device=DEVICE)
print("RTMPose loaded!")

print("Loading VideoPose3D...")
n_joints = 17
filter_widths = [3, 3, 3, 3, 3]
model_3d = TemporalModel(n_joints, 2, n_joints,
                         filter_widths=filter_widths, causal=False)
chk = torch.load("VideoPose3D/checkpoint/pretrained_h36m_cpn.bin", map_location=DEVICE)
model_3d.load_state_dict(chk["model_pos"], strict=False)
model_3d.to(DEVICE).eval()
print("VideoPose3D loaded!")
# ---------------------------------------

# Buffer for 2D keypoints (shape (17,2) per frame)
pose_buffer = deque(maxlen=BUFFER_SIZE)

# COCO skeleton connections
SKELETON_2D = [
    [15,13],[13,11],[16,14],[14,12],[11,12],
    [5,11],[6,12],[5,6],[5,7],[6,8],[7,9],
    [8,10],[1,2],[0,1],[0,2],[1,3],[2,4],[3,5],[4,6]
]

def extract_keypoints(result):
    """Extract first person's 2D keypoints from MMPose result."""
    try:
        # MMPose returns results in 'predictions' key
        if isinstance(result, dict) and 'predictions' in result:
            preds = result['predictions']
            if len(preds) > 0 and len(preds[0]) > 0:
                pred = preds[0][0]  # First person
                
                # Extract keypoints and scores separately
                if 'keypoints' in pred and 'keypoint_scores' in pred:
                    kpts = np.array(pred['keypoints'])  # (17, 2) - x, y
                    scores = np.array(pred['keypoint_scores'])  # (17,) - confidence
                    
                    # Combine into (17, 3) format
                    if kpts.shape[0] == scores.shape[0]:
                        kpts_with_scores = np.concatenate([kpts, scores.reshape(-1, 1)], axis=1)
                        return kpts_with_scores
                
                # Fallback: if keypoints already include scores
                elif 'keypoints' in pred:
                    kpts = np.array(pred['keypoints'])
                    if kpts.shape[1] == 3:  # Already has scores
                        return kpts
                    elif kpts.shape[1] == 2:  # No scores, add dummy ones
                        scores = np.ones((kpts.shape[0], 1))
                        return np.concatenate([kpts, scores], axis=1)
        
        return None
    except Exception as e:
        print(f"Error extracting keypoints: {e}")
        import traceback
        traceback.print_exc()
        return None

def draw_2d_skeleton(frame, keypoints, conf_thresh=0.2):
    """Draw 2D skeleton on frame."""
    if keypoints is None or len(keypoints) == 0:
        return frame
    
    img = frame.copy()
    h, w = img.shape[:2]
    
    # Draw skeleton connections
    for i, j in SKELETON_2D:
        if i < len(keypoints) and j < len(keypoints):
            if keypoints[i][2] > conf_thresh and keypoints[j][2] > conf_thresh:
                pt1 = (int(keypoints[i][0]), int(keypoints[i][1]))
                pt2 = (int(keypoints[j][0]), int(keypoints[j][1]))
                cv2.line(img, pt1, pt2, (0, 255, 0), 2)
    
    # Draw keypoints
    for idx, kpt in enumerate(keypoints):
        if kpt[2] > conf_thresh:
            x, y = int(kpt[0]), int(kpt[1])
            cv2.circle(img, (x, y), 4, (0, 0, 255), -1)
            cv2.putText(img, str(idx), (x+5, y-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    
    return img

def normalize_2d_seq(seq):
    """Center around pelvis and scale roughly to unit size."""
    seq = np.array(seq)  # (T,17,2)
    center = seq[:, [11], :]  # use left hip as root
    seq = seq - center
    # scale by average distance between shoulders
    scale = np.linalg.norm(seq[:, 5, :] - seq[:, 6, :], axis=1).mean()
    seq /= max(scale, 1e-6)
    return seq

def draw_3d_pose_opencv(pose_3d, img_shape=(480, 640, 3)):
    """Draw 3D skeleton projected onto 2D canvas using OpenCV."""
    canvas = np.zeros(img_shape, dtype=np.uint8)
    
    SKELETON = [
        [15,13],[13,11],[16,14],[14,12],[11,12],
        [5,11],[6,12],[5,6],[5,7],[6,8],[7,9],
        [8,10],[1,2],[0,1],[0,2],[1,3],[2,4],[3,5],[4,6]
    ]
    
    # Project 3D to 2D (simple orthographic projection)
    scale = 150
    offset = np.array([img_shape[1]//2, img_shape[0]//2])
    
    # Use X and Y for 2D projection, Z for depth (color intensity)
    pts_2d = (pose_3d[:, :2] * scale + offset).astype(np.int32)
    depths = pose_3d[:, 2]
    
    # Normalize depths for color mapping
    if depths.max() - depths.min() > 1e-6:
        depth_norm = (depths - depths.min()) / (depths.max() - depths.min())
    else:
        depth_norm = np.zeros_like(depths)
    
    # Draw skeleton
    for (i, j) in SKELETON:
        if 0 <= i < len(pts_2d) and 0 <= j < len(pts_2d):
            pt1 = tuple(pts_2d[i])
            pt2 = tuple(pts_2d[j])
            depth_color = int(255 * (1 - depth_norm[i]))
            color = (depth_color, 100, 255 - depth_color)
            cv2.line(canvas, pt1, pt2, color, 3)
    
    # Draw joints
    for idx, pt in enumerate(pts_2d):
        if 0 <= pt[0] < img_shape[1] and 0 <= pt[1] < img_shape[0]:
            depth_color = int(255 * (1 - depth_norm[idx]))
            color = (depth_color, 150, 255 - depth_color)
            cv2.circle(canvas, tuple(pt), 5, color, -1)
            cv2.putText(canvas, str(idx), (pt[0]+7, pt[1]-7),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    cv2.putText(canvas, "3D Pose (Blue=Far, Red=Near)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return canvas

# OpenCV setup
cap = cv2.VideoCapture(VIDEO_SRC)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.namedWindow("3D Pose View", cv2.WINDOW_NORMAL)

t_prev = time.time()
frame_count = 0
debug_mode = True
current_keypoints = None

print("\n✅ Starting 2D→3D pose lifting")
print("   Press 'q' to quit")
print("   Press 'd' to toggle debug info\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame")
        break
    
    frame_count += 1
    
    # Skip frames if needed
    if frame_count % (SKIP_FRAMES + 1) != 0:
        continue

    # Run 2D inference
    try:
        # MMPoseInferencer returns a generator
        result_gen = infer(frame, show=False, return_vis=False)
        result = next(result_gen)
        
        if debug_mode and frame_count % 30 == 0:
            print(f"Result type: {type(result)}")
            if isinstance(result, dict) and 'predictions' in result:
                preds = result['predictions']
                if len(preds) > 0 and len(preds[0]) > 0:
                    pred = preds[0][0]
                    print(f"Prediction keys: {pred.keys()}")
                    if 'keypoints' in pred:
                        print(f"Keypoints shape: {np.array(pred['keypoints']).shape}")
                    if 'keypoint_scores' in pred:
                        print(f"Scores shape: {np.array(pred['keypoint_scores']).shape}")
        
        kpts = extract_keypoints(result)
        
        if kpts is not None and len(kpts) == 17:
            current_keypoints = kpts
            # Count valid keypoints
            valid_count = np.sum(kpts[:, 2] > CONF_THRESH)
            
            if valid_count > 10:  # Need at least 10 good keypoints
                pose_buffer.append(kpts[:, :2])  # store only (x,y)
                if debug_mode and len(pose_buffer) % 10 == 0:
                    print(f"Buffer filling: {len(pose_buffer)}/{BUFFER_SIZE} (valid kpts: {valid_count})")
        else:
            if debug_mode and frame_count % 30 == 0:
                print(f"No valid keypoints detected. kpts: {kpts.shape if kpts is not None else None}")
                
    except Exception as e:
        print(f"Inference error: {e}")
        import traceback
        traceback.print_exc()
        continue

    # Draw 2D skeleton on frame
    disp = draw_2d_skeleton(frame, current_keypoints, CONF_THRESH)
    
    # Add FPS and buffer info
    fps = 1.0 / (time.time() - t_prev + 1e-6)
    t_prev = time.time()
    
    cv2.putText(disp, f"FPS: {fps:.1f} | Buffer: {len(pose_buffer)}/{BUFFER_SIZE}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    if current_keypoints is not None:
        valid_count = np.sum(current_keypoints[:, 2] > CONF_THRESH)
        cv2.putText(disp, f"Valid keypoints: {valid_count}/17", 
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    cv2.imshow(WINDOW_NAME, disp)

    # When buffer is full -> lift to 3D
    if len(pose_buffer) == BUFFER_SIZE:
        try:
            seq = np.stack(pose_buffer, axis=0)  # (81,17,2)
            seq_norm = normalize_2d_seq(seq)
            
            # VideoPose3D expects input shape: (batch, joints, coords, frames)
            # Reshape from (81, 17, 2) to (1, 17, 2, 81)
            seq_reshaped = seq_norm.transpose(1, 2, 0)  # (17, 2, 81)
            seq_tensor = torch.from_numpy(seq_reshaped[None]).float().to(DEVICE)  # (1, 17, 2, 81)
            
            if debug_mode and frame_count % 100 == 0:
                print(f"Input tensor shape: {seq_tensor.shape}")
            
            with torch.no_grad():
                out_3d = model_3d(seq_tensor)  # Output: (1, 17, 3, 81)
                out_3d = out_3d.cpu().numpy()[0]  # (17, 3, 81)
                out_3d = out_3d.transpose(2, 0, 1)  # (81, 17, 3)
            
            center_pose = out_3d[BUFFER_SIZE//2]  # Get center frame
            
            # Draw 3D pose
            pose_img = draw_3d_pose_opencv(center_pose)
            cv2.imshow("3D Pose View", pose_img)
            
            if debug_mode and frame_count % 100 == 0:
                print(f"3D pose computed. Range: X[{center_pose[:,0].min():.2f},{center_pose[:,0].max():.2f}] "
                      f"Y[{center_pose[:,1].min():.2f},{center_pose[:,1].max():.2f}] "
                      f"Z[{center_pose[:,2].min():.2f},{center_pose[:,2].max():.2f}]")
            
        except Exception as e:
            if debug_mode:
                print(f"3D lifting error: {e}")
                import traceback
                traceback.print_exc()

    # Check for quit
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('d'):
        debug_mode = not debug_mode
        print(f"Debug mode: {'ON' if debug_mode else 'OFF'}")

cap.release()
cv2.destroyAllWindows()
print("\n❌ Stopped.")