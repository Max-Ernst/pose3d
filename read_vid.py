import cv2
from mmpose.apis import MMPoseInferencer
from tqdm import tqdm

# -------- CONFIG --------
INPUT_VIDEO  = 'pitcher_fast.mp4'                     # downloaded from Pexels
OUTPUT_VIDEO = 'pitcher_pose_annotated.mp4'
MODEL_NAME   = 'rtmpose-m_8xb256-420e_coco-256x192'  # body-only, 17 keypoints
# ------------------------

def main():
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {INPUT_VIDEO}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    infer = MMPoseInferencer(pose2d=MODEL_NAME, device='cuda:0')
    batch, frames = [], []

    batch_size = 8
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        batch.append(frame)
        frames.append(frame)
        if len(batch) == batch_size:
            for res in infer(batch, show=False, return_vis=True):
                out.write(res['visualization'][0][:,:,::-1])
            batch.clear()
        frame_idx += 1

    if batch:
        for res in infer(batch, show=False, return_vis=True):
            out.write(res['visualization'][0][:,:,::-1])

    cap.release()
    out.release()
    print(f"✅ Saved {OUTPUT_VIDEO}")

if __name__ == "__main__":
    main()
