import numpy as np

# --- COCO Body indices (17) ---
NOSE=0
LEYE, REYE = 1, 2
LEAR, REAR = 3, 4
LSHO, RSHO = 5, 6
LELB, RELB = 7, 8
LWR,  RWR  = 9, 10
LHIP, RHIP = 11, 12
LKNE, RKNE = 13, 14
LANK, RANK = 15, 16

# --- COCO Feet indices (6) (WholeBody spec) ---
# order in annotation: L_bigtoe, L_smalltoe, L_heel, R_bigtoe, R_smalltoe, R_heel
L_BIGTOE, L_SMTOE, L_HEEL, R_BIGTOE, R_SMTOE, R_HEEL = 17, 18, 19, 20, 21, 22

def make_point(a, b, w_a=0.5, w_b=0.5):
    return w_a * a + w_b * b

def coco_wholebody_133_to_h36m32(kpts133: np.ndarray) -> np.ndarray:
    """
    kpts133: (133, 2) or (133, 3) [x, y, (score)] in COCO-WholeBody order.
    Returns (32, 2) H36M-style layout (approximation via synthesis & pruning).
    """
    if kpts133.shape[1] >= 2:
        xy = kpts133[:, :2]
    else:
        raise ValueError("Expected (N,2) or (N,3) keypoints.")

    # Convenience refs
    nose = xy[NOSE]
    lsho, rsho = xy[LSHO], xy[RSHO]
    lelb, relb = xy[LELB], xy[RELB]
    lwr,  rwr  = xy[LWR],  xy[RWR]
    lhip, rhip = xy[LHIP], xy[RHIP]
    lkne, rkne = xy[LKNE], xy[RKNE]
    lank, rank = xy[LANK], xy[RANK]
    lheel, rheel = xy[L_HEEL], xy[R_HEEL]
    ltoe, rtoe   = xy[L_BIGTOE], xy[R_BIGTOE]  # big toe as foot tip

    # --- Synthesize H36M-like spine chain ---
    # pelvis ≈ midpoint of hips; thorax ≈ midpoint of shoulders; neck between thorax and nose; headtop extrapolated above nose
    pelvis = make_point(lhip, rhip)
    thorax = make_point(lsho, rsho)
    spine  = make_point(pelvis, thorax)            # mid-spine
    neck   = make_point(thorax, nose, 0.6, 0.4)    # slightly closer to thorax
    headtop = nose + (nose - neck) * 0.5           # simple extension above nose

    # --- Feet: use ankle, heel, toe (gives better grounding) ---
    lfoot = make_point(lank, lheel, 0.4, 0.6)
    rfoot = make_point(rank, rheel, 0.4, 0.6)

    # --- Build a 32-joint array in a stable order ---
    # This order mirrors typical H36M-style 32-joint checkpoints used in VideoPose3D (approximate):
    #  0 pelvis, 1 rhip, 2 rknee, 3 rankle, 4 lhip, 5 lknee, 6 lankle,
    #  7 spine, 8 thorax, 9 neck, 10 headtop,
    #  11 rshoulder, 12 relbow, 13 rwrist, 14 lshoulder, 15 lelbow, 16 lwrist,
    #  17 rheel, 18 rtoe, 19 rfoot, 20 lheel, 21 ltoe, 22 lfoot,
    #  23–31 extra helpers (we’ll duplicate/interpolate to reach 32)
    h36m32 = np.zeros((32, 2), dtype=np.float32)

    h36m32[0]  = pelvis
    h36m32[1]  = rhip
    h36m32[2]  = rkne
    h36m32[3]  = rank
    h36m32[4]  = lhip
    h36m32[5]  = lkne
    h36m32[6]  = lank
    h36m32[7]  = spine
    h36m32[8]  = thorax
    h36m32[9]  = neck
    h36m32[10] = headtop
    h36m32[11] = rsho
    h36m32[12] = relb
    h36m32[13] = rwr
    h36m32[14] = lsho
    h36m32[15] = lelb
    h36m32[16] = lwr

    # feet block (R then L): heel, toe, blended foot point
    h36m32[17] = rheel
    h36m32[18] = rtoe
    h36m32[19] = rfoot
    h36m32[20] = lheel
    h36m32[21] = ltoe
    h36m32[22] = lfoot

    # Fill remaining (23–31) with reasonable midpoints along limbs/spine to reach 32
    # These “helper” points improve temporal filters’ stability with 32-ch models.
    h36m32[23] = make_point(pelvis, rhip)  # right pelvis-hip helper
    h36m32[24] = make_point(pelvis, lhip)  # left pelvis-hip helper
    h36m32[25] = make_point(thorax, neck)  # upper spine helper
    h36m32[26] = make_point(rhip, rkne)    # right thigh mid
    h36m32[27] = make_point(lhip, lkne)    # left  thigh mid
    h36m32[28] = make_point(rkne, rank)    # right shank mid
    h36m32[29] = make_point(lkne, lank)    # left  shank mid
    h36m32[30] = make_point(rsho, relb)    # right upper arm mid
    h36m32[31] = make_point(lsho, lelb)    # left  upper arm mid

    return h36m32