import cv2
import numpy as np
from PIL import Image
import os
import sys

# ==========================
# CONFIG
# ==========================

WHITE_THRESHOLD = 245      # ngưỡng nền trắng
MIN_AREA = 3000            # bỏ vật thể quá nhỏ
PADDING = 0               # padding quanh icon
REMOVE_TEXT = True         # bỏ phần chữ dưới icon

# ==========================

if len(sys.argv) < 2:
    print("Usage:")
    print("python split_icons.py image.jpg")
    exit()

image_path = sys.argv[1]

if not os.path.exists(image_path):
    print("Image not found.")
    exit()

os.makedirs("output", exist_ok=True)

img = cv2.imread(image_path)

h, w = img.shape[:2]

# ----------------------------
# Mask nền trắng
# ----------------------------

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

mask = gray < WHITE_THRESHOLD
mask = mask.astype(np.uint8) * 255

kernel = np.ones((3,3),np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.dilate(mask,kernel,iterations=1)

# ----------------------------
# Connected Components
# ----------------------------

num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask,8)

count = 0

pil = Image.open(image_path).convert("RGBA")
rgba = np.array(pil)

for i in range(1,num_labels):

    x,y,wc,hc,area = stats[i]

    if area < MIN_AREA:
        continue

    # bỏ hàng icon nhỏ phía dưới (preview)
    if y > h*0.72:
        continue

    # bỏ title phía trên
    if y < 70:
        continue

    crop = rgba[y:y+hc, x:x+wc].copy()

    # ----------------------------
    # bỏ nền trắng thành trong suốt
    # ----------------------------

    rgb = crop[:,:,:3]

    alpha = np.where(
        (rgb[:,:,0]>WHITE_THRESHOLD) &
        (rgb[:,:,1]>WHITE_THRESHOLD) &
        (rgb[:,:,2]>WHITE_THRESHOLD),
        0,
        255
    ).astype(np.uint8)

    crop[:,:,3]=alpha

    # ----------------------------
    # bỏ phần chữ
    # ----------------------------

    if REMOVE_TEXT:

        alpha_rows = alpha.sum(axis=1)

        rows = np.where(alpha_rows>0)[0]

        if len(rows)>0:

            last = rows[-1]

            # tìm khoảng trắng lớn cuối icon
            for r in range(last, int(hc*0.5), -1):

                if alpha_rows[r]==0:

                    crop = crop[:r]

                    break

    # ----------------------------
    # crop alpha thật sát
    # ----------------------------

    a = crop[:,:,3]

    ys,xs = np.where(a>0)

    if len(xs)==0:
        continue

    x1,x2 = xs.min(),xs.max()
    y1,y2 = ys.min(),ys.max()

    crop = crop[y1:y2+1,x1:x2+1]

    # ----------------------------
    # padding
    # ----------------------------

    ph,pw = crop.shape[:2]

    canvas = np.zeros((ph+PADDING*2,pw+PADDING*2,4),dtype=np.uint8)

    canvas[PADDING:PADDING+ph,
           PADDING:PADDING+pw]=crop

    out = Image.fromarray(canvas)

    count+=1

    out.save(f"output/{count:03}.png")

print()
print("-------------------------")
print(f"Done! {count} icons saved.")
print("Output folder: output")