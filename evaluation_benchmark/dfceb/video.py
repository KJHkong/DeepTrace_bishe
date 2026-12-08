"""Optional OpenCV frame-index decoder; current public release uses stored crops.
https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html
"""
from .protocol import select_indices

def decode_selected(path,maximum=32):
 import cv2
 cap=cv2.VideoCapture(str(path))
 if not cap.isOpened():raise ValueError('Video cannot be opened')
 try:
  total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=float(cap.get(cv2.CAP_PROP_FPS));indices=select_indices(total,maximum);frames=[]
  if not indices:raise ValueError('Video reports no frames; explicit sequential fallback not implemented')
  for i in indices:
   if not cap.set(cv2.CAP_PROP_POS_FRAMES,i):raise ValueError('Backend cannot seek requested frame')
   ok,bgr=cap.read()
   if not ok:raise ValueError('Selected video frame decode failure')
   frames.append(dict(frame_index=i,rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
  return frames,dict(video_opened=True,reported_frame_count=total,reported_fps=fps,selected_indices=indices,backend=cap.getBackendName(),sampling='numeric frame-index spread; not uniform timestamp/VFR reconstruction',face_crop_executed=False)
 finally:cap.release()
