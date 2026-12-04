"""
Camera diagnostic - shows a live preview for each camera index.
Press SPACE to move to the next camera, Q to quit.
Note which index shows the SVPro / HD USB Camera feed.
"""
import cv2

INDICES = [0, 1, 2]   # indices found by earlier scan

for idx in INDICES:
    cap = cv2.VideoCapture(idx, cv2.CAP_MSMF)
    if not cap.isOpened():
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"[{idx}] could not open")
        continue

    # Try 1080p first, fall back to whatever the camera gives
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 100)

    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"\n[{idx}] {w}x{h} @ {fps:.0f}fps  - press SPACE=next  Q=quit")

    window = f"Camera [{idx}]  SPACE=next  Q=quit"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 800, 600)

    while True:
        ok, frame = cap.read()
        if not ok:
            print(f"  read failed")
            break
        label = f"INDEX {idx}  |  {w}x{h} @ {fps:.0f}fps  |  SPACE=next  Q=quit"
        cv2.putText(frame, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0),   4, cv2.LINE_AA)
        cv2.putText(frame, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2, cv2.LINE_AA)
        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            break
        if key in (ord('q'), ord('Q'), 27):
            cap.release()
            cv2.destroyAllWindows()
            raise SystemExit

    cap.release()
    cv2.destroyAllWindows()

print("\nDone. Tell me which index was the SVPro / HD USB Camera.")

