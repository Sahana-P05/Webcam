import cv2
import numpy as np

# -------------------------------
# CONFIGURATION
# -------------------------------

# Define ROI (Region of Interest)
ROI_TOP_LEFT = (200, 150)
ROI_BOTTOM_RIGHT = (450, 400)

# HSV range for RED color (you can change for blue/green)
LOWER_RED_1 = np.array([0, 120, 70])
UPPER_RED_1 = np.array([10, 255, 255])

LOWER_RED_2 = np.array([170, 120, 70])
UPPER_RED_2 = np.array([180, 255, 255])

# -------------------------------
# INITIALIZATION
# -------------------------------

cap = cv2.VideoCapture(0)

object_inside = False   # Tracks if object is inside ROI
count = 0               # Total valid triggers

# -------------------------------
# MAIN LOOP
# -------------------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Create mask for RED
    mask1 = cv2.inRange(hsv, LOWER_RED_1, UPPER_RED_1)
    mask2 = cv2.inRange(hsv, LOWER_RED_2, UPPER_RED_2)
    mask = mask1 + mask2

    # Remove noise
    mask = cv2.GaussianBlur(mask, (5, 5), 0)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detected_in_roi = False

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area > 500:  # filter noise
            x, y, w, h = cv2.boundingRect(cnt)

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            # Compute center
            cx = x + w // 2
            cy = y + h // 2

            # Check if center is inside ROI
            if (ROI_TOP_LEFT[0] < cx < ROI_BOTTOM_RIGHT[0] and
                ROI_TOP_LEFT[1] < cy < ROI_BOTTOM_RIGHT[1]):
                detected_in_roi = True

    # -------------------------------
    # TRIGGER LOGIC
    # -------------------------------
    # A valid event:
    # 1. Object enters ROI → object_inside = True
    # 2. Object exits ROI → count++

    if detected_in_roi and not object_inside:
        object_inside = True

    elif not detected_in_roi and object_inside:
        count += 1
        object_inside = False

    # -------------------------------
    # DRAW UI
    # -------------------------------

    # Draw ROI rectangle
    cv2.rectangle(frame, ROI_TOP_LEFT, ROI_BOTTOM_RIGHT, (255, 0, 0), 2)

    # Display count
    cv2.putText(frame, f"Objects Counted: {count}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 255), 2)

    # Show frame
    cv2.imshow("Color Trigger Counter", frame)

    # Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------------
# CLEANUP
# -------------------------------

cap.release()
cv2.destroyAllWindows()