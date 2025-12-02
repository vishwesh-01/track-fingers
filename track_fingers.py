import cv2
import numpy as np
import time
import math
from collections import deque


class HandTracker:
    def __init__(self):
        # skin detection range in YCrCb colorspace
        self.skin_lower = np.array([0, 133, 77], dtype=np.uint8)
        self.skin_upper = np.array([255, 173, 127], dtype=np.uint8)

        # morphological kernel for cleanup
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        # position smoothing
        self.tip_history = deque(maxlen=4)
        self.palm_history = deque(maxlen=4)

        # danger zone config
        self.target_pos = None
        self.danger_zone = 80
        self.warning_zone = 150

        self.status = "SAFE"
        self.fps = 0
        self.last_time = time.time()

    def get_skin_mask(self, frame):
        blurred = cv2.bilateralFilter(frame, 9, 75, 75)
        ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, self.skin_lower, self.skin_upper)

        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)

        return mask

    def check_if_hand(self, contour, frame_height):
        area = cv2.contourArea(contour)
        if area < 5000:
            return False, 0

        x, y, w, h = cv2.boundingRect(contour)

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0

        # count finger gaps
        defect_count = 0
        try:
            hull_idx = cv2.convexHull(contour, returnPoints=False)
            if len(hull_idx) > 3:
                defects = cv2.convexityDefects(contour, hull_idx)
                if defects is not None:
                    for i in range(defects.shape[0]):
                        depth = defects[i, 0, 3]
                        if depth > 10000:
                            defect_count += 1
        except:
            pass

        score = 0

        if defect_count >= 2:
            score += 40
        elif defect_count >= 1:
            score += 20

        if 0.5 <= solidity <= 0.85:
            score += 30

        # hands usually below face in frame
        center_y = y + h // 2
        if center_y > frame_height * 0.4:
            score += 25

        return score >= 45, score

    def find_fingertips(self, contour, palm_center):
        tips = []

        if palm_center is None:
            return tips

        palm_x, palm_y = palm_center

        try:
            hull_idx = cv2.convexHull(contour, returnPoints=False)
            if len(hull_idx) < 4:
                return tips

            defects = cv2.convexityDefects(contour, hull_idx)
            if defects is None:
                return tips

            for i in range(defects.shape[0]):
                s, e, f, d = defects[i, 0]
                start = tuple(contour[s][0])
                end = tuple(contour[e][0])
                far = tuple(contour[f][0])

                vec1 = np.array(start) - np.array(far)
                vec2 = np.array(end) - np.array(far)

                dot = np.dot(vec1, vec2)
                mag1 = np.linalg.norm(vec1)
                mag2 = np.linalg.norm(vec2)

                if mag1 * mag2 == 0:
                    continue

                cos_angle = dot / (mag1 * mag2)
                angle = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))

                if angle < 90 and d > 8000:
                    if start[1] < palm_y + 80:
                        tips.append(start)
                    if end[1] < palm_y + 80:
                        tips.append(end)

            tips = self.remove_duplicates(tips, 35)
            tips.sort(key=lambda p: p[1])
            tips = tips[:5]

        except Exception:
            pass

        return tips

    def remove_duplicates(self, points, min_dist):
        if len(points) <= 1:
            return points

        result = []
        for pt in points:
            too_close = False
            for existing in result:
                dist = math.hypot(pt[0] - existing[0], pt[1] - existing[1])
                if dist < min_dist:
                    too_close = True
                    break
            if not too_close:
                result.append(pt)

        return result

    def smooth_point(self, point, history):
        if point is None:
            return None

        history.append(point)
        avg_x = int(sum(p[0] for p in history) / len(history))
        avg_y = int(sum(p[1] for p in history) / len(history))
        return (avg_x, avg_y)

    def detect_hand(self, mask, frame):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None, [], None

        best = None
        best_score = 0
        frame_h = frame.shape[0]

        for cnt in contours:
            is_hand, score = self.check_if_hand(cnt, frame_h)
            if is_hand and score > best_score:
                best_score = score
                best = cnt

        if best is None:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > 8000:
                _, y, _, h = cv2.boundingRect(largest)
                if y + h / 2 > frame_h * 0.35:
                    best = largest

        if best is None:
            return None, [], None

        M = cv2.moments(best)
        if M["m00"] == 0:
            return None, [], None

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        palm = (cx, cy)

        tips = self.find_fingertips(best, palm)

        if not tips:
            top_pt = tuple(best[best[:, :, 1].argmin()][0])
            tips = [top_pt]

        return palm, tips, best

    def calc_distance(self, tips, palm):
        if self.target_pos is None:
            return float('inf'), None

        min_dist = float('inf')
        closest = None

        points = tips if tips else ([palm] if palm else [])

        for pt in points:
            d = math.hypot(pt[0] - self.target_pos[0], pt[1] - self.target_pos[1])
            if d < min_dist:
                min_dist = d
                closest = pt

        return min_dist, closest

    def update_status(self, dist):
        if dist <= self.danger_zone:
            self.status = "DANGER"
        elif dist <= self.warning_zone:
            self.status = "WARNING"
        else:
            self.status = "SAFE"

    def draw_ui(self, frame, palm, tips, contour, closest, dist):
        h, w = frame.shape[:2]

        colors = {
            "SAFE": (0, 255, 0),
            "WARNING": (0, 165, 255),
            "DANGER": (0, 0, 255)
        }
        col = colors[self.status]

        # target zones
        if self.target_pos:
            cv2.circle(frame, self.target_pos, self.danger_zone, (0, 0, 255), 2)
            cv2.circle(frame, self.target_pos, self.warning_zone, (0, 165, 255), 2)
            cv2.circle(frame, self.target_pos, 12, (255, 255, 255), -1)

        # hand outline
        if contour is not None:
            cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)

        # palm
        if palm:
            cv2.circle(frame, palm, 8, (255, 0, 0), -1)

        # fingertips
        for tip in tips:
            cv2.circle(frame, tip, 10, (0, 255, 255), -1)

        # distance line
        if closest and self.target_pos:
            cv2.line(frame, closest, self.target_pos, col, 2)

        # status box
        cv2.rectangle(frame, (10, 10), (130, 50), col, -1)
        cv2.putText(frame, self.status, (18, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # danger overlay
        if self.status == "DANGER":
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
            cv2.putText(frame, "!! DANGER !!", (w // 2 - 100, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        # info
        cv2.putText(frame, f"Dist: {dist:.0f}px", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Tips: {len(tips)}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"FPS: {self.fps:.0f}", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def run(self, frame):
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        if self.target_pos is None:
            self.target_pos = (3 * w // 4, h // 2)

        mask = self.get_skin_mask(frame)
        palm, tips, contour = self.detect_hand(mask, frame)

        if palm:
            palm = self.smooth_point(palm, self.palm_history)

        dist, closest = self.calc_distance(tips, palm)
        self.update_status(dist)

        now = time.time()
        self.fps = 1 / (now - self.last_time + 0.001)
        self.last_time = now

        self.draw_ui(frame, palm, tips, contour, closest, dist)

        return frame


def main():
    print("\nHand Tracking - Danger Zone Demo")
    print("-" * 35)
    print("Press 'q' to quit")
    print("\nStarting camera...")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Error: cant open camera")
        return

    tracker = HandTracker()

    print("Ready! Move your hand toward the target.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error reading frame")
            break

        result = tracker.run(frame)
        cv2.imshow('Hand Tracker', result)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()