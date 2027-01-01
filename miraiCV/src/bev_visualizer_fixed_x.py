import numpy as np
import cv2
import math


class BEVVisualizer:
    def __init__(self, fx, fy, cx, cy, height, tilt_deg,
                 map_size=600, scale=100):
        """
        fx, fy   : focal lengths in pixels (from calibration)
        cx, cy   : principal point in pixels (from calibration)
        height   : camera height above ground in meters
        tilt_deg : camera tilt downward from horizontal in degrees
        map_size : BEV canvas size in pixels (square)
        scale    : pixels per meter on the BEV canvas
        """
        self.fx       = fx
        self.fy       = fy
        self.cx       = cx
        self.cy       = cy
        self.h        = height
        self.theta    = math.radians(tilt_deg)
        self.map_size = map_size
        self.scale    = scale

    def pixel_to_ground(self, u, v):
        """
        Projects a foot pixel (u, v) onto the ground plane.

        Derivation:
          A ground point at forward distance Z is at angle arctan(h/Z) below
          horizontal from the camera. The camera is tilted down by theta from
          horizontal, so that point appears at angle (arctan(h/Z) - theta)
          from the optical axis, mapping to pixel:
            v = cy + fy * tan(arctan(h/Z) - theta)

          Inverting to solve for Z given v:
            alpha = arctan((v - cy) / fy)   <- angle from optical axis
            arctan(h/Z) = alpha + theta
            Z = h / tan(alpha + theta)

          Lateral offset X:
            The plain pinhole formula X = Z * (u - cx) / fx assumes fx is
            measured along the optical axis distance. Once the camera is
            tilted by theta, the true optical-axis depth of the ground point
            is not Z (the ground-plane forward distance) but Z' = the point's
            depth in the tilted camera frame:
                Z' = h * sin(theta) + Z * cos(theta)
            (same rotation used to derive Z above: a world point (X, Y=h, Z)
            rotated by theta about the camera's X-axis has rotated depth
            Y*sin(theta) + Z*cos(theta)). So the corrected lateral offset is:
                X = Z' * (u - cx) / fx

        Returns (X, Z) in meters, or None if point is not in front of camera.
        """
        # Angle of this pixel below the optical axis
        alpha = math.atan2(v - self.cy, self.fy)

        # Total angle below horizontal to this ground point
        total_angle = alpha + self.theta

        # Must point downward to hit the ground
        if total_angle <= 0:
            return None

        # Forward distance (ground plane)
        Z = self.h / math.tan(total_angle)

        if Z <= 0:
            return None

        # True optical-axis depth after tilt (see derivation above)
        Z_prime = self.h * math.sin(self.theta) + Z * math.cos(self.theta)

        # Lateral offset, corrected for tilt
        X = Z_prime * (u - self.cx) / self.fx

        return X, Z

    def draw_bev(self, tracks):
        """
        Draws a Bird's Eye View map for all active tracks.
        Camera is at the bottom center of the canvas.
        Forward (increasing Z) goes upward on the canvas.

        Dot color reflects identity state:
          green  - recognized person
          yellow - confirmed unrecognized (visitor)
          white  - pending (not yet processed)
        """
        canvas = np.zeros((self.map_size, self.map_size, 3), dtype=np.uint8)

        # Camera position on canvas: bottom center
        cam_px = self.map_size // 2
        cam_pz = self.map_size - 20

        # --- Draw grid ---
        for meter in range(0, self.map_size // self.scale + 1):
            y = cam_pz - meter * self.scale
            if 0 <= y < self.map_size:
                cv2.line(canvas, (0, y), (self.map_size, y), (50, 50, 50), 1)
                cv2.putText(canvas,
                            f"{meter}m",
                            (5, y - 3),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.35,
                            (80, 80, 80),
                            1)

        # Vertical lines - evenly spaced, just for visual reference
        for i in range(0, self.map_size, self.scale):
            cv2.line(canvas, (i, 0), (i, self.map_size), (50, 50, 50), 1)

        # --- Draw camera origin ---
        cv2.circle(canvas, (cam_px, cam_pz), 8, (255, 255, 0), -1)
        cv2.putText(canvas, "CAM",
                    (cam_px - 15, cam_pz + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (255, 255, 0),
                    1)

        # --- Draw each track ---
        for track in tracks:
            x1, y1, x2, y2 = map(int, track.bbox)

            # Use bottom center of bounding box as foot point
            u = (x1 + x2) // 2
            v = y2

            result = self.pixel_to_ground(u, v)
            if result is None:
                continue

            X, Z = result

            # Convert to canvas pixels
            px = int(cam_px + X * self.scale)
            pz = int(cam_pz - Z * self.scale)

            if not (0 <= px < self.map_size and 0 <= pz < self.map_size):
                continue

            # Color reflects identity state
            t_name = getattr(track, "name", "pending")
            if t_name not in ("pending", "unrecognized"):
                color = (0, 255, 0)       # green  - recognized
            elif t_name == "unrecognized":
                color = (0, 255, 255)     # yellow - confirmed visitor
            else:
                color = (255, 255, 255)   # white  - pending

            cv2.circle(canvas, (px, pz), 6, color, -1)

            # Line from camera to person
            cv2.line(canvas, (cam_px, cam_pz), (px, pz), (40, 40, 40), 1)

            # Label: show name if recognized, "Visitor?" if unrecognized, "Pending" if pending
            if t_name not in ("pending", "unrecognized"):
                bev_label = t_name
            elif t_name == "unrecognized":
                bev_label = f"Visitor? {track.id}"
            else:
                bev_label = f"Pending {track.id}"

            distance = math.sqrt(X**2 + Z**2)
            cv2.putText(canvas, bev_label,
                        (px + 8, pz - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        color,
                        1)
            cv2.putText(canvas, f"{distance:.2f}m",
                        (px + 8, pz + 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (255, 255, 122),
                        1)
            cv2.putText(canvas, f"X:{X:.2f} Z:{Z:.2f}",
                        (px + 8, pz + 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.35,
                        (150, 150, 150),
                        1)

        return canvas