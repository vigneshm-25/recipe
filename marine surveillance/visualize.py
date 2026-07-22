import cv2
import numpy as np


class DensityMap:

    def __init__(self, image, density):
        """
        image   : Original image (numpy array)
        density : 2D density grid from analytics.py
        """
        self.image = image.copy()
        self.density = density

    def generate(self):

        overlay = self.image.copy()
        output = self.image.copy()

        rows, cols = self.density.shape

        h, w = self.image.shape[:2]

        cell_h = h // rows
        cell_w = w // cols

        hotspot_count = 0

        # ---------------------------------
        # Draw Density Overlay
        # ---------------------------------

        for r in range(rows):

            for c in range(cols):

                count = int(self.density[r, c])

                if count == 0:
                    continue

                x1 = c * cell_w
                y1 = r * cell_h
                x2 = (c + 1) * cell_w
                y2 = (r + 1) * cell_h

                # Density colors
                if count == 1:
                    color = (0, 255, 0)

                elif count == 2:
                    color = (0, 255, 255)

                elif count <= 4:
                    color = (0, 165, 255)

                else:
                    color = (0, 0, 255)

                cv2.rectangle(
                    overlay,
                    (x1, y1),
                    (x2, y2),
                    color,
                    -1
                )

        # Lower transparency
        output = cv2.addWeighted(
            overlay,
            0.22,
            output,
            0.78,
            0
        )

        # ---------------------------------
        # Draw Grid
        # ---------------------------------

        GRID_COLOR = (180, 180, 180)

        for r in range(rows + 1):

            y = r * cell_h

            cv2.line(
                output,
                (0, y),
                (w, y),
                GRID_COLOR,
                1
            )

        for c in range(cols + 1):

            x = c * cell_w

            cv2.line(
                output,
                (x, 0),
                (x, h),
                GRID_COLOR,
                1
            )

        # ---------------------------------
        # Ship Count Boxes
        # ---------------------------------

        for r in range(rows):

            for c in range(cols):

                count = int(self.density[r, c])

                if count == 0:
                    continue

                x1 = c * cell_w
                y1 = r * cell_h
                x2 = (c + 1) * cell_w
                y2 = (r + 1) * cell_h

                # Count box
                cv2.rectangle(
                    output,
                    (x1 + cell_w//2 - 18, y1 + cell_h//2 - 18),
                    (x1 + cell_w//2 + 18, y1 + cell_h//2 + 18),
                    (30, 30, 30),
                    -1
                )

                cv2.putText(
                    output,
                    str(count),
                    (x1 + cell_w//2 - 8,
                    y1 + cell_h//2 + 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255,255,255),
                    2
                )

                # Highlight hotspot
                if count >= 3:

                    hotspot_count += 1

                    cv2.rectangle(
                        output,
                        (x1, y1),
                        (x2, y2),
                        (0,0,255),
                        4
                    )

                    cv2.putText(
                        output,
                        "HOTSPOT",
                        (x1+10,y1+25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0,0,255),
                        2
                    )

        # ---------------------------------
        # Top Header
        # ---------------------------------

        cv2.rectangle(
            output,
            (0,0),
            (w,55),
            (35,35,35),
            -1
        )

        cv2.putText(
            output,
            "AI MARITIME INTELLIGENCE  |  SHIP DENSITY ANALYSIS",
            (20,35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255,255,255),
            2
        )

        # ---------------------------------
        # Legend
        # ---------------------------------

        legend_x = 15
        legend_y = 70

        cv2.rectangle(
            output,
            (legend_x, legend_y),
            (235, legend_y+130),
            (40,40,40),
            -1
        )

        cv2.putText(
            output,
            "Density Scale",
            (legend_x+15, legend_y+25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255,255,255),
            2
        )

        legend = [

            ("Low", (0,255,0)),
            ("Moderate", (0,255,255)),
            ("High", (0,165,255)),
            ("Critical", (0,0,255))

        ]

        yy = legend_y + 45

        for text,color in legend:

            cv2.rectangle(
                output,
                (legend_x+15,yy-10),
                (legend_x+35,yy+10),
                color,
                -1
            )

            cv2.putText(
                output,
                text,
                (legend_x+50,yy+6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255,255,255),
                1
            )

            yy += 25

        # ---------------------------------
        # Bottom Footer
        # ---------------------------------

        cv2.rectangle(
            output,
            (0,h-45),
            (w,h),
            (35,35,35),
            -1
        )

        total_ships = int(np.sum(self.density))

        footer = f"Ships: {total_ships}    Hotspots: {hotspot_count}    Grid: {rows}x{cols}"

        cv2.putText(
            output,
            footer,
            (20,h-15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255,255,255),
            2
        )

        return output